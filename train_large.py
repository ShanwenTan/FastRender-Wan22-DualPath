"""Original Large latent first stage, then PCFlow LCFM + internal LCPL."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
from itertools import batched, chain
import json
import math
import os
import shutil
from pathlib import Path
import time
from uuid import uuid4

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, InitProcessGroupKwargs, set_seed
from diffsynth.utils.data import save_video
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader

from bf16_adamw import BF16AdamW, clip_sharded_grad_norm_
from large_dit import GIB, check_memory_budget, configure_memory_budget, load_dit, save_dit
from curriculum_bridge import make_bridge, validate_curriculum_config
from proxy_types import PROXY_TYPES
from solar_pairs import read_clip, read_ref, segment_ranges
from step_metrics import StepLogger, collect_step_metrics
from training_microbatch import backward_training_batch
from training_recovery import (
    capture_training_state, configure_resume, learning_rate_at_step, load_training_state,
    restore_training_rng, validate_training_options,
)
from train_bridge import collate_pairs, load_config, setup_data, validate_video_shape
from validation import load_validation_cases, render_validation_case, validation_reference_path, validation_video_record

DEFAULT_CONFIG = "configs/train_stage1_p5_rgb.json"


def load_large_config(path, stage=None):
    cfg = load_config(path, stage)
    if stage == "full":
        cfg.pop("init_lora")
        cfg["init_dit"] = (Path(cfg["curriculum"]["short"]["output_dir"]) / "last").as_posix()
    validate_video_shape(cfg)
    validate_curriculum_config(cfg)
    validate_training_options(cfg)
    return cfg


@torch.no_grad()
def validate(model, cfg, cases, checkpoint=None, *, weights="live"):
    if not cases:
        return {}
    rank, world_size = dist.get_rank(), dist.get_world_size()
    frames_per_video = cfg["source_frames"]
    names = [f"{case[1].name}.mp4" for case in cases]
    jobs = [(None, names)]
    if cfg.get("objective") == "stage1_p5_rgb":
        short_span = segment_ranges(frames_per_video, cfg["segments_per_video"])[0]
        jobs.append((short_span, [f"short/{name}" for name in names]))
    model.eval()
    try:
        torch.cuda.reset_peak_memory_stats(model.pipe.device)
        if checkpoint is not None:
            step = int(checkpoint.name.split("-")[-1])
            out = checkpoint.parent / "validation" / checkpoint.name
            staging_name = [f".{out.name}-{uuid4().hex}.incomplete" if rank == 0 else None]
            dist.broadcast_object_list(staging_name, src=0)
            staging = out.with_name(staging_name[0])
            if len(set(names)) != len(names):
                raise ValueError("Validation output filenames must be unique")
            if rank == 0:
                if out.exists():
                    raise FileExistsError(out)
                staging.mkdir(parents=True)
                if len(jobs) > 1:
                    (staging / "short").mkdir()
            dist.barrier()
        for frame_range, filenames in jobs:
            for offset in range(0, len(cases), world_size):
                index = offset + rank
                # FSDP requires all ranks to participate in each forward collective.
                case = cases[min(index, len(cases) - 1)]
                frames = render_validation_case(model, cfg, case, frame_range=frame_range)
                if checkpoint is not None and index < len(cases):
                    save_video(frames, str(staging / filenames[index]), fps=cfg["fps"], quality=5)
                del frames
        if checkpoint is not None:
            dist.barrier()
            if rank == 0:
                rows = [validation_video_record(case, name) for case, name in zip(cases, names, strict=True)]
                metadata = {
                    "optimizer_step": step, "dit": str((checkpoint / "ema" if weights == "ema" else checkpoint).resolve()),
                    "weights": weights, "width": cfg["width"], "height": cfg["height"],
                    "denoiser_steps": cfg.get("inference_steps", 3), "frames": frames_per_video, "fps": cfg["fps"], "cases": rows,
                }
                if len(jobs) > 1:
                    for row, case in zip(rows, cases, strict=True):
                        row["first_frame"] = str(validation_reference_path(cfg, case))
                    span, short_names = jobs[1]
                    metadata["short_cases"] = [
                        dict(validation_video_record(case, name), source_frame_range=list(span),
                             frames=span[1] - span[0], model_frames=cfg["frames"],
                             first_frame=str(validation_reference_path(cfg, case, frame_range=span)))
                        for case, name in zip(cases, short_names, strict=True)
                    ]
                (staging / "cases.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                )
                os.rename(staging, out)
                print(f"Validation step {step}: saved {len(cases) * len(jobs)} videos to {out}", flush=True)
            dist.barrier()
        return check_memory_budget(model.pipe.device, cfg["memory_limit_gib"])
    finally:
        model.train()
        model.eval_conditioning_encoders()


def last_target(link):
    if not link.is_symlink():
        return None
    name = Path(os.readlink(link))
    if name.parent == Path(".") and name.name.startswith("step-") and name.name[5:].isdigit():
        return link.parent / name
    raise ValueError(f"Unexpected checkpoint link: {link}")


def publish_latest(out, checkpoint):
    next_link = out / f".last-{uuid4().hex}"
    next_link.symlink_to(checkpoint.name, target_is_directory=True)
    os.replace(next_link, out / "last")


def save_latest(model, optimizer, state, out, step):
    checkpoint = out / f"step-{step:06d}"
    save_dit(model, checkpoint, optimizer=optimizer, training_state=state)
    if dist.get_rank() == 0:
        last = out / "last"
        old = last_target(last)
        publish_latest(out, checkpoint)
        if old is not None:
            shutil.rmtree(old)
        print(f"Saved latest checkpoint at step {step}: {last}", flush=True)
    dist.barrier()
    return checkpoint


def validate_checkpoint(model, optimizer, cfg, cases, checkpoint):
    index = checkpoint.parent / "validation" / checkpoint.name / "cases.json"
    if not cases or index.is_file():
        return
    use_ema = (checkpoint / "ema" / ".metadata").is_file()
    with optimizer.ema_parameters() if use_ema else nullcontext():
        memory = validate(model, cfg, cases, checkpoint, weights="ema" if use_ema else "live")
    if memory and dist.get_rank() == 0:
        print(f"Validation estimated peak {memory['gpu_estimated_peak_device_gib']:.2f} GiB", flush=True)


def run_steps(cfg, accelerator, out, logger, probe_steps, stop_after=None):
    is_stage1_paths = cfg.get("objective") == "stage1_p5_rgb"
    world_size = cfg.get("world_size", 8) if is_stage1_paths else 8
    if type(world_size) is not int or not 1 <= world_size <= 8 or accelerator.num_processes != world_size:
        raise ValueError(f"This configuration requires {world_size} ranks on one node")
    batch, accumulation = cfg["micro_batch_size"], cfg["gradient_accumulation_steps"]
    if (type(batch) is not int or batch < 1 or type(accumulation) is not int or accumulation < 1
            or cfg["global_batch_size"] != accelerator.num_processes * batch * accumulation):
        raise ValueError("Per-GPU batch and accumulation must be positive and match the global batch")
    device = accelerator.device
    if cfg.get("objective") == "stage1_p5_rgb":
        cfg["memory_limit_gib"] = min(cfg["memory_limit_gib"], torch.cuda.get_device_properties(device).total_memory / GIB)
    configure_memory_budget(device, cfg["memory_limit_gib"], reserve_gib=cfg.get("allocator_reserve_gib", 3.0))
    set_seed(cfg["seed"], device_specific=True)
    validation = cfg.get("validation")
    cases = load_validation_cases(validation, default_proxy_type=cfg.get("default_proxy_type"),
                                  use_text_conditioning=cfg.get("use_text_conditioning", True))
    data = setup_data(cfg)
    loader = accelerator.prepare(DataLoader(
        data, batch_size=cfg["micro_batch_size"], shuffle=True,
        drop_last=cfg.get("drop_last", False), collate_fn=collate_pairs,
        num_workers=cfg["data_workers"], persistent_workers=cfg["data_workers"] > 0,
        **({"multiprocessing_context": "spawn", "prefetch_factor": 1} if cfg["data_workers"] > 0 else {}),
        generator=torch.Generator().manual_seed(cfg["seed"]),
    ))
    mesh = init_device_mesh("cuda", (accelerator.num_processes,))
    model = make_bridge(cfg, device, mesh=mesh)
    if probe_steps and cfg.get("objective") == "pcflow_internal":
        # Exercise an interior teacher and the clean boundary for K=1.
        # Both values activate LCPL. Production uses random progress.
        default_progress = (0.80, 1 - model.loss_options.get("delta_progress", 0.05))
        model.probe_progress = cfg.get("_probe_progress", default_progress)
    if cfg.get("init_dit") and (not probe_steps or (Path(cfg["init_dit"]) / ".metadata").is_file()):
        load_dit(model, cfg["init_dit"])
    parameters = list(model.denoiser.parameters())
    optimizer = BF16AdamW(
        parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
        ema_decay=cfg.get("ema_decay", 0.995),
    )
    model.train()
    model.eval_conditioning_encoders()
    limit = probe_steps or stop_after or cfg["max_steps"]
    if accelerator.is_main_process:
        if not probe_steps:
            (out / "training_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(
            f"{cfg['stage']} · {len(data)} samples · {sum(p.numel() for p in parameters):,} trainable DiT parameters "
            f"· {cfg['learning_rate']:.2g} LR · {world_size} GPUs × {batch} samples × {accumulation} accumulation "
            f"· {cfg['memory_limit_gib']:.2f} GiB target "
            f"· loss forward batch {cfg.get('loss_micro_batch_size', cfg['micro_batch_size'])}",
            flush=True,
        )
    started_at = time.monotonic()
    step_started_at = started_at
    step = cfg.get("resume_step", 0)
    recovered = None
    if step:
        checkpoint = Path(cfg["init_dit"])
        recovered = load_training_state(
            checkpoint, optimizer, cfg, step=step,
            rank=accelerator.process_index, world_size=accelerator.num_processes,
        )
        dist.barrier()
        if accelerator.is_main_process:
            if (out / "last").resolve() != checkpoint.resolve():
                publish_latest(out, checkpoint)
            restored = "optimizer, EMA and RNG state restored" if recovered is not None else "legacy weights only; fresh optimizer and RNG"
            print(f"RECOVERY: step {step}, {restored}", flush=True)
    completed_steps = step
    if step == limit:
        validate_checkpoint(model, optimizer, cfg, cases, out / f"step-{step:06d}")
        return
    for epoch in range(cfg["epochs"]):
        loader.set_epoch(epoch)
        epoch_loader = loader
        if is_stage1_paths and completed_steps:
            epoch_steps = (len(loader) + accumulation - 1) // accumulation
            if completed_steps >= epoch_steps:
                completed_steps -= epoch_steps
                continue
            epoch_loader = accelerator.skip_first_batches(loader, completed_steps * accumulation)
            epoch_loader.set_epoch(epoch)
            completed_steps = 0
        for batches in batched(epoch_loader, accumulation):
            if completed_steps:
                completed_steps -= 1
                continue
            # The loader yields CPU samples. Loss microbatches move one group to the GPU at a time.
            pairs = tuple(chain.from_iterable(batches))
            if recovered is not None:
                restore_training_rng(recovered, model, device)
                recovered = None
            torch.cuda.reset_peak_memory_stats(device)
            batch_records, loss_components = backward_training_batch(
                model, pairs, accelerator,
                loss_micro_batch_size=cfg.get("loss_micro_batch_size", cfg["micro_batch_size"]),
            )
            grad_norm = clip_sharded_grad_norm_(parameters, cfg["gradient_clip"], device)
            metrics = collect_step_metrics(
                accelerator, batch_records,
                grad_norm,
            )
            if loss_components:
                values = accelerator.reduce(
                    torch.stack(tuple(loss_components.values())),
                    reduction="mean",
                )
                metrics.update(zip(loss_components, values.tolist(), strict=True))
            if not math.isfinite(metrics["bridge_loss"]):
                raise RuntimeError(f"Non-finite loss before optimizer step {step + 1}")
            step += 1
            learning_rate = learning_rate_at_step(cfg, step)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            memory = check_memory_budget(device, cfg["memory_limit_gib"])
            now = time.monotonic()
            elapsed = now - started_at
            step_time = max(now - step_started_at, 1e-9)
            if logger is not None:
                logger.record({
                    **metrics, **memory, "step": step, "epoch": epoch + 1,
                    "learning_rate": learning_rate, "step_time_s": step_time, "elapsed_s": elapsed,
                    "samples_per_s": metrics["samples"] / step_time,
                })
            if (probe_steps or step == 1 or step % cfg["log_every"] == 0) and accelerator.is_main_process:
                components = "".join(
                    f" {name}={metrics[name]:.6f}" for name in loss_components
                )
                print(f"step={step} loss={metrics['bridge_loss']:.6f} "
                      f"estimated_peak={memory['gpu_estimated_peak_device_gib']:.2f} GiB "
                      f"step_time={step_time:.2f}s{components}", flush=True)
            if not probe_steps and (step % cfg["save_every"] == 0 or step == limit):
                state = capture_training_state(
                    optimizer, model, device, cfg, step=step, world_size=accelerator.num_processes,
                )
                checkpoint = save_latest(model, optimizer, state, out, step)
                validate_checkpoint(model, optimizer, cfg, cases, checkpoint)
                restore_training_rng(state, model, device)
            step_started_at = time.monotonic()
            if step == limit:
                break
        if step == limit:
            break
    if step != limit:
        raise RuntimeError(f"Stage ended at step {step}, expected {limit}")
    if probe_steps:
        with optimizer.ema_parameters():
            val_memory = validate(model, cfg, cases)
        if accelerator.is_main_process:
            print(f"PREFLIGHT OK · {step} in-memory updates · validation memory {val_memory}", flush=True)


def train(cfg, probe_steps=0, *, stop_after=None):
    is_stage1_paths = cfg.get("objective") == "stage1_p5_rgb"
    accelerator = Accelerator(
        mixed_precision="no",
        dataloader_config=DataLoaderConfiguration(
            use_seedable_sampler=is_stage1_paths, data_seed=cfg["seed"] if is_stage1_paths else None,
        ),
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=30))],
    )
    if accelerator.device.type != "cuda":
        raise ValueError("Full DiT training requires CUDA")
    out = Path(cfg["output_dir"])
    if not probe_steps and accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=cfg.get("resume_training", False))
    accelerator.wait_for_everyone()
    logger = StepLogger(out, cfg["stage"]) if accelerator.is_main_process and not probe_steps else nullcontext()
    with logger as step_logger:
        run_steps(cfg, accelerator, out, step_logger, probe_steps, stop_after)
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train")
    training.add_argument("--resume", action="store_true", help="Resume from the latest training checkpoint")
    training.add_argument("--stop-after-step", type=int,
                          help="Save at this absolute Stage 1 step and exit; --resume continues the same schedule")
    probe = modes.add_parser("preflight")
    for mode in (training, probe):
        mode.add_argument("--stage", choices=("short", "full"), required=True)
    probe.add_argument("--steps", type=int, default=2)
    probe.add_argument("--progress", type=float, nargs="+", help="Fixed preflight progress cycle; production sampling is unchanged")
    render = modes.add_parser("render")
    render.add_argument("--checkpoint", required=True)
    render.add_argument("--weights", choices=("auto", "live", "ema"), default="auto",
                        help="Use EMA by default when the checkpoint contains it")
    render.add_argument("--proxy", required=True)
    render.add_argument("--reference", required=True)
    render.add_argument("--prompt", help="Required when the selected configuration uses text conditioning")
    render.add_argument("--proxy-type", choices=tuple(PROXY_TYPES))
    render.add_argument("--output", required=True)
    render.add_argument("--steps", type=int, choices=range(1, 33), default=None)
    args = parser.parse_args()
    cfg = load_large_config(args.config, getattr(args, "stage", None))
    if args.mode == "train":
        if args.resume:
            configure_resume(cfg)
        if cfg.get("init_dit") and not (Path(cfg["init_dit"]) / ".metadata").is_file():
            raise FileNotFoundError(f"Stage two needs the short-stage DiT: {cfg['init_dit']}")
        if args.stop_after_step is not None and (
            cfg.get("objective") != "stage1_p5_rgb"
            or not max(1, cfg.get("resume_step", 0)) <= args.stop_after_step <= cfg["max_steps"]
        ):
            parser.error("--stop-after-step must be a Stage 1 step between the resume step and max_steps")
        train(cfg, stop_after=args.stop_after_step)
    elif args.mode == "preflight":
        if not 1 <= args.steps <= cfg["max_steps"]:
            parser.error("--steps must be between 1 and this stage's max_steps")
        if args.progress:
            cfg["_probe_progress"] = args.progress
        train(cfg, args.steps)
    else:
        if cfg.get("use_text_conditioning", True) and args.prompt is None:
            parser.error("--prompt is required for text conditioning")
        size = (cfg["width"], cfg["height"])
        native = cfg.get("require_native_size", False)
        proxy_type = args.proxy_type or cfg.get("default_proxy_type")
        proxy, _ = read_clip(
            args.proxy, cfg["source_frames"], size, cfg["fps"], require_full_clip=True,
            proxy_type=proxy_type, require_native_size=native,
        )
        reference = read_ref(args.reference, size, require_native_size=native)
        model = make_bridge(cfg, torch.device("cuda")).eval()
        checkpoint = Path(args.checkpoint)
        use_ema = args.weights == "ema" or (args.weights == "auto" and (checkpoint / "ema" / ".metadata").is_file())
        load_dit(model, checkpoint / "ema" if use_ema else checkpoint)
        frames = model.render(proxy, reference, args.prompt, args.steps, proxy_type=proxy_type)
        save_video(frames, args.output, fps=cfg["fps"], quality=5)


if __name__ == "__main__":
    main()
