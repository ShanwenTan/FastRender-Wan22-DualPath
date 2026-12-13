"""Save and restore the training state that belongs to each DiT shard."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch


def validate_training_options(cfg):
    warmup = cfg.get("lr_warmup_steps", 0)
    if type(warmup) is not int or not 0 <= warmup <= cfg["max_steps"]:
        raise ValueError("lr_warmup_steps must be an integer from 0 to max_steps")
    decay = cfg.get("ema_decay", 0.995)
    if not 0 <= decay < 1:
        raise ValueError("ema_decay must be in [0, 1)")


def learning_rate_at_step(cfg, step):
    warmup = cfg.get("lr_warmup_steps", 0)
    return cfg["learning_rate"] * (min(step / warmup, 1.0) if warmup else 1.0)


def config_signature(cfg):
    ignored = {"init_dit", "resume_step", "resume_training", "data_workers", "memory_limit_gib", "allocator_reserve_gib",
               "save_every", "log_every", "output_dir", "validation"}
    encoded = json.dumps({name: value for name, value in cfg.items() if name not in ignored}, sort_keys=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


def training_state_path(checkpoint, rank):
    return checkpoint / f"trainer-rank-{rank:03d}.pt"


def training_generators(model):
    return {
        name: generator for name in ("feature_generator", "pixel_generator")
        if (generator := getattr(model, name, None)) is not None
    }


def capture_training_state(optimizer, model, device, cfg, *, step, world_size):
    algorithm, values, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "step": step, "world_size": world_size, "config_signature": config_signature(cfg),
        "optimizer": optimizer.rank_state_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": (algorithm, torch.from_numpy(values.astype(np.int64)), position, has_gauss, cached_gaussian),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "generators": {name: gen.get_state() for name, gen in training_generators(model).items()},
    }


def load_training_state(checkpoint, optimizer, cfg, *, step, rank, world_size):
    path = training_state_path(checkpoint, rank)
    if not any(checkpoint.glob("trainer-rank-*.pt")):
        if cfg.get("objective") == "stage1_p5_rgb":
            raise FileNotFoundError(f"Stage 1 resume requires optimizer, EMA and RNG state: {checkpoint}")
        return None
    missing = [i for i in range(world_size) if not training_state_path(checkpoint, i).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing trainer state for ranks {missing}: {checkpoint}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["step"], state["world_size"], state["config_signature"]) != (step, world_size, config_signature(cfg)):
        raise ValueError("Trainer checkpoint requires the original configuration and world size")
    rank_state = state.pop("optimizer")
    if cfg.get("objective") == "stage1_p5_rgb":
        if optimizer.ema_decay is not None and not (checkpoint / "ema" / ".metadata").is_file():
            raise FileNotFoundError(f"Stage 1 resume requires the EMA checkpoint: {checkpoint}")
        if not any(rank_state) or any(shard["step"] != step for shard in rank_state if shard):
            raise ValueError(f"Incomplete optimizer step in rank {rank} state: {checkpoint}")
    optimizer.load_rank_state_dict(rank_state)
    return state


def restore_training_rng(state, model, device):
    generators = training_generators(model)
    if generators.keys() != state["generators"].keys():
        raise ValueError("Trainer checkpoint does not match the model's random generators")
    random.setstate(state["python_rng"])
    algorithm, values, position, has_gauss, cached_gaussian = state["numpy_rng"]
    np.random.set_state((algorithm, values.numpy().astype(np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    for name, generator in generators.items():
        generator.set_state(state["generators"][name])


def configure_resume(cfg):
    out = Path(cfg['output_dir'])
    last = out / 'last'
    target = last.resolve() if last.is_symlink() else None
    if target is not None and (target.parent != out.resolve() or not target.name.startswith('step-')):
        raise ValueError('Latest checkpoint must stay inside this stage output')
    # A checkpoint directory can be published just before the last-link update is interrupted.
    completed = [
        path.parent.resolve() for path in out.glob('step-*/.metadata')
        if path.parent.name[5:].isdigit() and not path.parent.is_symlink()
        and (path.parent / 'trainer-rank-000.pt').is_file()
    ]
    if target is not None and target.name[5:].isdigit() and (target / '.metadata').is_file():
        completed.append(target)
    if not completed:
        if target is not None or list(out.glob('step-*/.metadata')):
            raise RuntimeError('Checkpoint exists without a valid last link; inspect before recovery')
        cfg['resume_step'] = 0
        cfg['resume_training'] = True
        return cfg
    target = max(completed, key=lambda path: int(path.name[5:]))
    step = int(target.name[5:])
    if not 0 < step <= cfg['max_steps']:
        raise ValueError('Invalid checkpoint step')
    cfg.update(init_dit=str(target), resume_step=step, resume_training=True)
    return cfg
