"""Stage 1 self-generated paths and full-clip RGB L1."""

import math
import random

import torch
from torch.nn import functional as F

from gpu_vae_recompute import decode_gpu_for_loss
from large_dit import LargeBridge, WanDenoiser
from perceptual_decode import decode_for_loss
from stage1_wan import stage1_wan_velocity
from train_bridge import endpoint_loss, fix_reference


def validate_stage1_loss(cfg):
    if cfg.get("stage") != "short" or cfg.get("pixel_loss", {}).get("lambda", 0) != 0:
        raise ValueError("Stage 1 self-generated paths require the short stage with legacy perceptual loss disabled")
    if cfg["bridge_sigma"] != 0 or cfg.get("use_text_conditioning", True):
        raise ValueError("Stage 1 paths require zero bridge noise and fixed zero text context")
    if cfg.get("inference_steps") != 1:
        raise ValueError("Stage 1 validation requires a single inference step")
    options = cfg["stage1_loss"]
    if options.get("decoder_recompute", "cpu_offload") not in ("cpu_offload", "gpu", "gpu_cache"):
        raise ValueError("decoder_recompute must be cpu_offload, gpu, or gpu_cache")
    if type(options.get("rgb_l1_weight")) not in (int, float) or options["rgb_l1_weight"] != 1.0:
        raise ValueError("Stage 1 RGB L1 must have weight 1")
    if "velocity_direction_weight" in options:
        raise ValueError("Remove velocity_direction_weight for the self-generated path objective")
    return options


def path_coefficients(t, epsilon):
    """Stable closed forms from equations (4) and (5), for one sample."""
    if not 0 < t < 1 or not 0 < epsilon < 1:
        raise ValueError("Stage 1 times must be inside (0, 1)")
    # 3 - (2 +/- epsilon)t, written without cancellation near the endpoint.
    a, b = 2 + epsilon, 2 - epsilon
    return (
        ((1 - epsilon) * t / (3 * (1 - t) + (1 - epsilon) * t), a * t / 3, a / 10),
        ((1 + epsilon) * t / (3 * (1 - t) + (1 + epsilon) * t), b * t / 3, b / 10),
    )


def open_uniform():
    while True:
        value = random.random()
        if 0 < value < 1:
            return value


class Stage1P5RGBBridge(LargeBridge):
    def __init__(self, cfg, device, *, mesh=None):
        options = validate_stage1_loss(cfg)
        super().__init__(dict(cfg, endpoint_probability=0.0), device, mesh=mesh)
        self.rgb_l1_weight = options["rgb_l1_weight"]
        self.decoder_recompute = options.get("decoder_recompute", "cpu_offload")

    def make_denoiser(self, dit):
        return WanDenoiser(dit, stage1_wan_velocity)

    def sample_training_paths(self, count):
        return tuple((open_uniform(), open_uniform()) for _ in range(count))

    def training_endpoint(self, state, remaining, reference, context):
        # Keep the interpolation and Euler endpoint in FP32. Wan runs in BF16.
        inputs = fix_reference(state, reference.float())
        sigma = (self.bridge_start_time * remaining).view(-1, 1, 1, 1, 1)
        timestep = (1000 * self.bridge_start_time * remaining).to(reference.dtype)
        velocity = self.predict_velocity(inputs.to(reference.dtype), timestep, context, True)
        return fix_reference(inputs - sigma * velocity.float(), reference.float())

    def endpoint(self, state, progress, reference, context, checkpoint=False):
        # Use the identical p=0 prediction during one-step validation/inference.
        remaining = state.new_full((1,), 1.0 - progress, dtype=torch.float32)
        return self.training_endpoint(state.float(), remaining, reference, context).to(reference.dtype)

    def rgb_pixel_loss(self, prediction, pairs):
        if self.decoder_recompute == "gpu":
            decoded = decode_gpu_for_loss(self.pipe.vae, prediction, self.pipe.device)
        elif self.decoder_recompute == "gpu_cache":
            decoded = decode_gpu_for_loss(self.pipe.vae, prediction, self.pipe.device, replay_cache=False)
        else:
            decoded = decode_for_loss(self.pipe.vae, prediction, self.pipe.device, offload_recompute=True)
        losses = []
        for index, pair in enumerate(pairs):
            real_frames = pair["target"]
            target = self.pipe.preprocess_video(real_frames, device=self.pipe.device).detach()
            generated = decoded[index:index + 1, :, :len(real_frames)]
            if generated.shape != target.shape:
                raise ValueError(f"Decoded RGB shape does not match the target for {pair['id']}")
            losses.append(F.l1_loss(generated, target))
        return torch.stack(losses).mean()

    def endpoint_errors(self, prediction, target, frame_counts):
        return torch.stack([
            endpoint_loss(pred.unsqueeze(0), truth.unsqueeze(0), self.model_frames, (count,))
            for pred, truth, count in zip(prediction, target, frame_counts, strict=True)
        ])

    def branch_loss(self, source, origin, target, reference, context, frame_counts, coefficients, remaining_t):
        remaining_s, s, advance, weight = coefficients.unbind(dim=1)
        z = torch.lerp(source, origin, s.view(-1, 1, 1, 1, 1))
        middle = self.training_endpoint(z, remaining_s, reference, context)
        w = torch.lerp(z, middle, advance.view(-1, 1, 1, 1, 1))
        last = self.training_endpoint(w, remaining_t, reference, context)
        return (weight * self.endpoint_errors(middle, target, frame_counts)
                + 0.2 * self.endpoint_errors(last, target, frame_counts)).mean()

    def training_path_losses(self, pairs, *, backward_scale):
        """Yield losses for immediate backward before continuing the generator."""
        if not math.isfinite(backward_scale) or backward_scale <= 0:
            raise ValueError("Stage 1 requires a positive finite backward scale")
        source, target, reference, context = self.training_latents(pairs)
        source = fix_reference(source.float(), reference.float())
        target = fix_reference(target.float(), reference.float())
        frame_counts = [len(pair["target"]) for pair in pairs]
        times = self.sample_training_paths(len(pairs))
        coefficients = []
        for t, epsilon in times:
            # Compute the small remaining time independently of the rounded s.
            # 1 - s_j = 3(1 - t) / [3(1 - t) + (1 +/- eps)t].
            coefficients.append([
                (3 * (1 - t) / (3 * (1 - t) + share * t), s, advance, weight)
                for share, (s, advance, weight) in zip((1 - epsilon, 1 + epsilon), path_coefficients(t, epsilon))
            ])
        branches = source.new_tensor(coefficients).unbind(dim=1)
        remaining_t = source.new_tensor([1 - t for t, _ in times])
        origin_time = source.new_ones(1)
        cuda_devices = [source.device] if source.is_cuda else []
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(source.device) if source.is_cuda else None
        with torch.no_grad():
            cached_origin = self.training_endpoint(source, origin_time, reference, context)
        adjoint = torch.zeros_like(cached_origin)

        for coefficients in branches:
            origin = cached_origin.detach().requires_grad_()
            loss = self.branch_loss(
                source, origin, target, reference, context, frame_counts, coefficients, remaining_t,
            )
            yield loss, {"latent_loss": loss.detach()}
            adjoint.add_(origin.grad)
            del origin, loss

        # Backpropagate the full RGB L1 one clip at a time to cap decoder memory.
        # It contributes to the origin via the same chain rule as the two paths.
        for index, pair in enumerate(pairs):
            origin = cached_origin[index:index + 1].detach().requires_grad_()
            rgb = self.rgb_pixel_loss(origin.to(reference.dtype), (pair,)).float() / len(pairs)
            yield self.rgb_l1_weight * rgb, {"rgb_l1": rgb.detach()}
            adjoint[index:index + 1].add_(origin.grad)
            del origin, rgb

        # Restore only the state for replay. Leave the post-branch RNG stream in place.
        with torch.random.fork_rng(devices=cuda_devices):
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, source.device)
            origin = self.training_endpoint(source, origin_time, reference, context)
        mse = self.endpoint_errors(origin, target, frame_counts).mean()
        latent = 0.2 * mse
        # All local backpropagations were already scaled by the caller. Undo
        # that factor before applying it once to the final origin backward.
        injection = ((origin - origin.detach()) * (adjoint / backward_scale)).sum()
        # A mismatch is reported by the finite-loss check on every rank.
        loss = (latent + injection).masked_fill(~torch.eq(origin.detach(), cached_origin).all(), float("nan"))
        yield loss, {"latent_loss": latent.detach(), "latent_a_mse": mse.detach()}
