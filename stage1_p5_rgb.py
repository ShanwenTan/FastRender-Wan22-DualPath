"""Five-start latent supervision and full-clip RGB L1 for Stage 1."""

import math
import random

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from gpu_vae_recompute import decode_gpu_for_loss
from large_dit import LargeBridge
from perceptual_decode import decode_for_loss
from train_bridge import endpoint_loss


def validate_stage1_loss(cfg):
    if cfg.get("stage") != "short" or cfg.get("pixel_loss", {}).get("lambda", 0) != 0:
        raise ValueError("Five-start RGB supervision requires the short stage with perceptual loss disabled")
    options = cfg["stage1_loss"]
    if options.get("decoder_recompute", "cpu_offload") not in ("cpu_offload", "gpu"):
        raise ValueError("decoder_recompute must be cpu_offload or gpu")
    for key in ("rgb_l1_weight", "velocity_direction_weight"):
        value = options.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive finite number")
    return options


def velocity_direction_vector(velocity, model_frames, frame_counts):
    # The first latent is fixed. Weight the tail by its share of real frames.
    tail_weight = velocity.new_tensor([(4 - (model_frames - count)) / 4 for count in frame_counts])
    tail = velocity[:, :, -1:] * tail_weight.sqrt().view(-1, 1, 1, 1, 1)
    return torch.cat((velocity[:, :, 1:-1], tail), dim=2).flatten(1)


class Stage1P5RGBBridge(LargeBridge):
    def __init__(self, cfg, device, *, mesh=None):
        options = validate_stage1_loss(cfg)
        super().__init__(dict(cfg, endpoint_probability=0.0), device, mesh=mesh)
        self.rgb_l1_weight = options["rgb_l1_weight"]
        self.velocity_direction_weight = options["velocity_direction_weight"]
        self.decoder_recompute = options.get("decoder_recompute", "cpu_offload")

    def sample_training_progresses(self):
        return (0.0, *(random.random() for _ in range(4)))

    def rgb_pixel_loss(self, prediction, pairs):
        if self.decoder_recompute == "gpu":
            decoded = decode_gpu_for_loss(self.pipe.vae, prediction, self.pipe.device)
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

    def training_progress_losses(self, pairs, progresses):
        """Yield a single graph at a time so the caller can backpropagate immediately."""
        source, target, reference, context = self.training_latents(pairs)
        frame_counts = [len(pair["target"]) for pair in pairs]
        source_direction = None
        for progress in progresses:
            state = self.interpolate(source, target, progress) if progress else source
            if source_direction is None and self.decoder_recompute == "gpu":
                # Let the decoder backward finish before materializing the DiT's
                # saved activations. Complete the sharded forward during replay.
                prediction, velocity = checkpoint(
                    self.endpoint_with_velocity, state, progress, reference, context, True,
                    use_reentrant=False, early_stop=False,
                )
            else:
                prediction, velocity = self.endpoint_with_velocity(state, progress, reference, context, True)
            # Retain the upstream endpoint supervision and its (1-p) weighting.
            latent = (1 - progress) * endpoint_loss(prediction, target, self.model_frames, frame_counts) / len(progresses)
            # The Wan-to-bridge velocity conversion scales both vectors equally.
            direction = velocity_direction_vector(velocity, self.model_frames, frame_counts)
            components = {"latent_loss": latent.detach()}
            if source_direction is None:
                source_direction = direction.detach()
                rgb = self.rgb_pixel_loss(prediction, pairs)
                terms = latent + self.rgb_l1_weight * rgb
                components["rgb_l1"] = rgb.detach()
                del rgb
            else:
                cosine = F.cosine_similarity(direction, source_direction, dim=1).clamp(-1, 1)
                alignment = (1 - cosine).mean() / (len(progresses) - 1)
                terms = latent + self.velocity_direction_weight * alignment
                components["velocity_direction_loss"] = alignment.detach()
                del cosine, alignment
            del prediction, velocity, direction, latent
            yield terms, components
            del terms
