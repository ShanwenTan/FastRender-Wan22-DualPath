"""Differentiable Wan2.2 VAE decoding with checkpoints across causal chunks."""

import os
from contextlib import nullcontext

import torch
from torch.utils.checkpoint import checkpoint

from diffsynth.models.wan_video_vae import VideoVAE38_, count_conv3d, unpatchify


def decode_for_loss(vae, latent, device, *, checkpoint_decoder=True, offload_recompute=False):
    """Keep causal caches in the graph while recomputing decoder activations.

    This follows VideoVAE38_.decode from the pinned DiffSynth version. Each
    checkpoint receives and returns its own cache tuple; decoder recomputation
    must not mutate the shared VAE cache. No context or latent is detached.
    """
    model = getattr(vae, "model", None)
    if not (checkpoint_decoder and torch.is_grad_enabled() and latent.requires_grad
            and isinstance(model, VideoVAE38_)):
        return vae.single_decode(latent, device)

    z = latent.to(device)
    scale = [value.to(dtype=z.dtype, device=z.device) for value in vae.scale]
    z = z / scale[1].view(1, model.z_dim, 1, 1, 1) + scale[0].view(1, model.z_dim, 1, 1, 1)
    x = model.conv2(z)
    cache = (None,) * count_conv3d(model.decoder)
    frames = []
    pin_memory = os.environ.get("FASTRENDER_PIN_CPU_OFFLOAD", "1") == "1"
    for index in range(x.shape[2]):
        def decode_chunk(current, *previous_cache, first_chunk=(index == 0)):
            # Reentrant checkpointing runs the first pass without gradients. Only
            # the active chunk's recomputation graph saves activations on the host.
            saved = torch.autograd.graph.save_on_cpu(pin_memory=pin_memory) if offload_recompute else nullcontext()
            with saved:
                rgb, updated, _ = model.decoder(
                    current, feat_cache=list(previous_cache), feat_idx=[0], first_chunk=first_chunk,
                )
                return (unpatchify(rgb, patch_size=2).clamp(-1, 1), *updated)

        # Offload the saved causal-cache inputs between chunk backward passes.
        # Keeping all full-resolution caches on GPU grows with video length.
        with torch.autograd.graph.save_on_cpu(pin_memory=pin_memory):
            rgb, *updated = checkpoint(
                decode_chunk, x[:, :, index:index + 1], *cache, use_reentrant=offload_recompute,
            )
        cache = tuple(updated)
        frames.append(rgb)
    return torch.cat(frames, dim=2)
