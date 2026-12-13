"""Keep causal Wan VAE checkpoint inputs on the training device."""

from contextlib import nullcontext

import torch
from torch.utils.checkpoint import checkpoint

from diffsynth.models.wan_video_vae import (
    CACHE_T, CausalConv3d, Decoder3d_38, ResidualBlock, count_conv3d, unpatchify,
)


def _checkpoint_decoder_block(layer, x, cache, position, *args):
    def run(current, *previous):
        result, updated, index = layer(current, list(previous), [position], *args)
        return result, *updated, index[0]

    value, *updated, next_position = checkpoint(run, x, *cache, use_reentrant=False)
    return value, updated, next_position


def _checkpointed_decoder(decoder, x, previous_cache, first_chunk):
    """Follow Decoder3d_38.forward and checkpoint its cached blocks separately."""
    cache = list(previous_cache)
    position = 0

    def cached_conv(layer, value):
        nonlocal position
        previous = cache[position]
        saved = value[:, :, -CACHE_T:].clone()
        if saved.shape[2] < CACHE_T and previous is not None:
            saved = torch.cat((previous[:, :, -1:].to(saved.device), saved), dim=2)
        output = layer(value, previous)
        cache[position] = saved
        position += 1
        return output

    x = cached_conv(decoder.conv1, x)
    for layer in decoder.middle:
        if isinstance(layer, ResidualBlock):
            x, cache, position = _checkpoint_decoder_block(layer, x, cache, position)
        else:
            x = layer(x)
    for layer in decoder.upsamples:
        x, cache, position = _checkpoint_decoder_block(layer, x, cache, position, first_chunk)
    for layer in decoder.head:
        x = cached_conv(layer, x) if isinstance(layer, CausalConv3d) else layer(x)
    return x, cache


def _native_chunk(decoder, current, cache, first_chunk):
    rgb, updated, _ = decoder(current, feat_cache=list(cache), feat_idx=[0], first_chunk=first_chunk)
    return unpatchify(rgb, patch_size=2).clamp(-1, 1), updated


def _tensor_location(tensor):
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype


class _ReplayCausalCache:
    """Save cache-slot identifiers and reconstruct the original inputs on demand."""

    def __init__(self, decoder, inputs, stop, cache):
        self.decoder = decoder
        self.inputs = inputs.detach()
        self.stop = stop
        self.cache_count = len(cache)
        self.slots = {_tensor_location(value): index for index, value in enumerate(cache) if torch.is_tensor(value)}
        self.expected = sum(torch.is_tensor(value) for value in cache)
        self.saved_count = 0
        self.remaining = 0
        self.replayed = None

    def pack(self, tensor):
        slot = self.slots.get(_tensor_location(tensor))
        if slot is None:
            return None, tensor.detach()
        self.saved_count += 1
        return slot, None

    @torch.no_grad()
    def _replay(self):
        cache = [None] * self.cache_count
        for index in range(self.stop):
            output, cache, _ = self.decoder(
                self.inputs[:, :, index:index + 1], feat_cache=cache, feat_idx=[0], first_chunk=index == 0,
            )
            del output
        return cache

    def unpack(self, entry):
        slot, tensor = entry
        if slot is None:
            return tensor
        if self.replayed is None:
            self.replayed = self._replay()
            self.remaining = self.saved_count
        tensor = self.replayed[slot]
        self.remaining -= 1
        if self.remaining == 0:
            self.replayed = None
        return tensor


def decode_gpu_for_loss(vae, latent, device, *, replay_cache=True):
    """Decode the full clip using only device-resident saved tensors."""
    model = vae.model
    decoder = model.decoder
    if not isinstance(decoder, Decoder3d_38):
        raise TypeError("GPU-only recomputation requires Wan 2.2 Decoder3d_38")
    if decoder.training:
        raise ValueError("Causal cache replay requires the frozen decoder in eval mode")
    z = latent.to(device)
    mean, inverse_std = (value.to(device=z.device, dtype=z.dtype) for value in vae.scale)
    x = model.conv2(z / inverse_std.view(1, model.z_dim, 1, 1, 1) + mean.view(1, model.z_dim, 1, 1, 1))
    cache = (None,) * count_conv3d(decoder)
    frames = []
    for index in range(x.shape[2]):
        def decode_chunk(current, *previous, first_chunk=(index == 0)):
            if torch.is_grad_enabled():
                rgb, updated = _checkpointed_decoder(decoder, current, previous, first_chunk)
                rgb = unpatchify(rgb, patch_size=2).clamp(-1, 1)
            else:
                rgb, updated = _native_chunk(decoder, current, previous, first_chunk)
            return rgb, *updated

        current = x[:, :, index:index + 1]
        replay = _ReplayCausalCache(decoder, x, index, cache) if replay_cache else None
        # Keep original causal inputs on GPUs with room. Otherwise regenerate
        # them on demand. The checkpointed computations and gradients are the same.
        saved = torch.autograd.graph.saved_tensors_hooks(replay.pack, replay.unpack) if replay else nullcontext()
        with saved:
            rgb, *cache = checkpoint(decode_chunk, current, *cache, use_reentrant=True)
        if replay and replay.saved_count != replay.expected:
            raise RuntimeError("Failed to record all causal cache inputs for GPU recomputation")
        frames.append(rgb)
    return torch.cat(frames, dim=2)
