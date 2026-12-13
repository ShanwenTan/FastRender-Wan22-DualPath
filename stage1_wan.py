"""Per-sample Wan TI2V timesteps for Stage 1 batches."""

import torch
from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d
from diffsynth.pipelines.wan_video import model_fn_wan_video


def stage1_wan_velocity(dit, latents, timestep, context, *, fuse_vae_embedding_in_latents, use_gradient_checkpointing):
    if timestep.numel() == 1:
        return model_fn_wan_video(
            dit, latents=latents, timestep=timestep, context=context,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
    if (not dit.seperated_timestep or not fuse_vae_embedding_in_latents
            or dit.has_image_input or dit.patch_size[0] != 1 or use_gradient_checkpointing):
        raise ValueError("Per-sample timesteps require the Stage 1 TI2V DiT with block checkpointing")
    if timestep.shape != (len(latents),) or context.shape[0] != len(latents):
        raise ValueError("Expected one timestep and one context per Stage 1 clip")

    patches = dit.patchify(latents)
    frames, height, width = patches.shape[2:]
    tokens = patches.flatten(2).transpose(1, 2).contiguous()
    spatial = height * width
    # TI2V gives all patches in the fixed first frame time zero; the other
    # patches use the clip time. Project just these two values per clip.
    times = torch.stack((torch.zeros_like(timestep), timestep), dim=1)
    time_embedding = sinusoidal_embedding_1d(dit.freq_dim, times.flatten()).to(latents.dtype)
    time = dit.time_embedding(time_embedding).unflatten(0, (len(latents), 2))
    modulation = dit.time_projection(time).unflatten(-1, (6, dit.dim))

    def spread(values):
        return torch.cat((
            values[:, :1].expand(-1, spatial, *values.shape[2:]),
            values[:, 1:].expand(-1, (frames - 1) * spatial, *values.shape[2:]),
        ), dim=1)

    freqs = torch.cat((
        dit.freqs[0][:frames].view(frames, 1, 1, -1).expand(frames, height, width, -1),
        dit.freqs[1][:height].view(1, height, 1, -1).expand(frames, height, width, -1),
        dit.freqs[2][:width].view(1, 1, width, -1).expand(frames, height, width, -1),
    ), dim=-1).reshape(frames * spatial, 1, -1).to(tokens.device)
    context = dit.text_embedding(context)
    token_modulation = spread(modulation)
    for block in dit.blocks:
        tokens = block(tokens, context, None, freqs, t_mod_seq=token_modulation)
    return dit.unpatchify(dit.head(tokens, spread(time)), (frames, height, width))
