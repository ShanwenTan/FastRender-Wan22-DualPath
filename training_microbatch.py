"""Bound decoder graphs while keeping the optimizer's global batch unchanged."""

import torch
import torch.distributed as dist


def backward_training_batch(model, pairs, accelerator, *, loss_micro_batch_size):
    if isinstance(loss_micro_batch_size, bool) or not isinstance(loss_micro_batch_size, int) or loss_micro_batch_size < 1:
        raise ValueError("loss_micro_batch_size must be a positive integer")
    if not pairs:
        raise ValueError("Cannot optimize an empty batch")
    multiple_passes = getattr(model, "training_progress_losses", None)
    path_losses = getattr(model, "training_path_losses", None)
    if path_losses is not None:
        backward_divisor = accelerator.gradient_accumulation_steps
    elif multiple_passes is not None:
        progress_plan = model.sample_training_progresses()
    else:
        sampler = getattr(model, "sample_training_progress", None)
        shared_progress = sampler() if sampler is not None else None
        if sampler is None and loss_micro_batch_size < len(pairs) and getattr(model, "endpoint_probability", 1.0) != 1.0:
            raise ValueError("Split loss batches require fixed progress=0")
    records = []
    component_sums = {}
    for start in range(0, len(pairs), loss_micro_batch_size):
        part = pairs[start:start + loss_micro_batch_size]
        fraction = len(part) / len(pairs)
        if path_losses is not None:
            losses = path_losses(part, backward_scale=fraction / backward_divisor)
            progress = None
        elif multiple_passes is not None:
            losses = multiple_passes(part, progress_plan)
            progress = None
        else:
            kwargs = {"progress": shared_progress} if sampler is not None else {}
            loss, progress = model(part, return_progress=True, **kwargs)
            weight = 1 if getattr(model, "loss_components_progress_weighted", False) else (1 - progress)
            losses = ((loss, {key: value.detach() * weight for key, value in model.loss_components.items()}),)
        part_loss = 0
        for loss, components in losses:
            invalid = (~torch.isfinite(loss.detach())).to(torch.int32)
            if dist.is_initialized():
                # Make this decision on every rank before any FSDP backward collective.
                dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
            if invalid.item():
                raise RuntimeError("Non-finite training loss before backward")
            accelerator.backward(loss * fraction)
            part_loss = part_loss + loss.detach()
            for key, value in components.items():
                component_sums[key] = component_sums.get(key, 0) + value.detach() * fraction
            del loss
        records.append((part_loss, progress, len(part), sum(len(pair["target"]) for pair in part)))
        del losses
    # One optimizer step follows all parts. These are fully weighted metrics,
    # so callers must not multiply by progress a second time.
    return records, component_sums
