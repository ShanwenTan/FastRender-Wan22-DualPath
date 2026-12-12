"""Keep the original Large first stage; use PCFlow only for the second."""
from large_dit import LargeBridge as OriginalLargeBridge
from pcflow_bridge import PCFlowBridge
from pcflow_losses import validate_pcflow_config
from stage1_p5_rgb import Stage1P5RGBBridge, validate_stage1_loss


def validate_curriculum_config(cfg):
    if cfg.get("objective") == "stage1_p5_rgb":
        validate_stage1_loss(cfg)
        return
    if cfg.get("objective") == "latent_bridge":
        if cfg.get("stage") != "short":
            raise ValueError("The original latent objective is only the short stage")
        if cfg.get("pixel_loss", {}).get("lambda", 0) != 0:
            raise ValueError("The short stage must not include perceptual losses")
        if cfg.get("endpoint_probability") != 0.5:
            raise ValueError("Preserve the original short-stage 50% source sampling")
        return
    if cfg.get("stage") == "short":
        raise ValueError("Short stage must use the original Large latent bridge")
    validate_pcflow_config(cfg)


def make_bridge(cfg, device, *, mesh=None):
    validate_curriculum_config(cfg)
    if cfg.get("objective") == "stage1_p5_rgb":
        return Stage1P5RGBBridge(cfg, device, mesh=mesh)
    cls = OriginalLargeBridge if cfg.get("objective") == "latent_bridge" else PCFlowBridge
    return cls(cfg, device, mesh=mesh)
