from dataclasses import dataclass

import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossDepthCfg:
    enabled: bool = False
    weight: float = 1.0
    encoder_weight: float = 1.0
    render_weight: float = 0.5
    loss_type: str = "l1"
    min_depth: float = 1e-6
    max_depth: float | None = None


@dataclass
class LossDepthCfgWrapper:
    depth: LossDepthCfg


def foreground_mask_for_depth(views: dict, pred: Tensor) -> Tensor | None:
    """Return a boolean [B,V,H,W] foreground mask aligned to ``pred``."""
    mask = views.get("mask")
    if mask is None:
        return None
    if mask.ndim != 5 or mask.shape[2] != 1 or mask.shape[:2] != pred.shape[:2]:
        raise ValueError(
            "Foreground mask must have shape [B,V,1,H,W] matching depth, got "
            f"{tuple(mask.shape)} and {tuple(pred.shape)}."
        )
    mask = mask[:, :, 0].to(device=pred.device)
    if mask.shape[-2:] != pred.shape[-2:]:
        mask = rearrange(
            F.interpolate(
                rearrange(mask.float(), "b v h w -> (b v) 1 h w"),
                size=pred.shape[-2:],
                mode="nearest",
            ),
            "(b v) 1 h w -> b v h w",
            b=pred.shape[0],
            v=pred.shape[1],
        )
    return mask > 0.5


class LossDepth(Loss[LossDepthCfg, LossDepthCfgWrapper]):
    """Supervise encoder input depths and Gaussian-rendered target depths."""

    def _depth_loss(
        self,
        pred: Tensor,
        target: Tensor,
        *,
        require_render_coverage: bool,
        valid_depth_mask: Tensor | None = None,
    ) -> Float[Tensor, ""]:
        target = target.to(device=pred.device, dtype=pred.dtype)
        if pred.shape[:2] != target.shape[:2]:
            raise ValueError(
                "Predicted and ground-truth depth must have matching batch/view "
                f"dimensions, got {tuple(pred.shape)} and {tuple(target.shape)}."
            )
        if pred.shape[-2:] != target.shape[-2:]:
            target = F.interpolate(
                rearrange(target, "b v h w -> (b v) () h w"),
                size=pred.shape[-2:],
                mode="nearest",
            ).squeeze(1)
            target = rearrange(target, "(b v) h w -> b v h w", b=pred.shape[0])

        valid = target.isfinite() & pred.isfinite() & (target > self.cfg.min_depth)
        if require_render_coverage:
            # The renderer returns zero where no Gaussian contributes. Such pixels
            # are undefined render samples rather than zero-depth predictions.
            valid &= pred > self.cfg.min_depth
        if valid_depth_mask is not None:
            if valid_depth_mask.shape != pred.shape:
                raise ValueError(
                    "valid_depth_mask must match predicted depth, got "
                    f"{tuple(valid_depth_mask.shape)} and {tuple(pred.shape)}."
                )
            valid &= valid_depth_mask
        if self.cfg.max_depth is not None:
            valid &= target < self.cfg.max_depth
        if not valid.any():
            return pred.new_zeros(())

        if self.cfg.loss_type == "l1":
            return (pred[valid] - target[valid]).abs().mean()
        if self.cfg.loss_type == "smooth_l1":
            return F.smooth_l1_loss(pred[valid], target[valid])
        raise ValueError(
            f"Unsupported depth.loss_type={self.cfg.loss_type!r}; use l1 or smooth_l1."
        )

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None = None,
        encoder_depths: Tensor | None = None,
    ) -> Float[Tensor, ""]:
        del gaussians, global_step
        if not self.cfg.enabled:
            return batch["context"]["image"].new_zeros(())

        context_views = batch["context"]
        target_views = batch["target"]
        if self.cfg.encoder_weight != 0.0 and encoder_depths is None:
            raise ValueError(
                "Encoder depth supervision is enabled, but the encoder did not "
                "return depths. Set model.encoder.return_depth=true."
            )
        if self.cfg.encoder_weight != 0.0 and "depth_gt" not in context_views:
            raise ValueError(
                "Encoder depth supervision is enabled, but context depth_gt is "
                "missing. Set dataset.load_depth_gt=true."
            )
        if self.cfg.render_weight != 0.0 and prediction.depth is None:
            raise ValueError(
                "Rendered target-view depth supervision is enabled, but the decoder "
                "did not return depth. Set train.depth_mode=depth."
            )
        if self.cfg.render_weight != 0.0 and "depth_gt" not in target_views:
            raise ValueError(
                "Rendered target-view depth supervision is enabled, but target "
                "depth_gt is missing. Set dataset.load_depth_gt=true."
            )

        zero = context_views["image"].new_zeros(())
        encoder_loss = zero
        if self.cfg.encoder_weight != 0.0:
            encoder_foreground = foreground_mask_for_depth(
                context_views, encoder_depths
            )
            encoder_loss = self._depth_loss(
                encoder_depths,
                context_views["depth_gt"],
                require_render_coverage=False,
                valid_depth_mask=encoder_foreground,
            )

        render_loss = zero
        if self.cfg.render_weight != 0.0:
            render_foreground = foreground_mask_for_depth(
                target_views, prediction.depth
            )
            render_loss = self._depth_loss(
                prediction.depth,
                target_views["depth_gt"],
                require_render_coverage=True,
                valid_depth_mask=render_foreground,
            )

        self.last_metrics = {
            "encoder": encoder_loss.detach(),
            "render": render_loss.detach(),
        }
        return self.cfg.weight * (
            self.cfg.encoder_weight * encoder_loss
            + self.cfg.render_weight * render_loss
        )
