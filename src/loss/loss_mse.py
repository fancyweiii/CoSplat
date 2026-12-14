from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossMseCfg:
    weight: float
    background_weight: float = 0.0


@dataclass
class LossMseCfgWrapper:
    mse: LossMseCfg


class LossMse(Loss[LossMseCfg, LossMseCfgWrapper]):
    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        l1_loss: bool,
        clamp_large_error: float,
        valid_depth_mask: Tensor | None,
    ) -> Float[Tensor, ""]:
        delta = prediction.color - batch["target"]["image"]
        if self.cfg.background_weight < 0.0:
            raise ValueError("mse.background_weight must be nonnegative")

        error = delta.abs() if l1_loss else delta.square()
        retained = torch.ones_like(delta, dtype=torch.bool)
        if clamp_large_error > 0:
            retained &= delta.square() < clamp_large_error

        if valid_depth_mask is None:
            return self.cfg.weight * (
                (error * retained).sum() / retained.sum().clamp_min(1)
            )
        if valid_depth_mask.shape != delta.shape[:2] + delta.shape[-2:]:
            raise ValueError(
                "valid_depth_mask must have shape [B,V,H,W], got "
                f"{tuple(valid_depth_mask.shape)} for RGB {tuple(delta.shape)}"
            )

        foreground = valid_depth_mask[:, :, None].expand_as(delta) & retained
        background = (~valid_depth_mask[:, :, None]).expand_as(delta) & retained
        foreground_loss = (error * foreground).sum() / foreground.sum().clamp_min(1)
        background_loss = (error * background).sum() / background.sum().clamp_min(1)
        return self.cfg.weight * (
            foreground_loss + self.cfg.background_weight * background_loss
        )
