from dataclasses import dataclass

import torch
from einops import rearrange
from jaxtyping import Float
from lpips import LPIPS
from torch import Tensor

from ..dataset.types import BatchedExample
from ..misc.nn_module_tools import convert_to_buffer
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossLpipsCfg:
    weight: float
    apply_after_step: int


@dataclass
class LossLpipsCfgWrapper:
    lpips: LossLpipsCfg


class LossLpips(Loss[LossLpipsCfg, LossLpipsCfgWrapper]):
    lpips: LPIPS

    def __init__(self, cfg: LossLpipsCfgWrapper) -> None:
        super().__init__(cfg)

        self.lpips = LPIPS(net="vgg")
        convert_to_buffer(self.lpips, persistent=False)

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None,
    ) -> Float[Tensor, ""]:
        image = batch["target"]["image"]

        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=image.device)
        
        prediction_color = prediction.color
        if valid_depth_mask is not None:
            if valid_depth_mask.shape != image.shape[:2] + image.shape[-2:]:
                raise ValueError(
                    "valid_depth_mask must have shape [B,V,H,W], got "
                    f"{tuple(valid_depth_mask.shape)} for RGB {tuple(image.shape)}"
                )
            foreground = valid_depth_mask[:, :, None]
            # Avoid mutating either the decoder output or the batch. Both tensors
            # receive the same zero background, so LPIPS supervises the subject.
            prediction_color = prediction_color.masked_fill(~foreground, 0.0)
            image = image.masked_fill(~foreground, 0.0)

        loss = self.lpips.forward(
            rearrange(prediction_color, "b v c h w -> (b v) c h w"),
            rearrange(image, "b v c h w -> (b v) c h w"),
            normalize=True,
        )
        return self.cfg.weight * loss.mean()
