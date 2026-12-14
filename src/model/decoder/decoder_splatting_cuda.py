from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor

from ...dataset import DatasetCfg
from ..types import Gaussians
from .cuda_splatting import DepthRenderingMode, render_cuda
from .decoder import Decoder, DecoderOutput


@dataclass
class DecoderSplattingCUDACfg:
    name: Literal["splatting_cuda"]
    depth_ratio: float = 1.0


class DecoderSplattingCUDA(Decoder[DecoderSplattingCUDACfg]):
    background_color: Float[Tensor, "3"]

    def __init__(
        self,
        cfg: DecoderSplattingCUDACfg,
        dataset_cfg: DatasetCfg,
    ) -> None:
        super().__init__(cfg, dataset_cfg)
        self.register_buffer(
            "background_color",
            torch.tensor(dataset_cfg.background_color, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
    ) -> DecoderOutput:
        b, v, _, _ = extrinsics.shape
        color, depth, _ = render_cuda(
            rearrange(extrinsics, "b v i j -> (b v) i j"),
            rearrange(intrinsics, "b v i j -> (b v) i j"),
            rearrange(near, "b v -> (b v)"),
            rearrange(far, "b v -> (b v)"),
            image_shape,
            repeat(self.background_color, "c -> (b v) c", b=b, v=v),
            repeat(gaussians.means, "b g xyz -> (b v) g xyz", v=v),
            repeat(gaussians.scales, "b g xy -> (b v) g xy", v=v),
            repeat(gaussians.rotations, "b g xyzw -> (b v) g xyzw", v=v),
            repeat(gaussians.harmonics, "b g c d_sh -> (b v) g c d_sh", v=v),
            repeat(gaussians.opacities, "b g -> (b v) g", v=v),
            depth_ratio=self.cfg.depth_ratio,
        )
        color = rearrange(color, "(b v) c h w -> b v c h w", b=b, v=v)
        depth = rearrange(depth, "(b v) h w -> b v h w", b=b, v=v)
        if depth_mode == "disparity":
            depth = torch.where(depth > 0, depth.reciprocal(), torch.zeros_like(depth))
        elif depth_mode == "relative_disparity":
            valid_depth = depth > 0
            disparity = torch.where(
                valid_depth, depth.reciprocal(), torch.zeros_like(depth)
            )
            near_disparity = near.reciprocal()[..., None, None]
            far_disparity = far.reciprocal()[..., None, None]
            depth = torch.where(
                valid_depth,
                (disparity - far_disparity)
                / (near_disparity - far_disparity + 1e-8),
                torch.zeros_like(depth),
            )
        elif depth_mode == "log":
            depth = torch.where(
                depth > 0,
                depth.clamp_min(1e-8).log(),
                torch.zeros_like(depth),
            )

        return DecoderOutput(
            color,
            None if depth_mode is None else depth,
        )
