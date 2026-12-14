from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def resize_and_center_crop_normals(
    normals: Tensor, output_shape: tuple[int, int]
) -> Tensor:
    """Map source-resolution DSINE normals to the student image crop."""
    if normals.ndim != 5 or normals.shape[2] != 3:
        raise ValueError("DSINE normals must have shape [B,V,3,H,W]")
    batch, views, _, height_in, width_in = normals.shape
    height_out, width_out = output_shape
    if (height_in, width_in) == output_shape:
        return normals
    if height_out > height_in or width_out > width_in:
        raise ValueError(
            "DSINE output crop must not exceed its source resolution, got "
            f"source {(height_in, width_in)} and output {output_shape}"
        )

    scale = max(height_out / height_in, width_out / width_in)
    height_scaled = round(height_in * scale)
    width_scaled = round(width_in * scale)
    resized = F.interpolate(
        normals.reshape(batch * views, 3, height_in, width_in),
        size=(height_scaled, width_scaled),
        mode="bilinear",
        align_corners=False,
    )
    row = (height_scaled - height_out) // 2
    col = (width_scaled - width_out) // 2
    cropped = resized[
        :, :, row : row + height_out, col : col + width_out
    ]
    cropped = F.normalize(cropped, dim=1, eps=1e-6)
    return cropped.reshape(batch, views, 3, height_out, width_out)


@contextmanager
def _temporary_argv(arguments: list[str]):
    previous = sys.argv
    sys.argv = arguments
    try:
        yield
    finally:
        sys.argv = previous


class DSINENormalTeacher(nn.Module):
    """Frozen official DSINE model, excluded from this model's state dict.

    DSINE predicts outward camera-space normals. The student uses normals oriented toward
    the camera, so the returned prediction is negated and normalized.
    """

    def __init__(self, repository: str | Path) -> None:
        super().__init__()
        repository = Path(repository).expanduser().resolve()
        experiment = repository / "projects/dsine/experiments/exp001_cvpr2024"
        experiment_config = experiment / "dsine.txt"
        checkpoint = experiment / "dsine.pt"
        if not repository.is_dir():
            raise FileNotFoundError(f"DSINE repository does not exist: {repository}")
        if not experiment_config.is_file():
            raise FileNotFoundError(
                f"DSINE experiment config does not exist: {experiment_config}"
            )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"DSINE checkpoint does not exist: {checkpoint}")

        repository_string = str(repository)
        if repository_string not in sys.path:
            sys.path.insert(0, repository_string)
        dsine_config = importlib.import_module("projects.dsine.config")
        with _temporary_argv(["dsine_teacher", str(experiment_config)]):
            args = dsine_config.get_args(test=True)
        args.ckpt_path = str(checkpoint)
        architecture = args.NNET_architecture
        if architecture not in {"v00", "v01", "v02", "v02_kappa"}:
            raise ValueError(f"Unsupported DSINE architecture: {architecture}")
        model_module = importlib.import_module(f"models.dsine.{architecture}")
        model_class = getattr(model_module, f"DSINE_{architecture}")
        model = model_class(args)
        dsine_utils = importlib.import_module("utils.utils")
        model = dsine_utils.load_checkpoint(str(checkpoint), model)
        model.eval()
        model.requires_grad_(False)

        # Bypass nn.Module registration: the frozen teacher must not be saved in
        # student checkpoints or passed to the optimizer.
        object.__setattr__(self, "_teacher", model)
        object.__setattr__(self, "_dsine_utils", dsine_utils)

    @torch.inference_mode()
    def forward(self, images: Tensor, intrinsics: Tensor) -> Tensor:
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("DSINE images must have shape [B,V,3,H,W]")
        if intrinsics.shape != (*images.shape[:2], 3, 3):
            raise ValueError("DSINE intrinsics must have shape [B,V,3,3]")
        batch, views, _, height, width = images.shape
        images_flat = images.reshape(batch * views, 3, height, width).float()
        intrinsics_flat = intrinsics.reshape(batch * views, 3, 3).float().clone()
        intrinsics_flat[:, 0] *= width
        intrinsics_flat[:, 1] *= height

        padding = self._dsine_utils.get_padding(height, width)
        images_flat = F.pad(images_flat, padding, mode="constant", value=0.0)
        intrinsics_flat[:, 0, 2] += padding[0]
        intrinsics_flat[:, 1, 2] += padding[2]
        mean = images_flat.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = images_flat.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        images_flat = (images_flat - mean) / std

        teacher = self._teacher.to(images.device)
        teacher.eval()
        prediction = teacher(images_flat, intrins=intrinsics_flat)[-1]
        prediction = prediction[
            :,
            :3,
            padding[2] : padding[2] + height,
            padding[0] : padding[0] + width,
        ]
        prediction = -F.normalize(prediction, dim=1, eps=1e-6)
        return prediction.reshape(batch, views, 3, height, width).to(images.dtype)


class LazyDSINENormalTeacher(nn.Module):
    """Defer loading DSINE until training or diagnostics request normals."""

    def __init__(self, repository: str | Path) -> None:
        super().__init__()
        self.repository = repository
        self._loaded_teacher: DSINENormalTeacher | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded_teacher is not None

    def _load(self) -> DSINENormalTeacher:
        if self._loaded_teacher is None:
            self._loaded_teacher = DSINENormalTeacher(self.repository)
        return self._loaded_teacher

    def forward(self, images: Tensor, intrinsics: Tensor) -> Tensor:
        return self._load()(images, intrinsics)
