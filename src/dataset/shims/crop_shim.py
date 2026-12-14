import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float
from PIL import Image
from torch import Tensor
import torch.nn.functional as F

from ..types import AnyExample, AnyViews


def rescale(
    image: Float[Tensor, "c h_in w_in"],
    shape: tuple[int, int],
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> Float[Tensor, "c h_out w_out"]:
    h, w = shape
    image_new = (image * 255).clip(min=0, max=255).type(torch.uint8)
    image_new = rearrange(image_new, "c h w -> h w c").detach().cpu().numpy()
    if image_new.shape[-1] == 1:
        image_new = Image.fromarray(image_new[..., 0], mode="L")
    else:
        image_new = Image.fromarray(image_new)
    image_new = image_new.resize((w, h), resample)
    image_new = np.array(image_new) / 255
    if image_new.ndim == 2:
        image_new = image_new[..., None]
    image_new = torch.tensor(image_new, dtype=image.dtype, device=image.device)
    return rearrange(image_new, "h w c -> c h w")


def center_crop(
    images: Float[Tensor, "*#batch c h w"],
    intrinsics: Float[Tensor, "*#batch 3 3"],
    shape: tuple[int, int],
    depths: None | Float[Tensor, "*#batch h w"],
) -> (
    tuple[
        Float[Tensor, "*#batch c h_out w_out"],  # updated images
        Float[Tensor, "*#batch 3 3"],  # updated intrinsics
    ]
    | tuple[
        Float[Tensor, "*#batch c h_out w_out"],  # updated images
        Float[Tensor, "*#batch 3 3"],  # updated intrinsics
        Float[Tensor, "*#batch h_out w_out"],  # updated depths
    ]
):
    *_, h_in, w_in = images.shape
    h_out, w_out = shape

    # Note that odd input dimensions induce half-pixel misalignments.
    row = (h_in - h_out) // 2
    col = (w_in - w_out) // 2

    # Center-crop the image.
    images = images[..., :, row : row + h_out, col : col + w_out]

    # Adjust the intrinsics to account for the cropping.
    intrinsics = intrinsics.clone()
    intrinsics[..., 0, 0] *= w_in / w_out  # fx
    intrinsics[..., 1, 1] *= h_in / h_out  # fy
    intrinsics[..., 0, 2] = (intrinsics[..., 0, 2] * w_in - col) / w_out  # cx
    intrinsics[..., 1, 2] = (intrinsics[..., 1, 2] * h_in - row) / h_out  # cy

    if depths is not None:
        depths = depths[..., :, row : row + h_out, col : col + w_out]
        return images, intrinsics, depths

    return images, intrinsics


def rescale_and_crop(
    images: Float[Tensor, "*#batch c h w"],
    intrinsics: Float[Tensor, "*#batch 3 3"],
    shape: tuple[int, int],
    depths: None | Float[Tensor, "*#batch depth_h depth_w"],
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> (
    tuple[
        Float[Tensor, "*#batch c h_out w_out"],  # updated images
        Float[Tensor, "*#batch 3 3"],  # updated intrinsics
    ]
    | tuple[
        Float[Tensor, "*#batch c h_out w_out"],  # updated images
        Float[Tensor, "*#batch 3 3"],  # updated intrinsics
        Float[Tensor, "*#batch h_out w_out"],  # updated depths
    ]
):
    *_, h_in, w_in = images.shape
    h_out, w_out = shape
    assert h_out <= h_in and w_out <= w_in

    scale_factor = max(h_out / h_in, w_out / w_in)
    h_scaled = round(h_in * scale_factor)
    w_scaled = round(w_in * scale_factor)
    assert h_scaled == h_out or w_scaled == w_out

    # Reshape the images to the correct size. Assume we don't have to worry about
    # changing the intrinsics based on how the images are rounded.
    *batch, c, h, w = images.shape
    images = images.reshape(-1, c, h, w)
    images = torch.stack(
        [rescale(image, (h_scaled, w_scaled), resample=resample) for image in images]
    )
    images = images.reshape(*batch, c, h_scaled, w_scaled)

    # Depth may be stored at a lower native resolution than RGB. Align it
    # directly to the resized training view with nearest-neighbor sampling,
    # then apply the same center crop below. This avoids materializing a
    # source-resolution depth map and prevents invalid zero values from
    # bleeding into foreground depth.
    if depths is not None:
        depth_batch = depths.shape[:-2]
        depth_h, depth_w = depths.shape[-2:]
        depth_flat = depths.reshape(-1, 1, depth_h, depth_w)
        valid_flat = torch.isfinite(depth_flat) & (depth_flat > 0.0)
        depth_flat = F.interpolate(
            torch.where(valid_flat, depth_flat, torch.zeros_like(depth_flat)),
            size=(h_scaled, w_scaled),
            mode="nearest",
        )
        depths = depth_flat.reshape(*depth_batch, h_scaled, w_scaled)

    return center_crop(images, intrinsics, shape, depths=depths)


def apply_crop_shim_to_views(views: AnyViews, shape: tuple[int, int]) -> AnyViews:
    *_, h_in, w_in = views["image"].shape
    h_out, w_out = shape
    scale_factor = max(h_out / h_in, w_out / w_in)
    h_scaled = round(h_in * scale_factor)
    w_scaled = round(w_in * scale_factor)

    depth_gt = views.get("depth_gt")
    result = rescale_and_crop(
        views["image"], views["intrinsics"], shape, depths=depth_gt
    )
    if depth_gt is None:
        images, intrinsics = result
    else:
        images, intrinsics, depth_gt = result
    cropped = {
        **views,
        "image": images,
        "intrinsics": intrinsics,
    }
    if depth_gt is not None:
        cropped["depth_gt"] = depth_gt
    if "normal_teacher" in views:
        normal = views["normal_teacher"]
        *normal_batch, channels, normal_h, normal_w = normal.shape
        if channels != 3 or (normal_h, normal_w) != (h_in, w_in):
            raise ValueError(
                "normal_teacher must have shape [...,3,H,W] matching the images, got "
                f"{tuple(normal.shape)} and image shape {tuple(views['image'].shape)}."
            )
        normal = F.interpolate(
            normal.reshape(-1, 3, normal_h, normal_w),
            size=(h_scaled, w_scaled),
            mode="nearest",
        )
        row = (h_scaled - h_out) // 2
        col = (w_scaled - w_out) // 2
        normal = normal[..., row : row + h_out, col : col + w_out]
        normal = normal.reshape(*normal_batch, 3, h_out, w_out)
        normal_norm = normal.norm(dim=-3, keepdim=True)
        normal_valid = torch.isfinite(normal).all(dim=-3, keepdim=True) & (
            normal_norm > 1e-6
        )
        normal = torch.where(
            normal_valid,
            torch.nan_to_num(normal) / normal_norm.clamp_min(1e-6),
            torch.zeros_like(normal),
        )
        cropped["normal_teacher"] = normal
    if "mask" in views:
        masks, _ = rescale_and_crop(
            views["mask"],
            views["intrinsics"],
            shape,
            depths=None,
            resample=Image.Resampling.NEAREST,
        )
        cropped["mask"] = masks
    return cropped


def apply_crop_shim(example: AnyExample, shape: tuple[int, int]) -> AnyExample:
    """Crop images in the example."""
    return {
        **example,
        "context": apply_crop_shim_to_views(example["context"], shape),
        "target": apply_crop_shim_to_views(example["target"], shape),
    }
