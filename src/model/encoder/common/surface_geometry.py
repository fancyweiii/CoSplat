from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def normalized_image_grid(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Return pixel-center coordinates in the normalized [0, 1] camera convention."""
    y = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    x = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)
    return grid.unsqueeze(0).expand(batch_size, -1, -1, -1)


def camera_rays(intrinsics: Tensor, height: int, width: int) -> Tensor:
    """Return unit camera-space rays as [B, V, 3, H, W]."""
    batch, views = intrinsics.shape[:2]
    grid = normalized_image_grid(
        batch * views,
        height,
        width,
        intrinsics.device,
        intrinsics.dtype,
    )
    homogeneous = torch.cat((grid, torch.ones_like(grid[..., :1])), dim=-1)
    inverse_intrinsics = intrinsics.reshape(-1, 3, 3).inverse()
    rays = torch.einsum("bij,bhwj->bhwi", inverse_intrinsics, homogeneous)
    rays = F.normalize(rays, dim=-1)
    return rays.permute(0, 3, 1, 2).reshape(batch, views, 3, height, width)


def camera_normals_to_rotation(normals: Tensor, eps: float = 1e-6) -> Tensor:
    """Build camera-space tangent frames whose third axis is ``normals``.

    A normal determines the surfel plane but not its in-plane roll. Project the
    camera x axis onto the tangent plane to choose that remaining degree of
    freedom, falling back to the camera y axis near the x-axis singularity.

    Args:
        normals: Camera-space normals with shape [B, V, 3, H, W].

    Returns:
        Right-handed rotation matrices with shape [B, V, H, W, 3, 3].
    """
    if normals.ndim != 5 or normals.shape[2] != 3:
        raise ValueError("Normals must have shape [B,V,3,H,W].")

    normal = F.normalize(normals, dim=2, eps=eps).permute(0, 1, 3, 4, 2)
    camera_x = torch.zeros_like(normal)
    camera_x[..., 0] = 1.0
    tangent_x = camera_x - (camera_x * normal).sum(dim=-1, keepdim=True) * normal

    camera_y = torch.zeros_like(normal)
    camera_y[..., 1] = 1.0
    fallback_x = camera_y - (camera_y * normal).sum(dim=-1, keepdim=True) * normal
    use_fallback = tangent_x.norm(dim=-1, keepdim=True) <= eps
    tangent_x = torch.where(use_fallback, fallback_x, tangent_x)
    tangent_x = F.normalize(tangent_x, dim=-1, eps=eps)
    tangent_y = F.normalize(torch.cross(normal, tangent_x, dim=-1), dim=-1, eps=eps)

    return torch.stack((tangent_x, tangent_y, normal), dim=-1)


def _camera_points(depth: Tensor, intrinsics: Tensor) -> tuple[Tensor, Tensor]:
    batch, views, height, width = depth.shape
    grid = normalized_image_grid(
        batch * views,
        height,
        width,
        depth.device,
        depth.dtype,
    )
    homogeneous = torch.cat((grid, torch.ones_like(grid[..., :1])), dim=-1)
    inverse_intrinsics = intrinsics.reshape(-1, 3, 3).inverse()
    rays = torch.einsum("bij,bhwj->bhwi", inverse_intrinsics, homogeneous)
    points = rays * depth.reshape(-1, height, width, 1)
    return points, rays


def _neighbor_tangent(
    center_points: Tensor,
    center_depth: Tensor,
    negative_points: Tensor,
    negative_depth: Tensor,
    positive_points: Tensor,
    positive_depth: Tensor,
    relative_depth_threshold: float,
) -> tuple[Tensor, Tensor]:
    eps = torch.finfo(center_depth.dtype).eps
    center_valid = torch.isfinite(center_depth) & (center_depth > eps)
    negative_valid = (
        torch.isfinite(negative_depth)
        & (negative_depth > eps)
        & ((negative_depth - center_depth).abs() / center_depth.clamp_min(eps) < relative_depth_threshold)
    )
    positive_valid = (
        torch.isfinite(positive_depth)
        & (positive_depth > eps)
        & ((positive_depth - center_depth).abs() / center_depth.clamp_min(eps) < relative_depth_threshold)
    )

    both = negative_valid & positive_valid
    positive_only = positive_valid & ~negative_valid
    negative_only = negative_valid & ~positive_valid

    tangent = torch.zeros_like(center_points)
    tangent = torch.where(both[..., None], positive_points - negative_points, tangent)
    tangent = torch.where(positive_only[..., None], positive_points - center_points, tangent)
    tangent = torch.where(negative_only[..., None], center_points - negative_points, tangent)
    valid = center_valid & (negative_valid | positive_valid)
    return tangent, valid


def depth_to_camera_surface(
    depth: Tensor,
    intrinsics: Tensor,
    relative_depth_threshold: float = 0.05,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build oriented normals and tangent frames from an organized depth map.

    Returns camera-space normals [B,V,3,H,W], camera-space rotation matrices
    [B,V,H,W,3,3], a reliable finite-difference mask [B,V,H,W], and unit rays.
    Normals are deterministically oriented toward the camera.
    """
    batch, views, height, width = depth.shape
    points, rays = _camera_points(depth, intrinsics)
    depth_flat = depth.reshape(-1, height, width)

    points_chw = points.permute(0, 3, 1, 2)
    depth_chw = depth_flat[:, None]
    padded_points = F.pad(points_chw, (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
    padded_depth = F.pad(depth_chw, (1, 1, 1, 1), mode="replicate")[:, 0]

    center_points = padded_points[:, 1:-1, 1:-1]
    center_depth = padded_depth[:, 1:-1, 1:-1]
    tangent_u, valid_u = _neighbor_tangent(
        center_points,
        center_depth,
        padded_points[:, 1:-1, :-2],
        padded_depth[:, 1:-1, :-2],
        padded_points[:, 1:-1, 2:],
        padded_depth[:, 1:-1, 2:],
        relative_depth_threshold,
    )
    tangent_v, valid_v = _neighbor_tangent(
        center_points,
        center_depth,
        padded_points[:, :-2, 1:-1],
        padded_depth[:, :-2, 1:-1],
        padded_points[:, 2:, 1:-1],
        padded_depth[:, 2:, 1:-1],
        relative_depth_threshold,
    )

    raw_normal = torch.cross(tangent_u, tangent_v, dim=-1)
    raw_normal_norm = raw_normal.norm(dim=-1)
    reliable = valid_u & valid_v & (raw_normal_norm > eps)
    normal = F.normalize(raw_normal, dim=-1, eps=eps)

    fallback_normal = F.normalize(-center_points, dim=-1, eps=eps)
    normal = torch.where(reliable[..., None], normal, fallback_normal)
    toward_camera = -center_points
    flip = (normal * toward_camera).sum(dim=-1, keepdim=True) < 0
    normal = torch.where(flip, -normal, normal)

    tangent_u_projected = tangent_u - (tangent_u * normal).sum(dim=-1, keepdim=True) * normal
    tangent_reliable = reliable & (tangent_u_projected.norm(dim=-1) > eps)

    least_aligned_axis = normal.abs().argmin(dim=-1)
    fallback_axis = F.one_hot(least_aligned_axis, num_classes=3).to(normal.dtype)
    fallback_tangent = F.normalize(torch.cross(fallback_axis, normal, dim=-1), dim=-1, eps=eps)
    tangent_x = F.normalize(tangent_u_projected, dim=-1, eps=eps)
    tangent_x = torch.where(tangent_reliable[..., None], tangent_x, fallback_tangent)
    tangent_y = F.normalize(torch.cross(normal, tangent_x, dim=-1), dim=-1, eps=eps)

    rotation = torch.stack((tangent_x, tangent_y, normal), dim=-1)
    normal = normal.permute(0, 3, 1, 2).reshape(batch, views, 3, height, width)
    rotation = rotation.reshape(batch, views, height, width, 3, 3)
    reliable = reliable.reshape(batch, views, height, width)
    unit_rays = F.normalize(rays, dim=-1, eps=eps)
    unit_rays = unit_rays.permute(0, 3, 1, 2).reshape(batch, views, 3, height, width)
    return normal, rotation, reliable, unit_rays
