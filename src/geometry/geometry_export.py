"""Export camera-space depth and normals, and fuse them in COLMAP world units."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def camera_rays(intrinsics: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Unnormalized camera rays; K uses width/height-normalized coordinates."""
    height, width = shape
    yy, xx = np.meshgrid(
        (np.arange(height) + 0.5) / height,
        (np.arange(width) + 0.5) / width,
        indexing="ij",
    )
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    return pixels @ np.linalg.inv(np.asarray(intrinsics, dtype=np.float64)).T


def orient_normals(normals: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Normalize HWC camera normals and orient them toward the camera."""
    normals = np.asarray(normals, dtype=np.float64)
    rays = camera_rays(intrinsics, normals.shape[:2])
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    valid = np.isfinite(normals).all(axis=-1, keepdims=True) & (length > 0)
    unit = np.divide(normals, length, out=np.zeros_like(normals), where=valid)
    return np.where((unit * rays).sum(axis=-1, keepdims=True) > 0, -unit, unit)


def depth_to_normals(depth: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate camera-facing normals from valid neighboring 3D points."""
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2 or min(depth.shape) < 3:
        raise ValueError("Depth must be an HxW map with H,W >= 3")
    valid = np.isfinite(depth) & (depth > 0)
    safe_depth = np.where(valid, depth, 0)
    points = camera_rays(intrinsics, depth.shape) * safe_depth[..., None]
    du = points[1:-1, 2:] - points[1:-1, :-2]
    dv = points[2:, 1:-1] - points[:-2, 1:-1]
    cross = np.cross(du, dv)
    length = np.linalg.norm(cross, axis=-1)
    interior = valid[1:-1, 1:-1].copy()
    interior &= valid[1:-1, :-2] & valid[1:-1, 2:]
    interior &= valid[:-2, 1:-1] & valid[2:, 1:-1]
    interior &= np.isfinite(length) & (length > 0)
    mask = np.zeros(depth.shape, dtype=bool)
    mask[1:-1, 1:-1] = interior
    normals = np.zeros((*depth.shape, 3), dtype=np.float64)
    normals[1:-1, 1:-1] = np.divide(
        cross, length[..., None], out=np.zeros_like(cross), where=(length > 0)[..., None]
    )
    normals[~mask] = 0
    return orient_normals(normals, intrinsics), mask


class DepthMapFiles:
    """Reiterate saved maps for range estimation and TSDF without stacking the scene."""
    def __init__(self, paths, height, width):
        self.paths = paths
        self.shape = (len(paths), height, width)

    def __iter__(self):
        for path in self.paths:
            yield np.load(path, allow_pickle=False)


@dataclass(frozen=True)
class TsdfParameters:
    depth_trunc: float
    voxel_size: float
    sdf_trunc: float


def choose_tsdf_parameters(depths, intrinsics, far, mesh_resolution):
    """Use observed far depth and pixel footprints to bound mesh density."""
    h, w = depths.shape[-2:]
    focal_px = np.minimum(intrinsics[:, 0, 0] * w, intrinsics[:, 1, 1] * h)
    if mesh_resolution <= 0 or not (np.isfinite(focal_px).all() and (focal_px > 0).all()):
        raise ValueError("TSDF requires positive resolution and finite positive focal lengths")
    if not (np.isfinite(far).all() and (far > 0).all()):
        raise ValueError("TSDF requires finite positive far bounds")
    ranges, footprints = [], []
    for depth, focal, limit in zip(depths, focal_px, far * 1.05):
        values = depth[np.isfinite(depth) & (depth > 0) & (depth <= limit)]
        if values.size:
            median, far_percentile = np.percentile(values, (50, 99))
            ranges.append(min(float(limit), float(far_percentile) * 1.05))
            footprints.append(float(median / focal))
    if not ranges:
        return None
    # Open3D zeros values at the cutoff; keep the float32 boundary itself valid.
    depth_trunc = float(np.nextafter(np.float32(max(ranges)), np.float32(np.inf)))
    voxel_size = max(depth_trunc / mesh_resolution, 0.5 * float(np.median(footprints)))
    return TsdfParameters(depth_trunc, voxel_size, 5 * voxel_size)


def depth_colors(depth, low, high):
    """Shared linear depth range, with black for invalid pixels."""
    valid = np.isfinite(depth) & (depth > 0)
    normalized = np.full(depth.shape, 0.5)
    if high > low:
        normalized[valid] = np.clip((depth[valid] - low) / (high - low), 0, 1)
    anchors = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140],
                        [94, 201, 98], [253, 231, 37]])
    colors = np.stack([
        np.interp(normalized, np.linspace(0, 1, len(anchors)), channel)
        for channel in anchors.T
    ], axis=-1).round().astype(np.uint8)
    colors[~valid] = 0
    return colors


def normal_colors(normals, valid):
    """Map camera-space XYZ from [-1, 1] to RGB, with black for invalid pixels."""
    colors = np.zeros(normals.shape, dtype=np.uint8)
    colors[valid] = np.rint((np.clip(normals[valid], -1, 1) + 1) * 127.5).astype(np.uint8)
    return colors


def save_mesh(o3d, directory, depths, rgb, intrinsics, c2w, far, mesh_resolution,
              min_component_triangles):
    params = choose_tsdf_parameters(depths, intrinsics, far, mesh_resolution)
    if params is None:
        return {"status": "empty", "reason": "no valid predicted depth within the fusion range"}
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=params.voxel_size,
        sdf_trunc=params.sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        depth_sampling_stride=1,
    )
    h, w = depths.shape[-2:]
    counts = []
    for depth, color, k, pose, limit in zip(depths, rgb, intrinsics, c2w, far * 1.05):
        valid = np.isfinite(depth) & (depth > 0) & (depth <= limit) & (depth < params.depth_trunc)
        counts.append(int(valid.sum()))
        if not valid.any():
            continue
        depth = np.ascontiguousarray(np.where(valid, depth, 0), dtype=np.float32)
        color = np.ascontiguousarray(np.rint(np.clip(color, 0, 1) * 255), dtype=np.uint8)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color), o3d.geometry.Image(depth),
            depth_scale=1.0, depth_trunc=params.depth_trunc, convert_rgb_to_intensity=False,
        )
        # The model locates centers at (x+.5)/W, (y+.5)/H; Open3D uses integer pixels.
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            w, h, float(k[0, 0] * w), float(k[1, 1] * h),
            float(k[0, 2] * w - 0.5), float(k[1, 2] * h - 0.5),
        )
        volume.integrate(rgbd, intrinsic, np.linalg.inv(pose))
    mesh = volume.extract_triangle_mesh()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    metadata = {**asdict(params), "fused_pixels_per_view": counts,
                "raw_triangles": len(mesh.triangles)}
    if not len(mesh.triangles):
        return {**metadata, "status": "empty", "reason": "TSDF extracted no triangles"}
    if min_component_triangles:
        labels, counts, _ = mesh.cluster_connected_triangles()
        counts = np.asarray(counts)
        threshold = min(min_component_triangles, int(counts.max()))
        mesh.remove_triangles_by_mask(counts[np.asarray(labels)] < threshold)
        mesh.remove_unreferenced_vertices()
        metadata["effective_min_component_triangles"] = threshold
    mesh.compute_vertex_normals()
    filename = "TSDF_mesh.ply"
    if not o3d.io.write_triangle_mesh(str(directory / filename), mesh):
        raise OSError(f"Could not save TSDF mesh: {directory / filename}")
    return {**metadata, "status": "saved", "file": filename,
            "vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}
