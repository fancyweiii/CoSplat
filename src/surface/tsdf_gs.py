from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .mesh_exporter import GSMeshExporter


@dataclass
class TsdfGsCfg:
    voxel_size: float = 0.002
    sdf_truc: float = 0.01
    depth_truc: float = 5.0
    num_cluster: int = 1
    min_component_triangles: int = 300
    bounded: bool = True
    mesh_res: int = 1024
    use_train_view: bool = True
    use_val_view: bool = False
    enable_reprojection_filter: bool = True
    reprojection_pixel_threshold: float = 1.0
    reprojection_depth_threshold: float = 0.01
    min_reprojection_view_support: int = 2
    enable_mask_support_filter: bool = True
    min_mask_view_support: int = 2
    mask_dilation_radius: int = 1
    enable_first_hit_filter: bool = True
    first_hit_ray_scale: int = 4
    raycast_chunk_size: int = 65536


@dataclass
class TsdfGsCfgWrapper:
    tsdf_gs: TsdfGsCfg


class TsdfGs(GSMeshExporter[TsdfGsCfg, TsdfGsCfgWrapper]):
    @torch.no_grad()
    def extract_mesh_bounded(self, mask_background: bool = False):
        self.estimate_bounding_sphere()

        depthmaps = self.depthmaps
        if self.cfg.enable_reprojection_filter:
            depthmaps = self.filter_depthmaps_by_reprojection()

        depth_trunc = (
            self.radius * 2.0 if self.cfg.depth_truc < 0 else self.cfg.depth_truc
        )
        voxel_size = (
            depth_trunc / self.cfg.mesh_res
            if self.cfg.voxel_size < 0
            else self.cfg.voxel_size
        )
        sdf_trunc = 5.0 * voxel_size if self.cfg.sdf_truc < 0 else self.cfg.sdf_truc

        print(
            "Running TSDF integration "
            f"(voxel_size={voxel_size}, sdf_trunc={sdf_trunc}, "
            f"depth_trunc={depth_trunc})"
        )
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

        for index, (rgb, depth, intrinsic, extrinsic) in enumerate(
            zip(self.rgbmaps, depthmaps, self.intrinsics, self.extrinsics)
        ):
            depth = depth.clone()
            mask = self.gt_alpha_masks[index]
            if mask_background and mask is not None:
                depth[mask < 0.5] = 0

            rgb_u8 = np.asarray(
                rgb.permute(1, 2, 0).cpu().numpy() * 255,
                order="C",
                dtype=np.uint8,
            )
            depth_f32 = np.asarray(depth.cpu().numpy(), order="C", dtype=np.float32)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(rgb_u8),
                o3d.geometry.Image(depth_f32),
                depth_trunc=depth_trunc,
                convert_rgb_to_intensity=False,
                depth_scale=1.0,
            )
            height, width = rgb.shape[1:]
            volume.integrate(
                rgbd,
                intrinsic=self.convert_intrinsics(intrinsic, width, height),
                extrinsic=extrinsic,
            )
        return volume.extract_triangle_mesh()

    def main(
        self,
        prediction_train: DecoderOutput,
        prediction_val: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        output: str,
    ) -> str:
        del gaussians
        output_dir = Path(output)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.extrinsics = []
        self.intrinsics = []
        self.rgbmaps = []
        self.depthmaps = []
        self.gt_alpha_masks = []

        if self.cfg.use_train_view:
            self.add_views(prediction_train, batch["context"])
        if self.cfg.use_val_view:
            self.add_views(prediction_val, batch["target"])
        if not self.extrinsics:
            raise ValueError("TSDF fusion requires at least one enabled view group.")
        if not self.cfg.bounded:
            raise NotImplementedError(
                "Only bounded TSDF mesh extraction is implemented."
            )

        self.validate_filter_configuration()
        mesh = self.extract_mesh_bounded(mask_background=self.has_complete_masks())
        if len(mesh.triangles) == 0:
            raise RuntimeError(
                "TSDF produced an empty mesh after reprojection filtering. "
                "Inspect the per-view kept-pixel ratios or relax the thresholds."
            )
        raw_path = output_dir / "TSDF_gs_mesh.ply"
        o3d.io.write_triangle_mesh(str(raw_path), mesh)

        if self.cfg.enable_mask_support_filter:
            mesh = self.filter_mesh_by_mask_support(mesh)
        if self.cfg.enable_first_hit_filter:
            mesh = self.filter_mesh_by_first_hits(mesh)
        supported_path = output_dir / "TSDF_gs_supported_mesh.ply"
        o3d.io.write_triangle_mesh(str(supported_path), mesh)

        mesh_post = self.post_process_mesh(
            mesh,
            cluster_to_keep=self.cfg.num_cluster,
            min_component_triangles=self.cfg.min_component_triangles,
        )
        mesh_post.compute_vertex_normals()
        post_path = output_dir / "TSDF_gs_post_mesh.ply"
        o3d.io.write_triangle_mesh(str(post_path), mesh_post)
        print(f"Exported mesh to {post_path}")
        return str(post_path)

    def add_views(self, prediction: DecoderOutput, views: dict) -> None:
        if prediction.depth is None:
            raise ValueError("TSDF fusion requires depth output.")

        depths = prediction.depth[0].detach()
        images = prediction.color[0].detach()
        masks = views.get("mask")
        masks = None if masks is None else masks[0].detach()

        for index in range(depths.shape[0]):
            self.extrinsics.append(
                views["extrinsics"][0, index].double().inverse().cpu().numpy()
            )
            self.intrinsics.append(
                views["intrinsics"][0, index].double().cpu().numpy()
            )
            self.rgbmaps.append(images[index])
            self.depthmaps.append(depths[index])
            self.gt_alpha_masks.append(None if masks is None else masks[index, 0])

    def has_complete_masks(self) -> bool:
        return bool(self.gt_alpha_masks) and all(
            mask is not None for mask in self.gt_alpha_masks
        )

    def validate_filter_configuration(self) -> None:
        num_views = len(self.depthmaps)
        if self.cfg.enable_reprojection_filter:
            if not 1 <= self.cfg.min_reprojection_view_support <= num_views:
                raise ValueError(
                    "min_reprojection_view_support must be in "
                    f"[1, {num_views}], got "
                    f"{self.cfg.min_reprojection_view_support}."
                )
            if self.cfg.reprojection_pixel_threshold <= 0:
                raise ValueError("reprojection_pixel_threshold must be positive.")
            if self.cfg.reprojection_depth_threshold <= 0:
                raise ValueError("reprojection_depth_threshold must be positive.")
        if self.cfg.enable_mask_support_filter or self.cfg.enable_first_hit_filter:
            if not self.has_complete_masks():
                raise ValueError(
                    "Mask-support and first-hit mesh filtering require a foreground "
                    "mask for every fused input view."
                )
        if self.cfg.enable_mask_support_filter and not (
            1 <= self.cfg.min_mask_view_support <= num_views
        ):
            raise ValueError(
                f"min_mask_view_support must be in [1, {num_views}], got "
                f"{self.cfg.min_mask_view_support}."
            )
        if self.cfg.mask_dilation_radius < 0:
            raise ValueError("mask_dilation_radius must be non-negative.")
        if self.cfg.raycast_chunk_size <= 0:
            raise ValueError("raycast_chunk_size must be positive.")
        if self.cfg.first_hit_ray_scale < 1:
            raise ValueError("first_hit_ray_scale must be at least 1.")
        if self.cfg.min_component_triangles < 0:
            raise ValueError("min_component_triangles must be non-negative.")

    @staticmethod
    def pixel_intrinsic(
        intrinsic: np.ndarray,
        width: int,
        height: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        intrinsic_px = torch.as_tensor(intrinsic, device=device, dtype=dtype).clone()
        intrinsic_px[0, :] *= width
        intrinsic_px[1, :] *= height
        return intrinsic_px

    @staticmethod
    def sample_image(
        image: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        mode: str,
    ) -> torch.Tensor:
        height, width = image.shape
        grid_x = x / max(width - 1, 1) * 2.0 - 1.0
        grid_y = y / max(height - 1, 1) * 2.0 - 1.0
        grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
        return F.grid_sample(
            image[None, None],
            grid,
            mode=mode,
            padding_mode="zeros",
            align_corners=True,
        )[0, 0]

    @torch.no_grad()
    def check_geometric_consistency(
        self,
        ref_index: int,
        src_index: int,
        ref_depth: torch.Tensor,
        src_depth: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reproject one source depth into a reference view and test agreement."""
        device = ref_depth.device
        dtype = ref_depth.dtype
        height, width = ref_depth.shape
        if src_depth.shape != ref_depth.shape:
            raise ValueError(
                "All TSDF depth maps must share one shape for reprojection "
                f"filtering, got {ref_depth.shape} and {src_depth.shape}."
            )

        ref_intrinsic = self.pixel_intrinsic(
            self.intrinsics[ref_index], width, height, device, dtype
        )
        src_intrinsic = self.pixel_intrinsic(
            self.intrinsics[src_index], width, height, device, dtype
        )
        ref_extrinsic = torch.as_tensor(
            self.extrinsics[ref_index], device=device, dtype=dtype
        )
        src_extrinsic = torch.as_tensor(
            self.extrinsics[src_index], device=device, dtype=dtype
        )

        y_ref, x_ref = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype),
            indexing="ij",
        )
        pixels_ref = torch.stack(
            (x_ref, y_ref, torch.ones_like(x_ref)), dim=0
        ).reshape(3, -1)
        xyz_ref = torch.linalg.solve(ref_intrinsic, pixels_ref)
        xyz_ref *= ref_depth.reshape(1, -1)
        xyz_ref_h = torch.cat(
            (xyz_ref, torch.ones_like(xyz_ref[:1])), dim=0
        )
        xyz_world = torch.linalg.solve(ref_extrinsic, xyz_ref_h)
        xyz_src = src_extrinsic @ xyz_world
        projected_src = src_intrinsic @ xyz_src[:3]
        src_z = xyz_src[2].reshape(height, width)
        x_src = (projected_src[0] / projected_src[2].clamp_min(1e-8)).reshape(
            height, width
        )
        y_src = (projected_src[1] / projected_src[2].clamp_min(1e-8)).reshape(
            height, width
        )

        sampled_src_depth = self.sample_image(src_depth, x_src, y_src, "bilinear")
        pixels_src = torch.stack(
            (x_src, y_src, torch.ones_like(x_src)), dim=0
        ).reshape(3, -1)
        xyz_src_from_depth = torch.linalg.solve(src_intrinsic, pixels_src)
        xyz_src_from_depth *= sampled_src_depth.reshape(1, -1)
        xyz_src_from_depth_h = torch.cat(
            (xyz_src_from_depth, torch.ones_like(xyz_src_from_depth[:1])), dim=0
        )
        xyz_world_reprojected = torch.linalg.solve(
            src_extrinsic, xyz_src_from_depth_h
        )
        xyz_ref_reprojected = ref_extrinsic @ xyz_world_reprojected
        projected_ref = ref_intrinsic @ xyz_ref_reprojected[:3]
        depth_reprojected = xyz_ref_reprojected[2].reshape(height, width)
        x_reprojected = (
            projected_ref[0] / projected_ref[2].clamp_min(1e-8)
        ).reshape(height, width)
        y_reprojected = (
            projected_ref[1] / projected_ref[2].clamp_min(1e-8)
        ).reshape(height, width)

        pixel_error = torch.sqrt(
            (x_reprojected - x_ref).square()
            + (y_reprojected - y_ref).square()
        )
        relative_depth_error = (
            (depth_reprojected - ref_depth).abs() / ref_depth.clamp_min(1e-8)
        )
        valid = (
            torch.isfinite(ref_depth)
            & torch.isfinite(sampled_src_depth)
            & torch.isfinite(depth_reprojected)
            & (ref_depth > 0)
            & (src_z > 0)
            & (sampled_src_depth > 0)
            & (depth_reprojected > 0)
            & (x_src >= 0)
            & (x_src <= width - 1)
            & (y_src >= 0)
            & (y_src <= height - 1)
        )

        ref_mask = self.gt_alpha_masks[ref_index]
        src_mask = self.gt_alpha_masks[src_index]
        if ref_mask is not None:
            valid &= ref_mask.to(device=device) > 0.5
        if src_mask is not None:
            sampled_src_mask = self.sample_image(
                src_mask.to(device=device, dtype=dtype), x_src, y_src, "nearest"
            )
            valid &= sampled_src_mask > 0.5

        consistent = (
            valid
            & (pixel_error < self.cfg.reprojection_pixel_threshold)
            & (relative_depth_error < self.cfg.reprojection_depth_threshold)
        )
        return consistent, depth_reprojected

    @torch.no_grad()
    def filter_depthmaps_by_reprojection(self) -> list[torch.Tensor]:
        source_depthmaps = [depth.clone() for depth in self.depthmaps]
        filtered_depthmaps = []
        for ref_index, ref_depth in enumerate(source_depthmaps):
            base_valid = torch.isfinite(ref_depth) & (ref_depth > 0)
            ref_mask = self.gt_alpha_masks[ref_index]
            if ref_mask is not None:
                base_valid &= ref_mask.to(device=ref_depth.device) > 0.5

            support = base_valid.to(torch.int16)
            depth_sum = torch.where(base_valid, ref_depth, torch.zeros_like(ref_depth))
            for src_index, src_depth in enumerate(source_depthmaps):
                if src_index == ref_index:
                    continue
                consistent, depth_reprojected = self.check_geometric_consistency(
                    ref_index, src_index, ref_depth, src_depth
                )
                support += consistent.to(support.dtype)
                depth_sum += torch.where(
                    consistent, depth_reprojected, torch.zeros_like(depth_reprojected)
                )

            keep = support >= self.cfg.min_reprojection_view_support
            filtered = depth_sum / support.clamp_min(1).to(depth_sum.dtype)
            filtered[~keep] = 0
            filtered_depthmaps.append(filtered)
            print(
                "Reprojection filtering view "
                f"{ref_index}: kept {int(keep.sum())}/{keep.numel()} pixels "
                f"({float(keep.float().mean()):.2%}), "
                f"support>={self.cfg.min_reprojection_view_support}"
            )
        if not any(bool((depth > 0).any()) for depth in filtered_depthmaps):
            raise RuntimeError(
                "Reprojection filtering removed every depth pixel. Relax the "
                "pixel/depth thresholds or the minimum view support."
            )
        return filtered_depthmaps

    def dilated_masks_numpy(self) -> list[np.ndarray]:
        masks = []
        radius = self.cfg.mask_dilation_radius
        for mask in self.gt_alpha_masks:
            if mask is None:
                raise ValueError("A foreground mask is missing.")
            mask_tensor = (mask.detach().float() > 0.5).float()[None, None]
            if radius > 0:
                kernel_size = 2 * radius + 1
                mask_tensor = F.max_pool2d(
                    mask_tensor,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=radius,
                )
            masks.append(mask_tensor[0, 0].cpu().numpy() > 0.5)
        return masks

    def filter_mesh_by_mask_support(
        self, mesh: o3d.geometry.TriangleMesh
    ) -> o3d.geometry.TriangleMesh:
        if len(mesh.triangles) == 0:
            return mesh
        vertices = np.asarray(mesh.vertices)
        vertices_h = np.concatenate(
            (vertices, np.ones((len(vertices), 1), dtype=vertices.dtype)), axis=1
        )
        support = np.zeros(len(vertices), dtype=np.int16)
        masks = self.dilated_masks_numpy()

        for mask, intrinsic, extrinsic in zip(
            masks, self.intrinsics, self.extrinsics
        ):
            height, width = mask.shape
            intrinsic_px = intrinsic.copy()
            intrinsic_px[0, :] *= width
            intrinsic_px[1, :] *= height
            camera_points = (extrinsic @ vertices_h.T)[:3]
            projected = intrinsic_px @ camera_points
            z = camera_points[2]
            safe_z = np.where(np.isfinite(z) & (z > 0), z, 1.0)
            x = np.rint(projected[0] / safe_z).astype(np.int64)
            y = np.rint(projected[1] / safe_z).astype(np.int64)
            valid = (
                np.isfinite(projected).all(axis=0)
                & (z > 0)
                & (x >= 0)
                & (x < width)
                & (y >= 0)
                & (y < height)
            )
            view_support = np.zeros(len(vertices), dtype=bool)
            view_support[valid] = mask[y[valid], x[valid]]
            support += view_support.astype(support.dtype)

        vertex_keep = support >= self.cfg.min_mask_view_support
        triangles = np.asarray(mesh.triangles)
        triangle_keep = vertex_keep[triangles].all(axis=1)
        original_vertices = len(mesh.vertices)
        original_triangles = len(mesh.triangles)
        mesh.remove_triangles_by_mask(~triangle_keep)
        mesh.remove_unreferenced_vertices()
        print(
            "Foreground-mask support filtering: "
            f"vertices {original_vertices}->{len(mesh.vertices)}, "
            f"triangles {original_triangles}->{len(mesh.triangles)}, "
            f"support>={self.cfg.min_mask_view_support}/{len(masks)}"
        )
        if len(mesh.triangles) == 0:
            raise RuntimeError(
                "Foreground-mask support filtering removed the entire mesh. "
                "Check camera coordinates/masks or relax min_mask_view_support."
            )
        return mesh

    def filter_mesh_by_first_hits(
        self, mesh: o3d.geometry.TriangleMesh
    ) -> o3d.geometry.TriangleMesh:
        """Keep the union of first-hit faces from all foreground input rays."""
        if len(mesh.triangles) == 0:
            return mesh
        tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(tensor_mesh)
        triangle_count = len(mesh.triangles)
        triangle_keep = np.zeros(triangle_count, dtype=bool)
        masks = self.dilated_masks_numpy()

        for view_index, (mask, intrinsic, extrinsic) in enumerate(
            zip(masks, self.intrinsics, self.extrinsics)
        ):
            if self.cfg.first_hit_ray_scale > 1:
                mask_tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
                mask = F.interpolate(
                    mask_tensor,
                    scale_factor=self.cfg.first_hit_ray_scale,
                    mode="nearest",
                )[0, 0].numpy() > 0.5
            height, width = mask.shape
            y, x = np.nonzero(mask)
            intrinsic_px = intrinsic.copy()
            intrinsic_px[0, :] *= width
            intrinsic_px[1, :] *= height
            directions_camera = np.stack(
                (
                    (x - intrinsic_px[0, 2]) / intrinsic_px[0, 0],
                    (y - intrinsic_px[1, 2]) / intrinsic_px[1, 1],
                    np.ones_like(x, dtype=np.float64),
                ),
                axis=1,
            )
            camera_to_world = np.linalg.inv(extrinsic)
            directions_world = directions_camera @ camera_to_world[:3, :3].T
            directions_world /= np.linalg.norm(
                directions_world, axis=1, keepdims=True
            ).clip(min=1e-8)
            origins = np.broadcast_to(
                camera_to_world[:3, 3], directions_world.shape
            )
            rays = np.concatenate((origins, directions_world), axis=1).astype(
                np.float32
            )

            hit_count = 0
            for start in range(0, len(rays), self.cfg.raycast_chunk_size):
                ray_chunk = o3d.core.Tensor(
                    rays[start : start + self.cfg.raycast_chunk_size]
                )
                primitive_ids = scene.cast_rays(ray_chunk)["primitive_ids"]
                primitive_ids = primitive_ids.numpy().astype(np.int64)
                valid_hits = primitive_ids[
                    (primitive_ids >= 0) & (primitive_ids < triangle_count)
                ]
                triangle_keep[valid_hits] = True
                hit_count += len(valid_hits)
            print(
                f"First-hit ray filtering view {view_index}: "
                f"{hit_count}/{len(rays)} foreground rays hit the mesh"
            )

        original_triangles = len(mesh.triangles)
        if not triangle_keep.any():
            raise RuntimeError(
                "No foreground camera ray hit the mesh. Check the extrinsic "
                "convention, normalized intrinsics, and foreground masks."
            )
        mesh.remove_triangles_by_mask(~triangle_keep)
        mesh.remove_unreferenced_vertices()
        mesh.remove_degenerate_triangles()
        print(
            "First-hit surface filtering: "
            f"triangles {original_triangles}->{len(mesh.triangles)}"
        )
        return mesh

    @staticmethod
    def convert_intrinsics(
        intrinsics: np.ndarray,
        width: int,
        height: int,
    ) -> o3d.camera.PinholeCameraIntrinsic:
        return o3d.camera.PinholeCameraIntrinsic(
            width=width,
            height=height,
            fx=float(intrinsics[0, 0] * width),
            fy=float(intrinsics[1, 1] * height),
            cx=float(intrinsics[0, 2] * width),
            cy=float(intrinsics[1, 2] * height),
        )

    def estimate_bounding_sphere(self) -> None:
        c2ws = np.asarray([np.linalg.inv(extrinsic) for extrinsic in self.extrinsics])
        camera_centers = c2ws[:, :3, 3]
        center = camera_centers.mean(axis=0)
        self.radius = float(np.linalg.norm(camera_centers - center, axis=-1).max())

    @staticmethod
    def post_process_mesh(
        mesh,
        cluster_to_keep: int = 1,
        min_component_triangles: int = 0,
    ):
        import copy

        mesh_post = copy.deepcopy(mesh)
        if len(mesh_post.triangles) == 0:
            return mesh_post

        triangle_clusters, cluster_n_triangles, _ = (
            mesh_post.cluster_connected_triangles()
        )
        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)
        if min_component_triangles > 0:
            threshold = min_component_triangles
        else:
            cluster_to_keep = max(
                1, min(cluster_to_keep, len(cluster_n_triangles))
            )
            threshold = np.sort(cluster_n_triangles)[-cluster_to_keep]
            threshold = max(int(threshold), 50)
        mesh_post.remove_triangles_by_mask(
            cluster_n_triangles[triangle_clusters] < threshold
        )
        mesh_post.remove_unreferenced_vertices()
        mesh_post.remove_degenerate_triangles()
        print(
            "Connected-component filtering: "
            f"kept components with triangles>={threshold}, "
            f"triangles {len(mesh.triangles)}->{len(mesh_post.triangles)}"
        )
        return mesh_post
