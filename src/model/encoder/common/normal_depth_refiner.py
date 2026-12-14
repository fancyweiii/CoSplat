from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .surface_geometry import normalized_image_grid


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class _FeatureBlock2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.block(inputs)


class _LocalMatchingFPN(nn.Module):
    """Fuse DPT context features with the highest-resolution MV feature."""

    def __init__(
        self,
        context_channels: int,
        mv_channels: int,
        matching_channels: int,
    ) -> None:
        super().__init__()
        self.context_quarter = nn.Conv2d(context_channels, matching_channels, 1)
        self.context_half = nn.Conv2d(context_channels, matching_channels, 1)
        self.context_full = nn.Conv2d(context_channels, matching_channels, 1)
        self.mv_quarter = nn.Conv2d(mv_channels, matching_channels, 1)
        self.fuse_quarter = _FeatureBlock2d(2 * matching_channels, matching_channels)
        self.fuse_half = _FeatureBlock2d(2 * matching_channels, matching_channels)
        self.fuse_full = _FeatureBlock2d(2 * matching_channels, matching_channels)

    def forward(
        self,
        context_pyramid: dict[str, Tensor],
        mv_features: Tensor,
    ) -> Tensor:
        required = {"quarter", "half", "full"}
        if set(context_pyramid) != required:
            raise ValueError(
                "context_pyramid must contain exactly quarter, half and full"
            )
        quarter = self.context_quarter(context_pyramid["quarter"])
        mv_quarter = self.mv_quarter(
            F.interpolate(
                mv_features,
                size=quarter.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        quarter = self.fuse_quarter(torch.cat((quarter, mv_quarter), dim=1))

        half_context = self.context_half(context_pyramid["half"])
        half = F.interpolate(
            quarter,
            size=half_context.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        half = self.fuse_half(torch.cat((half_context, half), dim=1))

        full_context = self.context_full(context_pyramid["full"])
        full = F.interpolate(
            half,
            size=full_context.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        full = self.fuse_full(torch.cat((full_context, full), dim=1))
        return F.normalize(full, dim=1, eps=1e-6)


class _SeparableVolumeBlock(nn.Module):
    """Regularize the candidate and image axes without spatial pooling."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, (3, 1, 1), padding=(1, 0, 0)),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, (1, 3, 3), padding=(0, 1, 1)),
        )

    def forward(self, volume: Tensor) -> Tensor:
        return volume + self.block(volume)


class _CostVolumeRegularizer3D(nn.Module):
    def __init__(self, in_channels: int, channels: int) -> None:
        super().__init__()
        self.input = nn.Conv3d(in_channels, channels, 1)
        self.blocks = nn.Sequential(
            _SeparableVolumeBlock(channels),
            _SeparableVolumeBlock(channels),
            _SeparableVolumeBlock(channels),
        )
        self.output = nn.Sequential(
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
            nn.Conv3d(channels, 1, 1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, volume: Tensor, base_logits: Tensor) -> Tensor:
        residual = self.output(self.blocks(self.input(volume)))[:, 0]
        return base_logits + residual


class NormalGuidedCostVolumeRefiner(nn.Module):
    """Use local chained plane propagation to refine depth.

    Sixteen proposals follow eight paths out to radius two.  Geometrically
    valid residuals set a regular nine-bin inverse-depth axis, while path and
    reprojection confidence are used only when splatting propagation votes.
    """

    _DIRECTIONS = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    _MAX_DILATION = 2
    _OFFSETS = (
        (-1, -1), (-2, -2),
        (-1, 0), (-2, 0),
        (-1, 1), (-2, 2),
        (0, -1), (0, -2),
        (0, 1), (0, 2),
        (1, -1), (2, -2),
        (1, 0), (2, 0),
        (1, 1), (2, 2),
    )

    def __init__(
        self,
        feature_channels: int,
        mv_feature_channels: int = 128,
        matching_channels: int = 32,
        matching_groups: int = 8,
        num_candidates: int = 9,
        regularizer_channels: int = 16,
        num_source_views: int = 2,
        min_relative_inv_range: float = 0.02,
        max_relative_inv_range: float = 0.15,
        range_margin: float = 0.01,
        reprojection_tau: float = 1.0,
        reprojection_max_error: float = 1.0,
        relative_depth_edge_threshold: float = 0.05,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_candidates != 9:
            raise ValueError("the local refiner currently requires 9 candidates")
        if matching_channels <= 0 or matching_channels % matching_groups != 0:
            raise ValueError("matching_channels must be divisible by matching_groups")
        if num_source_views <= 0:
            raise ValueError("num_source_views must be positive")
        if not 0.0 < min_relative_inv_range <= max_relative_inv_range < 1.0:
            raise ValueError("relative inverse-depth ranges must satisfy 0 < min <= max < 1")
        if range_margin < 0.0:
            raise ValueError("range_margin must be nonnegative")
        if reprojection_tau <= 0.0 or reprojection_max_error <= 0.0:
            raise ValueError("reprojection parameters must be positive")
        if relative_depth_edge_threshold <= 0.0:
            raise ValueError("relative_depth_edge_threshold must be positive")

        self.num_candidates = num_candidates
        self.matching_groups = matching_groups
        self.num_source_views = num_source_views
        self.min_relative_inv_range = min_relative_inv_range
        self.max_relative_inv_range = max_relative_inv_range
        self.range_margin = range_margin
        self.reprojection_tau = reprojection_tau
        self.reprojection_max_error = reprojection_max_error
        self.relative_depth_edge_threshold = relative_depth_edge_threshold
        self.eps = eps
        self.matching_fpn = _LocalMatchingFPN(
            feature_channels,
            mv_feature_channels,
            matching_channels,
        )
        # Regularizer input: grouped matching, propagation evidence and support,
        # matching validity, and the normalized regular candidate coordinate.
        self.regularizer = _CostVolumeRegularizer3D(
            matching_groups + 4,
            regularizer_channels,
        )
        self.log_matching_logit_scale = nn.Parameter(torch.zeros(()))
        self.log_propagation_logit_scale = nn.Parameter(torch.zeros(()))

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        # Checkpoints produced before score calibration do not contain these
        # scalar parameters.  Supplying their neutral defaults preserves strict
        # loading while all existing refiner weights are restored unchanged.
        for name in (
            "log_matching_logit_scale",
            "log_propagation_logit_scale",
        ):
            key = prefix + name
            if key not in state_dict:
                state_dict[key] = getattr(self, name).detach().clone()
        regularizer_prefix = prefix + "regularizer."
        expected_regularizer = {
            regularizer_prefix + key: value
            for key, value in self.regularizer.state_dict().items()
        }
        # Older matching-only and spatial checkpoints have incompatible heads.
        # Keep reusable tensors but initialize the current regularizer.
        if any(key.startswith(regularizer_prefix) for key in state_dict) and not all(
            key in state_dict
            and state_dict[key].shape == value.shape
            for key, value in expected_regularizer.items()
        ):
            for key in list(state_dict):
                if key.startswith(regularizer_prefix):
                    del state_dict[key]
            state_dict.update(
                {key: value.detach().clone() for key, value in expected_regularizer.items()}
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @staticmethod
    def _neighbor(tensor: Tensor, dy: int, dx: int) -> Tensor:
        height, width = tensor.shape[-2:]
        padding = max(abs(dy), abs(dx))
        padded = F.pad(tensor, (padding, padding, padding, padding))
        return padded[
            ...,
            padding + dy : padding + dy + height,
            padding + dx : padding + dx + width,
        ]

    def _normal_path_weights(self, normals: Tensor) -> Tensor:
        """Cumulative adjacent-normal products along 8 paths up to radius 2."""
        finite = torch.isfinite(normals).all(dim=1)
        safe_normals = torch.where(finite[:, None], normals, torch.zeros_like(normals))
        normal_norm = safe_normals.norm(dim=1)
        valid = finite & (normal_norm > self.eps)
        safe_normals = F.normalize(safe_normals, dim=1, eps=self.eps)
        image_valid = torch.ones_like(valid, dtype=safe_normals.dtype)
        path_weights = []
        for dy, dx in self._DIRECTIONS:
            previous_normal = safe_normals
            previous_valid = valid
            cumulative = torch.ones_like(normal_norm)
            for radius in range(1, self._MAX_DILATION + 1):
                offset_y, offset_x = dy * radius, dx * radius
                current_normal = self._neighbor(safe_normals, offset_y, offset_x)
                current_valid = self._neighbor(valid, offset_y, offset_x)
                inside = self._neighbor(image_valid, offset_y, offset_x) > 0.5
                segment_similarity = (previous_normal * current_normal).sum(dim=1)
                segment_similarity = segment_similarity.clamp(0.0, 1.0)
                segment_valid = previous_valid & current_valid & inside
                cumulative = cumulative * segment_similarity * segment_valid.to(
                    cumulative.dtype
                )
                path_weights.append(cumulative)
                previous_normal = current_normal
                previous_valid = current_valid & inside
        return torch.stack(path_weights, dim=1).detach()

    @staticmethod
    def _source_indices(extrinsics: Tensor, num_sources: int) -> Tensor:
        batch, views = extrinsics.shape[:2]
        centers = extrinsics[..., :3, 3]
        distances = torch.cdist(centers, centers)
        identity = torch.eye(views, dtype=torch.bool, device=extrinsics.device)[None]
        return distances.masked_fill(identity, torch.inf).argsort(dim=-1)[
            ..., : min(num_sources, views - 1)
        ]

    @staticmethod
    def _camera_z_rays(
        intrinsics: Tensor,
        height: int,
        width: int,
        dtype: torch.dtype,
    ) -> Tensor:
        grid = normalized_image_grid(
            intrinsics.shape[0], height, width, intrinsics.device, dtype
        )
        homogeneous = torch.cat((grid, torch.ones_like(grid[..., :1])), dim=-1)
        rays = torch.einsum("nij,nhwj->nhwi", intrinsics.inverse(), homogeneous)
        return rays.permute(0, 3, 1, 2)

    def _pair_reprojection_weight(
        self,
        depth: Tensor,
        source_depth: Tensor,
        intrinsics: Tensor,
        source_intrinsics: Tensor,
        extrinsics: Tensor,
        source_extrinsics: Tensor,
    ) -> Tensor:
        """Compute one detached confidence from current-depth reprojection error."""
        num_maps, height, width = depth.shape
        grid = normalized_image_grid(
            num_maps, height, width, depth.device, depth.dtype
        )
        homogeneous = torch.cat((grid, torch.ones_like(grid[..., :1])), dim=-1)
        rays = torch.einsum("nij,nhwj->nhwi", intrinsics.inverse(), homogeneous)
        points = rays * depth[..., None]

        reference_to_source = source_extrinsics.inverse() @ extrinsics
        source_points = torch.einsum(
            "nij,nhwj->nhwi", reference_to_source[:, :3, :3], points
        ) + reference_to_source[:, None, None, :3, 3]
        projected = torch.einsum(
            "nij,nhwj->nhwi", source_intrinsics, source_points
        )
        projected_z = source_points[..., 2]
        projected_xy = projected[..., :2] / projected[..., 2:].clamp_min(self.eps)
        source_grid = projected_xy.mul(2).sub(1)
        sampled_source_depth = F.grid_sample(
            source_depth[:, None],
            source_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[:, 0]

        source_homogeneous = torch.cat(
            (projected_xy, torch.ones_like(projected_xy[..., :1])), dim=-1
        )
        source_rays = torch.einsum(
            "nij,nhwj->nhwi", source_intrinsics.inverse(), source_homogeneous
        )
        back_source_points = source_rays * sampled_source_depth[..., None]
        source_to_reference = extrinsics.inverse() @ source_extrinsics
        back_reference_points = torch.einsum(
            "nij,nhwj->nhwi",
            source_to_reference[:, :3, :3],
            back_source_points,
        ) + source_to_reference[:, None, None, :3, 3]
        back_projected = torch.einsum(
            "nij,nhwj->nhwi", intrinsics, back_reference_points
        )
        back_z = back_reference_points[..., 2]
        back_xy = back_projected[..., :2] / back_projected[..., 2:].clamp_min(
            self.eps
        )
        pixel_error = torch.sqrt(
            ((back_xy[..., 0] - grid[..., 0]) * width).square()
            + ((back_xy[..., 1] - grid[..., 1]) * height).square()
            + self.eps
        )
        inside = (
            torch.isfinite(projected_xy).all(dim=-1)
            & (projected_xy[..., 0] >= 0)
            & (projected_xy[..., 0] <= 1)
            & (projected_xy[..., 1] >= 0)
            & (projected_xy[..., 1] <= 1)
        )
        valid = (
            inside
            & torch.isfinite(pixel_error)
            & (projected_z > self.eps)
            & (back_z > self.eps)
            & (sampled_source_depth > self.eps)
        )
        return torch.where(
            valid & (pixel_error <= self.reprojection_max_error),
            torch.exp(-pixel_error / self.reprojection_tau),
            torch.zeros_like(pixel_error),
        ).detach()

    def _candidate_reprojection_weights(
        self,
        candidate_depths: Tensor,
        depth: Tensor,
        intrinsics: Tensor,
        extrinsics: Tensor,
        source_indices: Tensor,
    ) -> Tensor:
        """Evaluate each propagated candidate against the selected source depths."""
        batch, views, num_candidates, height, width = candidate_depths.shape
        num_maps = batch * views
        batch_indices = torch.arange(batch, device=depth.device)[:, None].expand(
            batch, views
        )
        candidate_flat = candidate_depths.reshape(
            num_maps * num_candidates, height, width
        )
        reference_intrinsics = (
            intrinsics.reshape(num_maps, 3, 3)[:, None]
            .expand(-1, num_candidates, -1, -1)
            .reshape(-1, 3, 3)
        )
        reference_extrinsics = (
            extrinsics.reshape(num_maps, 4, 4)[:, None]
            .expand(-1, num_candidates, -1, -1)
            .reshape(-1, 4, 4)
        )
        weights = []
        for source_rank in range(source_indices.shape[-1]):
            selected = source_indices[..., source_rank]
            source_depth = depth[batch_indices, selected].reshape(
                num_maps, height, width
            )
            source_depth = (
                source_depth[:, None]
                .expand(-1, num_candidates, -1, -1)
                .reshape(-1, height, width)
            )
            source_intrinsics = intrinsics[batch_indices, selected].reshape(
                num_maps, 3, 3
            )
            source_intrinsics = (
                source_intrinsics[:, None]
                .expand(-1, num_candidates, -1, -1)
                .reshape(-1, 3, 3)
            )
            source_extrinsics = extrinsics[batch_indices, selected].reshape(
                num_maps, 4, 4
            )
            source_extrinsics = (
                source_extrinsics[:, None]
                .expand(-1, num_candidates, -1, -1)
                .reshape(-1, 4, 4)
            )
            weights.append(
                self._pair_reprojection_weight(
                    candidate_flat,
                    source_depth,
                    reference_intrinsics,
                    source_intrinsics,
                    reference_extrinsics,
                    source_extrinsics,
                ).reshape(num_maps, num_candidates, height, width)
            )
        return torch.stack(weights, dim=1).amax(dim=1)

    def _propagated_inverse_depths(
        self,
        depth: Tensor,
        normals: Tensor,
        rays: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Propagate 16 tangent planes with chained depth-edge validity."""
        inverse_depth = depth.clamp_min(self.eps).reciprocal()
        center_valid = torch.isfinite(depth) & (depth > self.eps)
        image_valid = torch.ones_like(depth)
        propagated_depths = []
        propagated_validities = []
        normals = F.normalize(normals.detach(), dim=1, eps=self.eps)

        for direction_y, direction_x in self._DIRECTIONS:
            previous_depth = depth
            path_valid = center_valid
            for radius in range(1, self._MAX_DILATION + 1):
                dy, dx = direction_y * radius, direction_x * radius
                source_depth = self._neighbor(depth, dy, dx)
                source_inverse_depth = self._neighbor(inverse_depth, dy, dx)
                source_normal = self._neighbor(normals, dy, dx)
                source_ray = self._neighbor(rays, dy, dx)
                inside = self._neighbor(image_valid, dy, dx) > 0.5

                relative_depth_jump = (
                    (source_depth - previous_depth).abs()
                    / previous_depth.clamp_min(self.eps)
                )
                link_valid = (
                    path_valid
                    & inside
                    & torch.isfinite(source_depth)
                    & (source_depth > self.eps)
                    & torch.isfinite(relative_depth_jump)
                    & (
                        relative_depth_jump
                        < self.relative_depth_edge_threshold
                    )
                )

                source_dot = (source_normal * source_ray).sum(dim=1)
                target_dot = (source_normal * rays).sum(dim=1)
                safe_source_dot = torch.where(
                    source_dot.abs() >= self.eps,
                    source_dot,
                    torch.where(source_dot >= 0, self.eps, -self.eps),
                )
                propagated_inverse_depth = (
                    source_inverse_depth * target_dot / safe_source_dot
                )
                valid = (
                    link_valid
                    & torch.isfinite(propagated_inverse_depth)
                    & (propagated_inverse_depth > self.eps)
                    & (source_dot.abs() >= self.eps)
                )
                propagated_inverse_depth = torch.where(
                    valid, propagated_inverse_depth, inverse_depth
                )
                propagated_depths.append(propagated_inverse_depth)
                propagated_validities.append(valid)
                # A rejected near link blocks every farther proposal on this path.
                path_valid = link_valid
                previous_depth = source_depth

        return (
            torch.stack(propagated_depths, dim=1),
            torch.stack(propagated_validities, dim=1),
        )

    def _geometric_candidate_axis(
        self,
        propagated_inverse_depth: Tensor,
        propagation_valid: Tensor,
        inverse_depth: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Build a uniform axis from geometric residuals."""
        proposal_relative_residual = (
            propagated_inverse_depth.detach() - inverse_depth.detach()[:, None]
        ) / inverse_depth.detach()[:, None].clamp_min(self.eps)
        proposal_relative_residual = torch.where(
            propagation_valid,
            proposal_relative_residual,
            torch.zeros_like(proposal_relative_residual),
        )
        absolute_residual = proposal_relative_residual.abs().masked_fill(
            ~propagation_valid, 0.0
        )
        largest = absolute_residual.topk(k=2, dim=1).values
        valid_count = propagation_valid.sum(dim=1)
        robust_extent = torch.where(valid_count >= 2, largest[:, 1], largest[:, 0])
        residual_range = (robust_extent + self.range_margin).clamp(
            self.min_relative_inv_range,
            self.max_relative_inv_range,
        )
        axis = torch.linspace(
            -1.0,
            1.0,
            self.num_candidates,
            device=inverse_depth.device,
            dtype=inverse_depth.dtype,
        ).view(1, self.num_candidates, 1, 1)
        candidate_relative_residual = axis * residual_range.detach()[:, None]
        return candidate_relative_residual, proposal_relative_residual

    def _splat_propagation_votes(
        self,
        residuals: Tensor,
        weights: Tensor,
        residual_range: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Splat center and propagated-plane votes onto the regular axis."""
        position = ((residuals / residual_range[:, None]).clamp(-1, 1) + 1) * (
            0.5 * (self.num_candidates - 1)
        )
        lower = position.floor().long()
        upper = position.ceil().long()
        upper_weight = position - lower.to(position.dtype)
        lower_weight = 1.0 - upper_weight
        accumulated = residuals.new_zeros(
            residuals.shape[0],
            self.num_candidates,
            residuals.shape[2],
            residuals.shape[3],
        )
        for indices, interpolation_weight in (
            (lower, lower_weight),
            (upper, upper_weight),
        ):
            vote_weight = weights * interpolation_weight
            accumulated = accumulated.scatter_add(1, indices, vote_weight)
        total = accumulated.sum(dim=1, keepdim=True)
        prior = accumulated / total.clamp_min(self.eps)
        support = (accumulated / residuals.shape[1]).clamp(0.0, 1.0)
        return prior[:, None], support[:, None]

    def _feature_matching_volume(
        self,
        features: Tensor,
        candidate_depths: Tensor,
        intrinsics: Tensor,
        extrinsics: Tensor,
        source_indices: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch, views = source_indices.shape[:2]
        num_maps, channels, height, width = features.shape
        num_candidates = candidate_depths.shape[1]
        channels_per_group = channels // self.matching_groups
        reference_groups = F.normalize(
            features.reshape(
                num_maps, self.matching_groups, channels_per_group, height, width
            ),
            dim=2,
            eps=self.eps,
        )
        intrinsics_flat = intrinsics.reshape(-1, 3, 3)
        extrinsics_flat = extrinsics.reshape(-1, 4, 4)
        rays = self._camera_z_rays(
            intrinsics_flat, height, width, candidate_depths.dtype
        ).permute(0, 2, 3, 1)
        batch_indices = torch.arange(batch, device=features.device)[:, None].expand(
            batch, views
        )
        features_by_view = features.reshape(batch, views, channels, height, width)
        correlation_sum = features.new_zeros(
            num_maps, self.matching_groups, num_candidates, height, width
        )
        valid_count = features.new_zeros(num_maps, 1, num_candidates, height, width)

        for source_rank in range(source_indices.shape[-1]):
            selected = source_indices[..., source_rank]
            source_features = features_by_view[batch_indices, selected].reshape(
                num_maps, channels, height, width
            )
            source_intrinsics = intrinsics[batch_indices, selected].reshape(-1, 3, 3)
            source_extrinsics = extrinsics[batch_indices, selected].reshape(-1, 4, 4)
            reference_to_source = source_extrinsics.inverse() @ extrinsics_flat
            rotation = reference_to_source[:, :3, :3]
            translation = reference_to_source[:, :3, 3]
            candidate_correlations = []
            candidate_validities = []

            for candidate_index in range(num_candidates):
                points = rays * candidate_depths[:, candidate_index, :, :, None]
                source_points = torch.einsum(
                    "nij,nhwj->nhwi", rotation, points
                ) + translation[:, None, None]
                projected = torch.einsum(
                    "nij,nhwj->nhwi", source_intrinsics, source_points
                )
                projected_z = source_points[..., 2]
                projected_xy = projected[..., :2] / projected[..., 2:].clamp_min(
                    self.eps
                )
                valid = (
                    torch.isfinite(projected_xy).all(dim=-1)
                    & (projected_xy[..., 0] >= 0)
                    & (projected_xy[..., 0] <= 1)
                    & (projected_xy[..., 1] >= 0)
                    & (projected_xy[..., 1] <= 1)
                    & (projected_z > self.eps)
                )
                warped = F.grid_sample(
                    source_features,
                    projected_xy.to(source_features.dtype).mul(2).sub(1),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )
                warped_groups = F.normalize(
                    warped.reshape(
                        num_maps,
                        self.matching_groups,
                        channels_per_group,
                        height,
                        width,
                    ),
                    dim=2,
                    eps=self.eps,
                )
                # Each group is an independently normalized descriptor, so the
                # matching score is a cosine in [-1, 1].  Averaging globally
                # normalized channels here would shrink the score by roughly
                # matching_channels and make the cost numerically ineffective.
                correlation = (reference_groups * warped_groups).sum(dim=2)
                valid_weight = valid[:, None].to(correlation.dtype)
                candidate_correlations.append(correlation)
                candidate_validities.append(valid_weight)

            source_correlation = torch.stack(candidate_correlations, dim=2)
            source_validity = torch.stack(candidate_validities, dim=2)
            correlation_sum = correlation_sum + source_correlation * source_validity
            valid_count = valid_count + source_validity

        correlation = correlation_sum / valid_count.clamp_min(1.0)
        valid_fraction = valid_count / max(1, source_indices.shape[-1])
        return correlation, valid_fraction

    def forward(
        self,
        context_feature_pyramid: dict[str, Tensor],
        mv_features: Tensor,
        depth: Tensor,
        normals: Tensor,
        intrinsics: Tensor,
        extrinsics: Tensor,
    ) -> dict[str, Tensor]:
        if depth.ndim != 4:
            raise ValueError("depth must have shape [B,V,H,W]")
        batch, views, height, width = depth.shape
        if normals.shape != (batch, views, 3, height, width):
            raise ValueError("normals must have shape [B,V,3,H,W]")
        if views < 2:
            zero = torch.zeros_like(depth)
            return {
                "depth": depth,
                "log_residual": zero,
                "relative_inv_residual": zero,
                "valid_ratio": zero,
                "reprojection_weight": zero,
                "selected_proposal_confidence": zero,
                "valid_proposal_ratio": zero,
            }
        for level, feature in context_feature_pyramid.items():
            if feature.shape[0] != batch * views:
                raise ValueError(f"invalid {level} feature batch dimension")
        if mv_features.shape[0] != batch * views:
            raise ValueError("invalid MV feature batch dimension")
        if context_feature_pyramid["full"].shape[-2:] != (height, width):
            raise ValueError("full context feature must match the depth resolution")

        matching_features = self.matching_fpn(
            context_feature_pyramid,
            mv_features,
        )
        work_dtype = (
            torch.float32 if depth.dtype in (torch.float16, torch.bfloat16) else depth.dtype
        )
        depth_work = depth.to(work_dtype)
        intrinsics_work = intrinsics.to(work_dtype)
        extrinsics_work = extrinsics.to(work_dtype)
        source_indices = self._source_indices(extrinsics_work, self.num_source_views)
        rays = self._camera_z_rays(
            intrinsics_work.reshape(-1, 3, 3), height, width, work_dtype
        )
        inverse_depth = depth_work.reshape(-1, height, width).clamp_min(
            self.eps
        ).reciprocal()
        normal_work = normals.detach().reshape(-1, 3, height, width).to(work_dtype)
        path_weights = self._normal_path_weights(normal_work)
        propagated_inverse_depth, propagation_valid = self._propagated_inverse_depths(
            depth_work.reshape(-1, height, width),
            normal_work,
            rays,
        )
        propagated_depth = propagated_inverse_depth.clamp_min(self.eps).reciprocal()
        proposal_reprojection_weights = self._candidate_reprojection_weights(
            propagated_depth.reshape(
                batch, views, len(self._OFFSETS), height, width
            ).detach(),
            depth_work.detach(),
            intrinsics_work,
            extrinsics_work,
            source_indices,
        ).reshape(-1, len(self._OFFSETS), height, width)
        candidate_relative_residual, proposal_relative_residual = (
            self._geometric_candidate_axis(
                propagated_inverse_depth,
                propagation_valid,
                inverse_depth,
            )
        )
        # Confidence does not affect geometric validity or the candidate range;
        # it is applied only to propagation votes.
        proposal_weights = (
            path_weights.detach() * proposal_reprojection_weights.detach()
        ) * propagation_valid.to(path_weights.dtype)
        geometric_valid_count = propagation_valid.sum(dim=1)
        selected_proposal_confidence = proposal_weights.sum(dim=1) / (
            geometric_valid_count.clamp_min(1).to(proposal_weights.dtype)
        )
        valid_proposal_ratio = propagation_valid.to(path_weights.dtype).mean(dim=1)

        candidate_inverse_depth = inverse_depth[:, None] * (
            1.0 + candidate_relative_residual
        ).clamp_min(self.eps)
        candidate_depths = candidate_inverse_depth.reciprocal()
        matching_volume, matching_valid = self._feature_matching_volume(
            matching_features,
            candidate_depths,
            intrinsics_work,
            extrinsics_work,
            source_indices,
        )
        center_reprojection_weight = self._candidate_reprojection_weights(
            depth_work[:, :, None].detach(),
            depth_work.detach(),
            intrinsics_work,
            extrinsics_work,
            source_indices,
        ).reshape(-1, height, width)
        propagation_residuals = torch.cat(
            (
                torch.zeros_like(inverse_depth[:, None]),
                proposal_relative_residual,
            ),
            dim=1,
        )
        propagation_weights = torch.cat(
            (
                center_reprojection_weight[:, None],
                proposal_weights,
            ),
            dim=1,
        )
        residual_range = candidate_relative_residual[:, -1]
        propagation_prior, propagation_support = self._splat_propagation_votes(
            propagation_residuals,
            propagation_weights,
            residual_range,
        )

        coordinate_volume = (
            candidate_relative_residual / residual_range[:, None].clamp_min(self.eps)
        )[:, None]
        network_dtype = next(self.regularizer.parameters()).dtype
        propagation_probability = propagation_prior[:, 0]
        propagation_confidence = propagation_support[:, 0].sum(dim=1).clamp(
            0.0, 1.0
        )
        propagation_evidence = (
            propagation_probability - 1.0 / self.num_candidates
        ) * propagation_confidence[:, None]
        regularizer_input = torch.cat(
            (
                matching_volume.to(network_dtype),
                propagation_evidence[:, None].to(network_dtype),
                propagation_support.to(network_dtype),
                matching_valid.to(network_dtype),
                coordinate_volume.to(network_dtype),
            ),
            dim=1,
        )
        matching_scale = self.log_matching_logit_scale.clamp(-4.0, 4.0).exp()
        propagation_scale = self.log_propagation_logit_scale.clamp(-4.0, 4.0).exp()
        base_logits = (
            matching_scale.to(matching_volume.dtype) * matching_volume.mean(dim=1)
            + propagation_scale.to(matching_volume.dtype)
            * propagation_evidence.to(matching_volume.dtype)
        )
        logits = self.regularizer(
            regularizer_input,
            base_logits.to(network_dtype),
        ).to(work_dtype)
        probability = logits.softmax(dim=1)
        expected_relative_residual = (
            probability * candidate_relative_residual
        ).sum(dim=1)
        entropy = -(
            probability.clamp_min(self.eps)
            * probability.clamp_min(self.eps).log()
        ).sum(dim=1) / math.log(self.num_candidates)
        confidence = (1.0 - entropy).clamp(0.0, 1.0)
        relative_inv_residual = confidence * expected_relative_residual
        refined_inverse_depth = inverse_depth * (1.0 + relative_inv_residual).clamp_min(
            self.eps
        )
        refined_depth = refined_inverse_depth.reciprocal().reshape(
            batch, views, height, width
        )
        log_residual = (
            refined_depth.clamp_min(self.eps).log()
            - depth_work.clamp_min(self.eps).log()
        )
        return {
            "depth": refined_depth.to(depth.dtype),
            "log_residual": log_residual.to(depth.dtype),
            "relative_inv_residual": relative_inv_residual.reshape(
                batch, views, height, width
            ).to(depth.dtype),
            "valid_ratio": confidence.reshape(batch, views, height, width).detach(),
            "reprojection_weight": center_reprojection_weight.reshape(
                batch, views, height, width
            ).detach(),
            "selected_proposal_confidence": selected_proposal_confidence.reshape(
                batch, views, height, width
            ).detach(),
            "valid_proposal_ratio": valid_proposal_ratio.reshape(
                batch, views, height, width
            ).detach(),
        }
