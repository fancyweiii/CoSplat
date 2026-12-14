from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossNormalCfg:
    weight: float
    apply_after_step: int = 0
    structure_weight: float = 1.0
    detail_weight: float = 1.0
    detail_apply_after_step: int = 2500
    detail_ramp_steps: int = 5000
    detail_scale: float = 1.0
    detail_charbonnier_eps: float = 1e-3
    lowpass_dilations: list[int] = field(default_factory=lambda: [1, 2])
    lowpass_color_tau: float = 0.1
    depth_uncertainty_floor: float = 0.1
    depth_uncertainty_power: float = 2.0
    depth_gt_mask_erosion: int = 1


@dataclass
class LossNormalCfgWrapper:
    normal: LossNormalCfg


def oriented_normal_distance(prediction: Tensor, target: Tensor) -> Tensor:
    """Cosine distance for consistently camera-facing [B,V,3,H,W] normals."""
    return 1.0 - (prediction * target).sum(dim=2).clamp(-1.0, 1.0)


def weighted_mean(values: Tensor, weights: Tensor) -> Tensor:
    weights = weights.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def context_foreground_mask(batch: BatchedExample, prediction: Tensor) -> Tensor:
    """Return a [B,V,H,W] foreground mask without boundary processing."""
    mask = batch["context"].get("mask")
    if mask is None:
        return prediction.new_ones(prediction.shape[:2] + prediction.shape[-2:])
    if (
        mask.ndim != 5
        or mask.shape[2] != 1
        or mask.shape[:2] != prediction.shape[:2]
    ):
        raise ValueError(
            "Context foreground mask must have shape [B,V,1,H,W], got "
            f"{tuple(mask.shape)} for normals {tuple(prediction.shape)}."
        )
    mask = mask[:, :, 0].to(device=prediction.device, dtype=prediction.dtype)
    if mask.shape[-2:] != prediction.shape[-2:]:
        mask = rearrange(
            F.interpolate(
                rearrange(mask, "b v h w -> (b v) 1 h w"),
                size=prediction.shape[-2:],
                mode="nearest",
            ),
            "(b v) 1 h w -> b v h w",
            b=prediction.shape[0],
            v=prediction.shape[1],
        )
    return (mask > 0.5).to(prediction.dtype)


def erode_valid_mask(mask: Tensor, radius: int) -> Tensor:
    """Require an all-valid neighborhood around each retained GT depth pixel."""
    if radius < 0:
        raise ValueError("mask erosion radius must be nonnegative")
    if radius == 0:
        return mask
    batch, views, height, width = mask.shape
    invalid = (~mask).reshape(batch * views, 1, height, width).float()
    invalid = F.pad(invalid, (radius, radius, radius, radius), value=1.0)
    invalid = F.max_pool2d(invalid, 2 * radius + 1, stride=1)
    return ~(invalid.reshape(batch, views, height, width) > 0.5)


def _shift_replicate(tensor: Tensor, dy: int, dx: int, dilation: int) -> Tensor:
    """Shift an NCHW tensor while keeping its spatial resolution unchanged."""
    height, width = tensor.shape[-2:]
    padding = dilation
    padded = F.pad(tensor, (padding, padding, padding, padding), mode="replicate")
    top = padding + dy * dilation
    left = padding + dx * dilation
    return padded[..., top : top + height, left : left + width]


def edge_aware_normal_lowpass(
    normal: Tensor,
    images: Tensor,
    reliability: Tensor,
    dilations: tuple[int, ...],
    color_tau: float,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Full-resolution RGB-guided a-trous low-pass for camera-space normals.

    Unlike the previous decimated Haar pyramid, every pass preserves H x W.
    The returned support is a soft local average of the input reliability.
    """
    if normal.ndim != 5 or normal.shape[2] != 3:
        raise ValueError("normal must have shape [B,V,3,H,W]")
    if images.shape[:2] != normal.shape[:2] or images.shape[2] != 3:
        raise ValueError("images must have shape [B,V,3,H,W]")
    if images.shape[-2:] != normal.shape[-2:]:
        raise ValueError("normal and images must share their spatial shape")
    if reliability.shape != normal.shape[:2] + normal.shape[-2:]:
        raise ValueError("reliability must have shape [B,V,H,W]")
    if not dilations or any(dilation <= 0 for dilation in dilations):
        raise ValueError("low-pass dilations must be positive")
    if color_tau <= 0.0:
        raise ValueError("low-pass color tau must be positive")

    batch, views, _, height, width = normal.shape
    normal_low = rearrange(normal, "b v c h w -> (b v) c h w")
    guidance = rearrange(images.detach(), "b v c h w -> (b v) c h w")
    support = rearrange(reliability, "b v h w -> (b v) () h w")
    spatial = normal.new_tensor(
        ((1.0, 2.0, 1.0), (2.0, 4.0, 2.0), (1.0, 2.0, 1.0))
    )

    for dilation in dilations:
        normal_sum = torch.zeros_like(normal_low)
        weighted_support_sum = torch.zeros_like(support)
        guidance_weight_sum = torch.zeros_like(support)
        for row, dy in enumerate((-1, 0, 1)):
            for column, dx in enumerate((-1, 0, 1)):
                neighbor_normal = _shift_replicate(normal_low, dy, dx, dilation)
                neighbor_guidance = _shift_replicate(guidance, dy, dx, dilation)
                neighbor_support = _shift_replicate(support, dy, dx, dilation)
                color_distance = (neighbor_guidance - guidance).abs().mean(
                    dim=1, keepdim=True
                )
                guidance_weight = spatial[row, column] * torch.exp(
                    -color_distance / color_tau
                )
                weighted_support = guidance_weight * neighbor_support
                normal_sum = normal_sum + weighted_support * neighbor_normal
                weighted_support_sum = weighted_support_sum + weighted_support
                guidance_weight_sum = guidance_weight_sum + guidance_weight

        normal_low = F.normalize(
            normal_sum / weighted_support_sum.clamp_min(eps), dim=1, eps=eps
        )
        support = (
            weighted_support_sum / guidance_weight_sum.clamp_min(eps)
        ).clamp(0.0, 1.0)

    return (
        rearrange(
            normal_low,
            "(b v) c h w -> b v c h w",
            b=batch,
            v=views,
            h=height,
            w=width,
        ),
        rearrange(support, "(b v) () h w -> b v h w", b=batch, v=views),
    )


def rotate_between_normals(source: Tensor, target: Tensor, vector: Tensor) -> Tensor:
    """Apply the per-pixel minimal rotation source -> target to vector."""
    source = F.normalize(source, dim=2, eps=1e-6)
    target = F.normalize(target, dim=2, eps=1e-6)
    cross = torch.cross(source, target, dim=2)
    cosine = (source * target).sum(dim=2, keepdim=True).clamp(-1.0, 1.0)
    sine_squared = cross.square().sum(dim=2, keepdim=True)
    first_cross = torch.cross(cross, vector, dim=2)
    second_cross = torch.cross(cross, first_cross, dim=2)
    rotated = vector + first_cross + second_cross * (
        (1.0 - cosine) / sine_squared.clamp_min(1e-6)
    )

    # Camera-facing normals should not be opposite, but keep the operation
    # defined for corrupted targets by rotating 180 degrees around a stable
    # axis perpendicular to the source normal.
    opposite = cosine < -1.0 + 1e-4
    basis_index = source.detach().abs().argmin(dim=2, keepdim=True)
    basis = torch.zeros_like(source).scatter_(2, basis_index, 1.0)
    fallback_axis = F.normalize(
        torch.cross(source, basis, dim=2), dim=2, eps=1e-6
    )
    fallback = 2.0 * fallback_axis * (fallback_axis * vector).sum(
        dim=2, keepdim=True
    ) - vector
    return torch.where(opposite, fallback, rotated)


def spherical_detail_target(
    base_normal: Tensor,
    aligned_teacher: Tensor,
    detail_scale: float,
) -> Tensor:
    """Transfer an aligned teacher's local tilt onto the depth-normal base."""
    base_normal = F.normalize(base_normal, dim=2, eps=1e-6)
    aligned_teacher = F.normalize(aligned_teacher, dim=2, eps=1e-6)
    cosine = (base_normal * aligned_teacher).sum(dim=2, keepdim=True).clamp(-1, 1)
    tangent = aligned_teacher - cosine * base_normal
    sine = tangent.norm(dim=2, keepdim=True)
    tangent_direction = tangent / sine.clamp_min(1e-6)
    angle = torch.atan2(sine, cosine) * detail_scale
    target = angle.cos() * base_normal + angle.sin() * tangent_direction
    target = torch.where(sine > 1e-6, target, base_normal)
    return F.normalize(target, dim=2, eps=1e-6)


def detail_ramp_weight(global_step: int, start_step: int, ramp_steps: int) -> float:
    if global_step < start_step:
        return 0.0
    if ramp_steps <= 0:
        return 1.0
    return min(1.0, (global_step - start_step) / ramp_steps)


def prepare_teacher_normals(
    normal_teacher: Tensor, prediction: Tensor
) -> tuple[Tensor, Tensor]:
    """Resize teacher normals and return normalized values with a validity mask."""
    if normal_teacher.ndim != 5 or normal_teacher.shape[2] != 3:
        raise ValueError(
            "Teacher normals must have shape [B,V,3,H,W], got "
            f"{tuple(normal_teacher.shape)}."
        )
    if normal_teacher.shape[:2] != prediction.shape[:2]:
        raise ValueError(
            "Predicted and teacher normals must have matching batch/view "
            f"dimensions, got {tuple(prediction.shape)} and "
            f"{tuple(normal_teacher.shape)}."
        )

    target = normal_teacher.to(device=prediction.device, dtype=prediction.dtype)
    if target.shape[-2:] != prediction.shape[-2:]:
        batch, views = target.shape[:2]
        target = F.interpolate(
            rearrange(target, "b v c h w -> (b v) c h w"),
            size=prediction.shape[-2:],
            mode="nearest",
        )
        target = rearrange(target, "(b v) c h w -> b v c h w", b=batch, v=views)

    finite = target.isfinite().all(dim=2)
    target = torch.nan_to_num(target)
    norm = target.norm(dim=2)
    valid = finite & (norm > 1e-6)
    target = target / norm.clamp_min(1e-6).unsqueeze(2)
    return target, valid


class LossNormal(Loss[LossNormalCfg, LossNormalCfgWrapper]):
    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None = None,
        normal_outputs: dict[str, Tensor] | None = None,
    ) -> Float[Tensor, ""]:
        del prediction, valid_depth_mask

        if global_step < self.cfg.apply_after_step:
            return gaussians.means.new_zeros(())
        if normal_outputs is None:
            raise ValueError(
                "The normal loss requires encoder normal_outputs. "
                "Set model.encoder.enable_normal_branch=true."
            )

        student = normal_outputs["student"]
        foreground = context_foreground_mask(batch, student)
        depth_normal = normal_outputs["depth"]
        depth_valid = normal_outputs["depth_valid"].to(student.dtype)
        depth_uncertainty = normal_outputs["depth_uncertainty"].to(student.dtype)
        if self.cfg.detail_charbonnier_eps <= 0.0:
            raise ValueError("detail_charbonnier_eps must be positive")
        if self.cfg.detail_apply_after_step < 0 or self.cfg.detail_ramp_steps < 0:
            raise ValueError("detail scheduling steps must be nonnegative")
        if self.cfg.detail_scale < 0.0:
            raise ValueError("detail_scale must be nonnegative")
        if not self.cfg.lowpass_dilations or any(
            dilation <= 0 for dilation in self.cfg.lowpass_dilations
        ):
            raise ValueError("lowpass_dilations must contain positive values")
        if self.cfg.lowpass_color_tau <= 0.0:
            raise ValueError("lowpass_color_tau must be positive")
        if not 0.0 <= self.cfg.depth_uncertainty_floor <= 1.0:
            raise ValueError("depth_uncertainty_floor must be in [0, 1]")
        if self.cfg.depth_uncertainty_power <= 0.0:
            raise ValueError("depth_uncertainty_power must be positive")
        if self.cfg.depth_gt_mask_erosion < 0:
            raise ValueError("depth_gt_mask_erosion must be nonnegative")

        gt_depth_coverage = student.new_ones(())
        context_depth_gt = batch["context"].get("depth_gt")
        if context_depth_gt is not None:
            gt_valid = torch.isfinite(context_depth_gt) & (context_depth_gt > 0.0)
            if gt_valid.shape[-2:] != student.shape[-2:]:
                gt_valid = rearrange(
                    F.interpolate(
                        rearrange(gt_valid.float(), "b v h w -> (b v) 1 h w"),
                        size=student.shape[-2:],
                        mode="nearest",
                    ),
                    "(b v) 1 h w -> b v h w",
                    b=student.shape[0],
                    v=student.shape[1],
                ) > 0.5
            gt_valid = erode_valid_mask(
                gt_valid,
                self.cfg.depth_gt_mask_erosion,
            )
            gt_valid &= foreground > 0.5
            depth_valid = depth_valid * gt_valid.to(depth_valid.dtype)
            gt_depth_coverage = gt_valid.float().mean()
        depth_reliability = self.cfg.depth_uncertainty_floor + (
            1.0 - self.cfg.depth_uncertainty_floor
        ) * (1.0 - depth_uncertainty.detach().clamp(0, 1)).pow(
            self.cfg.depth_uncertainty_power
        )
        # One hard geometric validity mask and one soft uncertainty weight. The
        # positive floor prevents uncertain regions from silently losing all
        # local depth-normal supervision.
        depth_weights = (depth_valid * depth_reliability * foreground).detach()
        images = batch["context"]["image"].to(student.dtype)
        student_low, _ = edge_aware_normal_lowpass(
            student,
            images,
            depth_weights,
            tuple(self.cfg.lowpass_dilations),
            self.cfg.lowpass_color_tau,
        )
        depth_low, depth_low_weights = edge_aware_normal_lowpass(
            depth_normal.detach(),
            images,
            depth_weights,
            tuple(self.cfg.lowpass_dilations),
            self.cfg.lowpass_color_tau,
        )
        depth_low_weights = depth_low_weights * foreground
        structure_loss = weighted_mean(
            oriented_normal_distance(student_low, depth_low), depth_low_weights.detach()
        )

        detail_loss = student.new_zeros(())
        teacher_coverage = student.new_zeros(())
        detail_coverage = student.new_zeros(())
        detail_ramp = detail_ramp_weight(
            global_step,
            self.cfg.detail_apply_after_step,
            self.cfg.detail_ramp_steps,
        )
        if "teacher" in normal_outputs:
            teacher_normal, teacher_valid = prepare_teacher_normals(
                normal_outputs["teacher"], student
            )
            teacher_valid &= foreground > 0.5
            teacher_low, teacher_low_weights = edge_aware_normal_lowpass(
                teacher_normal.detach(),
                images,
                teacher_valid.detach().to(student.dtype),
                tuple(self.cfg.lowpass_dilations),
                self.cfg.lowpass_color_tau,
            )
            # Remove the monocular model's low-frequency orientation by rotating
            # its local frame onto the depth-normal structure. Applying the same
            # rotation to the full teacher preserves only its relative local tilt.
            aligned_teacher = rotate_between_normals(
                teacher_low,
                depth_low.detach(),
                teacher_normal.detach(),
            )
            hybrid_target = spherical_detail_target(
                depth_low.detach(),
                aligned_teacher,
                self.cfg.detail_scale,
            )
            detail_weights = torch.minimum(
                depth_low_weights.detach(), teacher_low_weights.detach()
            ) * foreground
            detail_distance = oriented_normal_distance(student, hybrid_target.detach())
            robust_detail = (
                detail_distance.square() + self.cfg.detail_charbonnier_eps**2
            ).sqrt() - self.cfg.detail_charbonnier_eps
            detail_loss = weighted_mean(robust_detail, detail_weights)
            teacher_coverage = teacher_valid.float().mean()
            detail_coverage = (detail_weights > 0).float().mean()
        elif self.training and self.cfg.detail_weight > 0.0 and detail_ramp > 0.0:
            raise KeyError(
                "Normal student supervision requires DSINE teacher normals, but "
                "normal_outputs does not contain 'teacher'."
            )

        total = (
            self.cfg.structure_weight * structure_loss
            + self.cfg.detail_weight * detail_ramp * detail_loss
        )
        self.last_metrics = {
            "structure": structure_loss.detach(),
            "detail": detail_loss.detach(),
            "detail_ramp": student.new_tensor(detail_ramp).detach(),
            "detail_coverage": detail_coverage.detach(),
            "teacher_coverage": teacher_coverage.detach(),
            "depth_refinement_active": normal_outputs[
                "depth_refinement_active"
            ].detach(),
            "depth_refinement_valid_ratio": normal_outputs[
                "depth_refinement_valid_ratio"
            ]
            .mean()
            .detach(),
            "depth_refinement_reprojection_weight": normal_outputs[
                "depth_refinement_reprojection_weight"
            ]
            .mean()
            .detach(),
            "depth_refinement_selected_proposal_confidence": normal_outputs[
                "depth_refinement_selected_proposal_confidence"
            ]
            .mean()
            .detach(),
            "depth_refinement_valid_proposal_ratio": normal_outputs[
                "depth_refinement_valid_proposal_ratio"
            ]
            .mean()
            .detach(),
            "depth_coverage": (depth_weights > 0).float().mean().detach(),
            "gt_depth_coverage": gt_depth_coverage.detach(),
            "structure_coverage": (depth_low_weights > 0).float().mean().detach(),
            "depth_reliability": depth_reliability.mean().detach(),
        }
        return self.cfg.weight * total
