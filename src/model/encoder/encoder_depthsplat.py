from dataclasses import dataclass, field
from typing import Literal, Optional, List

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn

from ...dataset.shims.patch_shim import apply_patch_shim
from ...dataset.types import BatchedExample, DataShim
from ...geometry.projection import sample_image_grid
from ..types import Gaussians
from .common.gaussian_adapter import GaussianAdapter, GaussianAdapterCfg
from .common.dsine_teacher import (
    LazyDSINENormalTeacher,
    resize_and_center_crop_normals,
)
from .common.normal_predictor import NormalPredictor
from .common.normal_depth_refiner import NormalGuidedCostVolumeRefiner
from .common.surface_geometry import camera_normals_to_rotation, depth_to_camera_surface
from .encoder import Encoder

from .unimatch.mv_unimatch import MultiViewUniMatch
from .unimatch.dpt_head import DPTHead


@dataclass
class EncoderDepthSplatCfg:
    name: Literal["depthsplat"] = "depthsplat"
    unimatch_weights_path: str | None = None
    normal_teacher_root: str | None = None

    d_feature: int = 128
    num_depth_candidates: int = 128
    num_surfaces: int = 1
    gaussian_adapter: GaussianAdapterCfg = field(
        default_factory=lambda: GaussianAdapterCfg(
            gaussian_scale_min=1e-10, gaussian_scale_max=3.0, sh_degree=2
        )
    )
    gaussians_per_pixel: int = 1
    downscale_factor: int = 4
    shim_patch_size: int = 4
    multiview_trans_attn_split: int = 2
    costvolume_unet_feat_dim: int = 128
    costvolume_unet_channel_mult: List[int] = field(default_factory=lambda: [1, 1, 1])
    costvolume_unet_attn_res: List[int] = field(default_factory=list)
    depth_unet_feat_dim: int = 64
    depth_unet_attn_res: List[int] = field(default_factory=list)
    depth_unet_channel_mult: List[int] = field(default_factory=lambda: [1, 1, 1])

    # Multi-view depth estimation
    num_scales: int = 1
    upsample_factor: int = 4
    lowest_feature_resolution: int = 4
    depth_unet_channels: int = 128
    grid_sample_disable_cudnn: bool = False
    monodepth_vit_type: str = "vits"
    local_mv_match: int = 2
    supervise_intermediate_depth: bool = True
    return_depth: bool = True
    train_depth_only: bool = False

    # DepthSplat color branch
    large_gaussian_head: bool = False
    color_large_unet: bool = False
    init_sh_input_img: bool = True
    feature_upsampler_channels: int = 64
    gaussian_regressor_channels: int = 64

    # Normal supervision and refinement
    enable_normal_branch: bool = True
    normal_depth_jump_threshold: float = 0.05
    normal_teacher_mode: Literal["external", "dsine"] = "dsine"
    normal_teacher_inference: bool = True
    depth_refinement_apply_after_step: int = 0


class EncoderDepthSplat(Encoder[EncoderDepthSplatCfg]):
    def __init__(self, cfg: EncoderDepthSplatCfg) -> None:
        super().__init__(cfg)

        self.depth_predictor = MultiViewUniMatch(
            num_scales=cfg.num_scales,
            upsample_factor=cfg.upsample_factor,
            lowest_feature_resolution=cfg.lowest_feature_resolution,
            vit_type=cfg.monodepth_vit_type,
            unet_channels=cfg.depth_unet_channels,
            grid_sample_disable_cudnn=cfg.grid_sample_disable_cudnn,
        )

        if self.cfg.train_depth_only:
            return

        # upsample features to the original resolution
        model_configs = {
            'vits': {'in_channels': 384, 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'in_channels': 768, 'features': 96, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'in_channels': 1024, 'features': 128, 'out_channels': [128, 256, 512, 1024]},
        }

        self.feature_upsampler = DPTHead(**model_configs[cfg.monodepth_vit_type],
                                        downsample_factor=cfg.upsample_factor,
                                        return_feature=True,
                                        return_feature_pyramid=True,
                                        num_scales=cfg.num_scales,
                                        )
        feature_upsampler_channels = model_configs[cfg.monodepth_vit_type]["features"]

        if self.cfg.enable_normal_branch:
            self.normal_predictor = NormalPredictor(feature_channels=feature_upsampler_channels)
            self.dsine_teacher = None
            if cfg.normal_teacher_mode == "dsine":
                if not cfg.normal_teacher_root:
                    raise ValueError("DSINE requires model.encoder.normal_teacher_root.")
                self.dsine_teacher = LazyDSINENormalTeacher(cfg.normal_teacher_root)
            self.depth_refiner = NormalGuidedCostVolumeRefiner(
                feature_channels=feature_upsampler_channels,
                relative_depth_edge_threshold=cfg.normal_depth_jump_threshold,
            )

        # gaussians adapter
        self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)

        # concat(img, depth, match_prob, features)
        in_channels = 3 + 1 + 1 + feature_upsampler_channels
        channels = self.cfg.gaussian_regressor_channels

        # conv regressor
        modules = [
                    nn.Conv2d(in_channels, channels, 3, 1, 1),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, 3, 1, 1),
                ]

        self.gaussian_regressor = nn.Sequential(*modules)

        # Predict scale, SH, offset and opacity. Rotation comes from the student normal.
        num_gaussian_parameters = self.gaussian_adapter.d_in + 2 + 1

        # concat(img, features, regressor_out, match_prob)
        in_channels = 3 + feature_upsampler_channels + channels + 1
        self.gaussian_head = nn.Sequential(
                nn.Conv2d(in_channels, num_gaussian_parameters,
                          3, 1, 1, padding_mode='replicate'),
                nn.GELU(),
                nn.Conv2d(num_gaussian_parameters,
                          num_gaussian_parameters, 3, 1, 1, padding_mode='replicate')
            )

        if self.cfg.init_sh_input_img:
            nn.init.zeros_(self.gaussian_head[-1].weight[5:])
            nn.init.zeros_(self.gaussian_head[-1].bias[5:])

        # init scale
        # first 3: opacity, offset_xy
        nn.init.zeros_(self.gaussian_head[-1].weight[3:5])
        nn.init.zeros_(self.gaussian_head[-1].bias[3:5])

    def forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None,
        geometry_only: bool = False,
    ):
        device = context["image"].device
        b, v, _, h, w = context["image"].shape

        if v > 3:
            with torch.no_grad():
                xyzs = context["extrinsics"][:, :, :3, -1].detach()
                cameras_dist_matrix = torch.cdist(xyzs, xyzs, p=2)
                cameras_dist_index = torch.argsort(cameras_dist_matrix)

                cameras_dist_index = cameras_dist_index[:, :, :(self.cfg.local_mv_match + 1)]
        else:
            cameras_dist_index = None

        # depth prediction
        results_dict = self.depth_predictor(
            context["image"],
            attn_splits_list=[2],
            min_depth=1. / context["far"],
            max_depth=1. / context["near"],
            intrinsics=context["intrinsics"],
            extrinsics=context["extrinsics"],
            nn_matrix=cameras_dist_index,
            return_depth_stages=visualization_dump is not None,
        )

        # list of [B, V, H, W], with all the intermediate depths
        depth_preds = results_dict['depth_preds']

        # [B, V, H, W]
        depth = depth_preds[-1]
        if geometry_only and (self.cfg.train_depth_only or not self.cfg.enable_normal_branch):
            return {"depths": depth, "normals": None}
        normalized_inv_depth = results_dict["normalized_inv_depth_preds"][-1]

        if self.cfg.train_depth_only:
            # convert format
            # [B, V, H*W, 1, 1]
            depths = rearrange(depth, "b v h w -> b v (h w) () ()")

            if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
                # supervise all the intermediate depth predictions
                num_depths = len(depth_preds)

                # [B, V, H*W, 1, 1]
                intermediate_depths = torch.cat(
                    depth_preds[:(num_depths - 1)], dim=0)
                intermediate_depths = rearrange(
                    intermediate_depths, "b v h w -> b v (h w) () ()")

                # concat in the batch dim
                depths = torch.cat((intermediate_depths, depths), dim=0)

                b *= num_depths

            # return depth prediction for supervision
            depths = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            ).squeeze(-1).squeeze(-1)
            # print(depths.shape)  # [B, V, H, W]

            return {
                "gaussians": None,
                "depths": depths
            }

        # features [BV, C, H, W]
        context_feature_pyramid = self.feature_upsampler(
            results_dict["features_mono_intermediate"],
            cnn_features=results_dict["features_cnn_all_scales"][::-1],
            mv_features=(
                results_dict["features_mv"][0]
                if self.cfg.num_scales == 1
                else results_dict["features_mv"][::-1]
            ),
        )
        features = context_feature_pyramid["full"]
        refinement_mv_features = results_dict["features_mv"][-1]

        # Match probability and low-resolution depth uncertainty from softmax.
        # [BV, D, H, W] in feature resolution
        match_distribution = results_dict['match_probs'][-1]
        depth_uncertainty = -(
            match_distribution.clamp_min(1e-8)
            * match_distribution.clamp_min(1e-8).log()
        ).sum(dim=1, keepdim=True)
        depth_uncertainty = depth_uncertainty / torch.log(
            depth_uncertainty.new_tensor(float(match_distribution.shape[1]))
        )
        depth_uncertainty = F.interpolate(
            depth_uncertainty,
            size=depth.shape[-2:],
            mode='bilinear',
            align_corners=False,
        )
        depth_uncertainty = rearrange(
            depth_uncertainty,
            "(b v) () h w -> b v h w",
            b=b,
            v=v,
        )

        normal_outputs = None
        gaussian_depth = depth
        if self.cfg.enable_normal_branch:
            feature_maps = rearrange(
                features,
                "(b v) c h w -> b v c h w",
                b=b,
                v=v,
            )
            depth_normals, _, depth_normal_valid, source_rays = depth_to_camera_surface(
                depth,
                context["intrinsics"],
                relative_depth_threshold=self.cfg.normal_depth_jump_threshold,
            )
            # The intra-view term trains only the normal predictor. Neither the
            # depth target nor the feature extractor receives its gradient.
            student_normals = self.normal_predictor(
                rearrange(feature_maps, "b v c h w -> (b v) c h w"),
                rearrange(source_rays, "b v c h w -> (b v) c h w").to(features.dtype),
            )
            student_normals = rearrange(
                student_normals,
                "(b v) c h w -> b v c h w",
                b=b,
                v=v,
            )
            teacher_normals = context.get("normal_teacher")
            if (
                self.cfg.normal_teacher_mode == "dsine"
                and not geometry_only
                and (self.training or self.cfg.normal_teacher_inference)
            ):
                if self.dsine_teacher is None:
                    raise RuntimeError("The configured DSINE teacher was not initialized.")
                teacher_normals = self.dsine_teacher(
                    context.get("dsine_image", context["image"]),
                    context.get("dsine_intrinsics", context["intrinsics"]),
                )
                teacher_normals = resize_and_center_crop_normals(
                    teacher_normals, tuple(context["image"].shape[-2:])
                )
            elif (
                self.training
                and self.cfg.normal_teacher_mode == "external"
                and teacher_normals is None
            ):
                raise KeyError(
                    "normal_teacher_mode=external requires context.normal_teacher. "
                    "Set dataset.load_normal_teacher=true and normal_teacher_root."
                )
            # The step threshold is a training warm-up only. Standalone validation
            # and test runs commonly load weights into a fresh Lightning module,
            # whose global_step is zero; gating evaluation on that value would
            # silently disable the trained refiner.
            refinement_active = (
                not self.training
                or global_step >= self.cfg.depth_refinement_apply_after_step
            )
            if refinement_active:
                refinement_outputs = self.depth_refiner(
                    context_feature_pyramid,
                    refinement_mv_features,
                    depth,
                    student_normals,
                    context["intrinsics"],
                    context["extrinsics"],
                )
                gaussian_depth = refinement_outputs["depth"]
                depth_refinement_delta = refinement_outputs["log_residual"]
                depth_refinement_valid_ratio = refinement_outputs["valid_ratio"]
                depth_refinement_reprojection_weight = refinement_outputs[
                    "reprojection_weight"
                ]
                depth_refinement_selected_proposal_confidence = refinement_outputs[
                    "selected_proposal_confidence"
                ]
                depth_refinement_valid_proposal_ratio = refinement_outputs[
                    "valid_proposal_ratio"
                ]
            else:
                depth_refinement_delta = torch.zeros_like(depth)
                depth_refinement_valid_ratio = torch.zeros_like(depth)
                depth_refinement_reprojection_weight = torch.zeros_like(depth)
                depth_refinement_selected_proposal_confidence = torch.zeros_like(depth)
                depth_refinement_valid_proposal_ratio = torch.zeros_like(depth)

            if geometry_only:
                return {"depths": gaussian_depth, "normals": student_normals}

            normal_outputs = {
                "student": student_normals,
                "depth": depth_normals,
                "raw_metric_depth": depth,
                "metric_depth": gaussian_depth,
                "depth_valid": depth_normal_valid.detach(),
                "depth_uncertainty": depth_uncertainty.detach(),
                "depth_refinement_delta": depth_refinement_delta,
                "depth_refinement_valid_ratio": depth_refinement_valid_ratio,
                "depth_refinement_reprojection_weight": (
                    depth_refinement_reprojection_weight
                ),
                "depth_refinement_selected_proposal_confidence": (
                    depth_refinement_selected_proposal_confidence
                ),
                "depth_refinement_valid_proposal_ratio": (
                    depth_refinement_valid_proposal_ratio
                ),
                "depth_refinement_active": depth.new_tensor(float(refinement_active)),
            }
            if teacher_normals is not None:
                normal_outputs["teacher"] = teacher_normals.detach()

        match_prob = match_distribution.max(dim=1, keepdim=True).values
        match_prob = F.interpolate(match_prob, size=depth.shape[-2:], mode="nearest")
        concat = torch.cat((
            rearrange(context["image"], "b v c h w -> (b v) c h w"),
            rearrange(normalized_inv_depth, "b v h w -> (b v) () h w"),
            match_prob,
            features,
        ), dim=1)
        out = self.gaussian_regressor(concat)

        concat = [out,
                    rearrange(context["image"],
                            "b v c h w -> (b v) c h w"),
                    features,
                    match_prob]

        out = torch.cat(concat, dim=1)

        gaussians = self.gaussian_head(out)  # [BV, C, H, W]

        gaussians = rearrange(gaussians, "(b v) c h w -> b v c h w", b=b, v=v)

        depths = rearrange(gaussian_depth, "b v h w -> b v (h w) () ()")

        # [B, V, H*W, 1, 1]
        densities = rearrange(
            match_prob, "(b v) c h w -> b v (c h w) () ()", b=b, v=v)
        # [B, V, H*W, 84]
        raw_gaussians = rearrange(
            gaussians, "b v c h w -> b v (h w) c")

        if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:

            # supervise all the intermediate depth predictions
            num_depths = len(depth_preds)

            # [B, V, H*W, 1, 1]
            intermediate_depths = torch.cat(
                depth_preds[:(num_depths - 1)], dim=0)

            intermediate_depths = rearrange(
                intermediate_depths, "b v h w -> b v (h w) () ()")

            # concat in the batch dim
            depths = torch.cat((intermediate_depths, depths), dim=0)

            # shared color head
            densities = torch.cat([densities] * num_depths, dim=0)
            raw_gaussians = torch.cat(
                [raw_gaussians] * num_depths, dim=0)

            b *= num_depths

        # [B, V, H*W, 1, 1]
        opacities = raw_gaussians[..., :1].sigmoid().unsqueeze(-1)
        raw_gaussians = raw_gaussians[..., 1:]

        # Convert the features and depths into Gaussians.
        xy_ray, _ = sample_image_grid((h, w), device)
        xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy")
        gaussians = rearrange(
            raw_gaussians,
            "... (srf c) -> ... srf c",
            srf=self.cfg.num_surfaces,
        )
        offset_xy = gaussians[..., :2].sigmoid()
        pixel_size = 1 / \
            torch.tensor((w, h), dtype=torch.float32, device=device)
        xy_ray = xy_ray + (offset_xy - 0.5) * pixel_size

        if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
            gaussian_extrinsics = torch.cat(
                [context["extrinsics"]] * len(depth_preds), dim=0)
            gaussian_intrinsics = torch.cat(
                [context["intrinsics"]] * len(depth_preds), dim=0)
            sh_input_images = context["image"].repeat(
                len(depth_preds), 1, 1, 1, 1
            )
        else:
            gaussian_extrinsics = context["extrinsics"]
            gaussian_intrinsics = context["intrinsics"]
            sh_input_images = context["image"]

        if normal_outputs is None:
            raise RuntimeError(
                "Gaussian rotation requires the student normal branch. "
                "Set model.encoder.enable_normal_branch=true."
            )
        gaussian_normals = normal_outputs["student"]
        if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
            gaussian_normals = gaussian_normals.repeat(len(depth_preds), 1, 1, 1, 1)
        camera_rotation_matrices = camera_normals_to_rotation(gaussian_normals)
        camera_rotation_matrices = rearrange(
            camera_rotation_matrices,
            "b v h w i j -> b v (h w) () () i j",
        )

        gaussians = self.gaussian_adapter.forward(
            rearrange(gaussian_extrinsics, "b v i j -> b v () () () i j"),
            rearrange(gaussian_intrinsics, "b v i j -> b v () () () i j"),
            rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
            depths,
            opacities,
            rearrange(
                gaussians[..., 2:],
                "b v r srf c -> b v r srf () c",
            ),
            camera_rotation_matrices,
            (h, w),
            input_images=sh_input_images if self.cfg.init_sh_input_img else None,
        )

        # Dump visualizations if needed.
        if visualization_dump is not None:
            cost_volume_depths = results_dict.get("cost_volume_depth_preds", [])
            visualization_dump["depth_stages"] = {
                "cost_volume": (
                    torch.stack(cost_volume_depths, dim=2)
                    if cost_volume_depths
                    else None
                ),
                "dpt": results_dict.get("dpt_depth_pred", depth.detach()),
                "refined": gaussian_depth.detach(),
            }
            visualization_dump["depth"] = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            )
            visualization_dump["scales"] = rearrange(
                gaussians.scales, "b v r srf spp xyz -> b (v r srf spp) xyz"
            )
            visualization_dump["rotations"] = rearrange(
                gaussians.rotations, "b v r srf spp xyzw -> b (v r srf spp) xyzw"
            )

        gaussians = Gaussians(
            rearrange(
                gaussians.means,
                "b v r srf spp xyz -> b (v r srf spp) xyz",
            ),
            rearrange(
                gaussians.covariances,
                "b v r srf spp i j -> b (v r srf spp) i j",
            ),
            rearrange(
                gaussians.scales,
                "b v r srf spp xy -> b (v r srf spp) xy",
            ),
            rearrange(
                gaussians.rotations,
                "b v r srf spp xyzw -> b (v r srf spp) xyzw",
            ),
            rearrange(
                gaussians.harmonics,
                "b v r srf spp c d_sh -> b (v r srf spp) c d_sh",
            ),
            rearrange(
                gaussians.opacities,
                "b v r srf spp -> b (v r srf spp)",
            ),
        )

        if self.cfg.return_depth or self.cfg.enable_normal_branch:
            # return depth prediction for supervision
            depths = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            ).squeeze(-1).squeeze(-1)
            # print(depths.shape)  # [B, V, H, W]

            return {
                "gaussians": gaussians,
                "depths": depths,
                "normal_outputs": normal_outputs,
            }

        return gaussians

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_patch_shim(
                batch,
                patch_size=self.cfg.shim_patch_size
                * self.cfg.downscale_factor,
            )

            return batch

        return data_shim
