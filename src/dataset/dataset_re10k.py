import json
import re
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float, UInt8
from PIL import Image
from torch import Tensor
from torch.utils.data import IterableDataset

from ..geometry.projection import get_fov
from .dataset import DatasetCfgCommon
from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_shim import apply_crop_shim
from .types import Stage
from .view_sampler import ViewSampler


@dataclass
class DatasetRE10kCfg(DatasetCfgCommon):
    name: Literal["re10k"]
    roots: list[Path]
    baseline_epsilon: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    test_len: int
    test_chunk_interval: int
    skip_bad_shape: bool = True
    near: float = -1.0
    far: float = -1.0
    baseline_scale_bounds: bool = True
    shuffle_val: bool = True
    train_times_per_scene: int = 1
    highres: bool = False
    use_index_to_load_chunk: Optional[bool] = False
    load_masks: bool = False
    source_image_shape: list[int] | None = None
    depth_range_path: str | None = None
    load_depth_gt: bool = False
    load_normal_teacher: bool = False
    normal_teacher_root: Path | None = None
    test_times_per_scene: int = 1
    dsine_use_source_resolution: bool = False
    shuffle_buffer_size: int = 0


class DatasetRE10k(IterableDataset):
    cfg: DatasetRE10kCfg
    stage: Stage
    view_sampler: ViewSampler

    to_tensor: tf.ToTensor
    chunks: list[Path]
    near: float = 0.1
    far: float = 1000.0
    global_rank: int = 0
    world_size: int = 1

    @staticmethod
    def scene_name_candidates(scene: str) -> tuple[str, ...]:
        """Return exact and legacy DTU scene keys for auxiliary-file lookup."""
        legacy_scene = re.sub(r"_light\d+$", "", scene)
        if legacy_scene == scene:
            return (scene,)
        return scene, legacy_scene

    def __init__(
        self,
        cfg: DatasetRE10kCfg,
        stage: Stage,
        view_sampler: ViewSampler,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.to_tensor = tf.ToTensor()
        if cfg.near != -1:
            self.near = cfg.near
        if cfg.far != -1:
            self.far = cfg.far

        # Collect chunks.
        self.chunks = []
        for i, root in enumerate(cfg.roots):
            root = root / self.data_stage
            if self.cfg.use_index_to_load_chunk:
                with open(root / "index.json", "r") as f:
                    json_dict = json.load(f)
                root_chunks = sorted(list(set(json_dict.values())))
            else:
                root_chunks = sorted(
                    [path for path in root.iterdir() if path.suffix == ".torch"]
                )

            self.chunks.extend(root_chunks)
        if self.cfg.overfit_to_scene is not None:
            chunk_path = self.index[self.cfg.overfit_to_scene]
            self.chunks = [chunk_path] * len(self.chunks)
        if self.stage == "test":
            # testing on a subset for fast speed
            self.chunks = self.chunks[:: cfg.test_chunk_interval]

    def shuffle(self, lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]

    def __iter__(self):
        # Start from the same stable order in every rank/worker. Partitioning must
        # happen before local shuffling, otherwise independently shuffled copies
        # overlap instead of forming disjoint shards.
        chunks = list(self.chunks)
        worker_info = torch.utils.data.get_worker_info()

        if self.stage == "train":
            if self.world_size < 1 or not 0 <= self.global_rank < self.world_size:
                raise ValueError(
                    f"Invalid distributed dataset context: rank={self.global_rank}, "
                    f"world_size={self.world_size}."
                )

            # Match DistributedSampler's padding behavior so every DDP rank owns
            # exactly the same number of scene-light chunks.
            if chunks and self.world_size > 1:
                chunks_per_rank = (len(chunks) + self.world_size - 1) // self.world_size
                total_chunks = chunks_per_rank * self.world_size
                padding = total_chunks - len(chunks)
                chunks.extend(chunks[:padding])
                chunks = chunks[self.global_rank:total_chunks:self.world_size]

            if worker_info is not None:
                chunks = chunks[worker_info.id :: worker_info.num_workers]

        # Preserve the existing test-time worker partitioning.
        elif self.stage == "test" and worker_info is not None:
            chunks = [
                chunk
                for chunk_index, chunk in enumerate(chunks)
                if chunk_index % worker_info.num_workers == worker_info.id
            ]

        # Shuffle only after every rank/worker owns a disjoint subset.
        if self.stage in (("train", "val") if self.cfg.shuffle_val else ("train")):
            chunks = self.shuffle(chunks)

        shuffle_buffer = []
        if self.cfg.shuffle_buffer_size < 0:
            raise ValueError("shuffle_buffer_size must be nonnegative.")

        for chunk_path in chunks:
            # Load the chunk.
            chunk = torch.load(chunk_path)

            if self.cfg.overfit_to_scene is not None:
                item = [x for x in chunk if x["key"] == self.cfg.overfit_to_scene]
                assert len(item) == 1
                chunk = item * len(chunk)

            if self.stage in (("train", "val") if self.cfg.shuffle_val else ("train")):
                chunk = self.shuffle(chunk)

            times_per_scene = (
                self.cfg.test_times_per_scene
                if self.stage == "test"
                else self.cfg.train_times_per_scene
            )

            for run_idx in range(int(times_per_scene * len(chunk))):
                example = chunk[run_idx // times_per_scene]
                extrinsics, intrinsics = self.convert_poses(example["cameras"])
                scene = example["key"]
                repeat_index = (
                    run_idx % times_per_scene if times_per_scene > 1 else None
                )

                try:
                    context_indices, target_indices = self.view_sampler.sample(
                        scene,
                        extrinsics,
                        intrinsics,
                        # One visit draws a random DTU reference. Explicit
                        # repeat indices remain available to experiments that
                        # deliberately request multiple visits per scene.
                        repeat_index=repeat_index,
                    )
                except ValueError:
                    # Skip because the example doesn't have enough frames.
                    continue

                # Skip the example if the field of view is too wide.
                if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
                    continue

                # Load the images.
                context_images = [
                    example["images"][index.item()] for index in context_indices
                ]
                context_images = self.convert_images(context_images)
                target_images = [
                    example["images"][index.item()] for index in target_indices
                ]
                target_images = self.convert_images(target_images)

                context_masks = None
                target_masks = None
                if self.cfg.load_masks:
                    if "masks" not in example:
                        raise KeyError(
                            f"{example['key']} does not contain masks, but "
                            "dataset.load_masks is enabled."
                        )
                    context_masks = self.convert_images(
                        [example["masks"][index.item()] for index in context_indices],
                        is_mask=True,
                    )
                    target_masks = self.convert_images(
                        [example["masks"][index.item()] for index in target_indices],
                        is_mask=True,
                    )

                context_depth_gt = None
                target_depth_gt = None
                context_normal_teacher = None
                # DTU training chunks contain depth_gt, while held-out evaluation
                # chunks may only contain RGB/masks. The depth loss is train-only.
                if self.cfg.load_depth_gt and self.stage == "train":
                    if "depth_gt" not in example:
                        raise KeyError(
                            f"{example['key']} does not contain depth_gt, but "
                            "dataset.load_depth_gt is enabled."
                        )
                    context_depth_gt = self.convert_depths(
                        [example["depth_gt"][index.item()] for index in context_indices]
                    )
                    target_depth_gt = self.convert_depths(
                        [example["depth_gt"][index.item()] for index in target_indices]
                    )

                if self.cfg.load_normal_teacher and self.stage == "train":
                    context_normal_teacher = self.load_normal_teacher(
                        scene, context_indices, len(example["images"])
                    )

                # Skip the example if the images don't have the right shape.
                if self.cfg.source_image_shape is not None:
                    expected_shape = (3, *self.cfg.source_image_shape)
                elif self.cfg.highres:
                    expected_shape = (3, 720, 1280)
                else:
                    expected_shape = (3, 360, 640)
                context_image_invalid = context_images.shape[1:] != expected_shape
                target_image_invalid = target_images.shape[1:] != expected_shape
                expected_mask_shape = (1, *expected_shape[1:])
                context_mask_invalid = (
                    context_masks is not None
                    and context_masks.shape[1:] != expected_mask_shape
                )
                target_mask_invalid = (
                    target_masks is not None
                    and target_masks.shape[1:] != expected_mask_shape
                )
                context_teacher_invalid = (
                    context_normal_teacher is not None
                    and context_normal_teacher.shape[1:] != expected_shape
                )
                if self.cfg.skip_bad_shape and (
                    context_image_invalid
                    or target_image_invalid
                    or context_mask_invalid
                    or target_mask_invalid
                    or context_teacher_invalid
                ):
                    print(
                        f"Skipped bad example {example['key']}. Context shape was "
                        f"{context_images.shape} and target shape was "
                        f"{target_images.shape}."
                    )
                    continue

                nf_scale = 1.0
                output_scene = (
                    f"{scene}_eval{repeat_index:02d}"
                    if self.stage == "test" and repeat_index is not None
                    else scene
                )
                example = {
                    "context": {
                        "extrinsics": extrinsics[context_indices],
                        "intrinsics": intrinsics[context_indices],
                        "image": context_images,
                        "near": self.get_bound("near", len(context_indices), scene)
                        / nf_scale,
                        "far": self.get_bound("far", len(context_indices), scene)
                        / nf_scale,
                        "index": context_indices,
                    },
                    "target": {
                        "extrinsics": extrinsics[target_indices],
                        "intrinsics": intrinsics[target_indices],
                        "image": target_images,
                        "near": self.get_bound("near", len(target_indices), scene)
                        / nf_scale,
                        "far": self.get_bound("far", len(target_indices), scene)
                        / nf_scale,
                        "index": target_indices,
                    },
                    "scene": output_scene,
                }
                if context_masks is not None and target_masks is not None:
                    example["context"]["mask"] = context_masks
                    example["target"]["mask"] = target_masks
                if context_depth_gt is not None and target_depth_gt is not None:
                    example["context"]["depth_gt"] = context_depth_gt
                    example["target"]["depth_gt"] = target_depth_gt
                if context_normal_teacher is not None:
                    example["context"]["normal_teacher"] = context_normal_teacher

                if self.stage == "train" and self.cfg.augment:
                    example = apply_augmentation_shim(example)
                if self.cfg.dsine_use_source_resolution:
                    if self.cfg.source_image_shape is None:
                        raise ValueError(
                            "dsine_use_source_resolution requires source_image_shape"
                        )
                    actual_shape = tuple(example["context"]["image"].shape[-2:])
                    expected_shape = tuple(self.cfg.source_image_shape)
                    if actual_shape != expected_shape:
                        raise ValueError(
                            "Source-resolution DSINE expected context images of shape "
                            f"{expected_shape}, got {actual_shape}"
                        )
                    # Preserve the augmented source-resolution context for DSINE.
                    # apply_crop_shim spreads unknown fields into its output, while
                    # replacing only image/intrinsics with their training crop.
                    example["context"]["dsine_image"] = example["context"]["image"]
                    example["context"]["dsine_intrinsics"] = example["context"][
                        "intrinsics"
                    ]
                example = apply_crop_shim(example, tuple(self.cfg.image_shape))
                if self.stage == "train" and self.cfg.shuffle_buffer_size > 1:
                    if len(shuffle_buffer) < self.cfg.shuffle_buffer_size:
                        shuffle_buffer.append(example)
                        continue

                    # Standard streaming shuffle: randomly emit one buffered
                    # scene-light and replace it with the newly decoded sample.
                    buffer_index = torch.randint(
                        len(shuffle_buffer), size=tuple()
                    ).item()
                    buffered_example = shuffle_buffer[buffer_index]
                    shuffle_buffer[buffer_index] = example
                    yield buffered_example
                else:
                    yield example

        # Randomly drain the remaining cross-chunk scene-light buffer.
        if shuffle_buffer:
            for example in self.shuffle(shuffle_buffer):
                yield example

    def convert_poses(
        self,
        poses: Float[Tensor, "batch 18"],
    ) -> tuple[
        Float[Tensor, "batch 4 4"],  # extrinsics
        Float[Tensor, "batch 3 3"],  # intrinsics
    ]:
        b, _ = poses.shape

        # Convert the intrinsics to a 3x3 normalized K matrix.
        intrinsics = torch.eye(3, dtype=torch.float32)
        intrinsics = repeat(intrinsics, "h w -> b h w", b=b).clone()
        fx, fy, cx, cy = poses[:, :4].T
        intrinsics[:, 0, 0] = fx
        intrinsics[:, 1, 1] = fy
        intrinsics[:, 0, 2] = cx
        intrinsics[:, 1, 2] = cy

        # Convert the extrinsics to a 4x4 OpenCV-style C2W matrix.
        w2c = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
        w2c[:, :3] = rearrange(poses[:, 6:], "b (h w) -> b h w", h=3, w=4)
        return w2c.inverse(), intrinsics

    def convert_images(
        self,
        images: list[UInt8[Tensor, "..."]],
        is_mask: bool = False,
    ) -> Float[Tensor, "batch channel height width"]:
        torch_images = []
        for image in images:
            image = Image.open(BytesIO(image.numpy().tobytes()))
            if is_mask:
                image = image.convert("L")
            torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    @staticmethod
    def convert_depths(depths: list[Tensor]) -> Float[Tensor, "batch height width"]:
        """Convert stored native-resolution DTU depth maps without channels."""
        converted = []
        for depth in depths:
            depth = depth.float()
            if depth.ndim == 3 and depth.shape[0] == 1:
                depth = depth[0]
            if depth.ndim != 2:
                raise ValueError(
                    "Expected each depth_gt map to have shape [H, W] or [1, H, W], "
                    f"but got {tuple(depth.shape)}."
                )
            converted.append(depth)
        return torch.stack(converted)

    @staticmethod
    def convert_normal_teacher(
        normals: list[Tensor],
    ) -> Float[Tensor, "batch 3 height width"]:
        """Convert cached teacher normals to normalized float tensors."""
        converted = []
        for normal in normals:
            normal = normal.float()
            if normal.ndim != 3 or normal.shape[0] != 3:
                raise ValueError(
                    "Expected each teacher normal map to have shape [3,H,W], but got "
                    f"{tuple(normal.shape)}."
                )
            normal_norm = normal.norm(dim=0, keepdim=True)
            valid = torch.isfinite(normal).all(dim=0, keepdim=True) & (
                normal_norm > 1e-6
            )
            normal = torch.where(
                valid,
                torch.nan_to_num(normal) / normal_norm.clamp_min(1e-6),
                torch.zeros_like(normal),
            )
            converted.append(normal)
        return torch.stack(converted)

    def load_normal_teacher(
        self, scene: str, indices: Tensor, expected_frames: int
    ) -> Tensor:
        """Memory-map only the requested frames from a separate DSINE cache."""
        if self.cfg.normal_teacher_root is None:
            raise ValueError(
                "dataset.normal_teacher_root is required when "
                "dataset.load_normal_teacher=true"
            )
        root = Path(self.cfg.normal_teacher_root).expanduser()
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[2] / root
        candidates = [
            root / self.data_stage / f"{candidate}.npy"
            for candidate in self.scene_name_candidates(scene)
        ]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(
                f"Missing external DSINE normal cache for scene {scene}; tried: "
                + ", ".join(str(candidate) for candidate in candidates)
            )
        normals = np.load(path, mmap_mode="r")
        if normals.ndim != 4 or normals.shape[1] != 3:
            raise ValueError(
                f"Expected {path} to contain normals [frames,3,H,W], got "
                f"{normals.shape}."
            )
        if normals.shape[0] != expected_frames:
            raise ValueError(
                f"Teacher normal count for {scene} is {normals.shape[0]}, "
                f"expected {expected_frames}."
            )
        selected = np.asarray(normals[indices.cpu().numpy()], dtype=np.float32)
        return self.convert_normal_teacher(list(torch.from_numpy(selected.copy())))

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
        scene_key: str | None = None,
    ) -> Float[Tensor, " view"]:
        ranges = self.depth_ranges
        range_key = None
        if ranges is not None and scene_key is not None:
            range_key = next(
                (
                    candidate
                    for candidate in self.scene_name_candidates(scene_key)
                    if candidate in ranges
                ),
                None,
            )
        value = torch.tensor(
            ranges[range_key][bound]
            if ranges is not None and range_key is not None
            else getattr(self, bound),
            dtype=torch.float32,
        )
        return repeat(value, "-> v", v=num_views)

    @cached_property
    def depth_ranges(self) -> dict[str, dict[str, float]] | None:
        if not self.cfg.depth_range_path:
            return None
        path = Path(self.cfg.depth_range_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        with path.open("r") as f:
            return json.load(f)

    @property
    def data_stage(self) -> Stage:
        if self.cfg.overfit_to_scene is not None:
            return "test"
        if self.stage == "val":
            return "test"
        return self.stage

    @cached_property
    def index(self) -> dict[str, Path]:
        merged_index = {}
        data_stages = [self.data_stage]
        if self.cfg.overfit_to_scene is not None:
            data_stages = ("test", "train")
        for data_stage in data_stages:
            for i, root in enumerate(self.cfg.roots):
                # Load the root's index.
                with (root / data_stage / "index.json").open("r") as f:
                    index = json.load(f)
                index = {k: Path(root / data_stage / v) for k, v in index.items()}

                # The constituent datasets should have unique keys.
                assert not (set(merged_index.keys()) & set(index.keys()))

                # Merge the root's index into the main index.
                merged_index = {**merged_index, **index}
        return merged_index

    def __len__(self) -> int:
        num_scenes = len(self.index)
        if self.stage == "test":
            if self.cfg.test_len > 0:
                num_scenes = min(num_scenes, self.cfg.test_len)
            length = num_scenes * self.cfg.test_times_per_scene
        else:
            length = num_scenes * self.cfg.train_times_per_scene
        if self.stage == "train" and self.world_size > 1:
            return (length + self.world_size - 1) // self.world_size
        return length
