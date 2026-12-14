"""Cull and evaluate one mesh using raw-coordinate DTU_TEST data.

The model mesh is assumed to use experiment coordinates, where DTU translations
were multiplied by 1/200. Mask culling is performed in that coordinate system.
The resulting mesh is then multiplied by 200 before running the official DTU
accuracy/completeness evaluator.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from skimage.morphology import binary_dilation, disk
from tqdm import tqdm


NUM_DTU_VIEWS = 49
RAW_HEIGHT = 1200
RAW_WIDTH = 1600
PREPROCESS_HEIGHT = 600
PREPROCESS_WIDTH = 800
ENCODED_HEIGHT = 512
ENCODED_WIDTH = 640
PREPROCESS_TOP = (PREPROCESS_HEIGHT - ENCODED_HEIGHT) // 2
PREPROCESS_LEFT = (PREPROCESS_WIDTH - ENCODED_WIDTH) // 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_mesh", type=Path, required=True)
    parser.add_argument("--scan_id", type=int, required=True)
    parser.add_argument(
        "--dtu_test_root",
        type=Path,
        required=True,
        help="DTU_TEST root containing cameras/ and scan*/mask/.",
    )
    parser.add_argument(
        "--dtu_official",
        type=Path,
        required=True,
        help="Official evaluation root containing ObsMask and Points/stl.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--image_shape", type=int, nargs=2, default=(256, 256), metavar=("H", "W")
    )
    parser.add_argument("--min_view_support", type=int, default=2)
    parser.add_argument(
        "--mask_dilation_radius",
        type=int,
        default=-1,
        help="Negative selects a resolution-scaled default.",
    )
    parser.add_argument("--translation_scale", type=float, default=1.0 / 200.0)
    parser.add_argument(
        "--mesh_scale_to_official",
        type=float,
        default=200.0,
        help="Scale from experiment mesh coordinates to official DTU coordinates.",
    )
    parser.add_argument("--skip_cull", action="store_true")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device used for mask projection.",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    return torch.device(name)


def read_camera(path: Path, translation_scale: float) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text().splitlines()
    if len(lines) < 10:
        raise ValueError(f"Malformed camera file: {path}")
    world_to_camera = np.fromstring(
        " ".join(lines[1:5]), dtype=np.float32, sep=" "
    ).reshape(4, 4)
    intrinsic = np.fromstring(
        " ".join(lines[7:10]), dtype=np.float32, sep=" "
    ).reshape(3, 3)
    world_to_camera = world_to_camera.copy()
    world_to_camera[:3, 3] *= translation_scale
    return intrinsic, world_to_camera


def preprocess_intrinsic(intrinsic: np.ndarray) -> np.ndarray:
    adjusted = intrinsic.copy()
    adjusted[0, 0] *= PREPROCESS_WIDTH / RAW_WIDTH
    adjusted[1, 1] *= PREPROCESS_HEIGHT / RAW_HEIGHT
    adjusted[0, 2] = (
        adjusted[0, 2] * PREPROCESS_WIDTH / RAW_WIDTH - PREPROCESS_LEFT
    )
    adjusted[1, 2] = (
        adjusted[1, 2] * PREPROCESS_HEIGHT / RAW_HEIGHT - PREPROCESS_TOP
    )
    return adjusted


def adjust_intrinsic_for_dataset_crop(
    intrinsic: np.ndarray, target_shape: tuple[int, int]
) -> np.ndarray:
    h_out, w_out = target_shape
    scale = max(h_out / ENCODED_HEIGHT, w_out / ENCODED_WIDTH)
    h_scaled = round(ENCODED_HEIGHT * scale)
    w_scaled = round(ENCODED_WIDTH * scale)
    row = (h_scaled - h_out) // 2
    col = (w_scaled - w_out) // 2

    adjusted = intrinsic.copy()
    adjusted[0, 0] *= w_scaled / ENCODED_WIDTH
    adjusted[1, 1] *= h_scaled / ENCODED_HEIGHT
    adjusted[0, 2] = adjusted[0, 2] * w_scaled / ENCODED_WIDTH - col
    adjusted[1, 2] = adjusted[1, 2] * h_scaled / ENCODED_HEIGHT - row
    return adjusted


def preprocess_mask(path: Path, target_shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape[:2] != (RAW_HEIGHT, RAW_WIDTH):
        raise ValueError(f"{path}: expected 1200x1600, got {mask.shape[:2]}")
    if mask.ndim == 3:
        if mask.shape[2] == 4:
            mask = mask[:, :, 3]
        else:
            mask = cv2.cvtColor(mask[:, :, :3], cv2.COLOR_BGR2GRAY)

    mask = cv2.resize(
        mask, (PREPROCESS_WIDTH, PREPROCESS_HEIGHT), interpolation=cv2.INTER_NEAREST
    )
    mask = mask[
        PREPROCESS_TOP : PREPROCESS_TOP + ENCODED_HEIGHT,
        PREPROCESS_LEFT : PREPROCESS_LEFT + ENCODED_WIDTH,
    ]

    h_out, w_out = target_shape
    scale = max(h_out / ENCODED_HEIGHT, w_out / ENCODED_WIDTH)
    h_scaled = round(ENCODED_HEIGHT * scale)
    w_scaled = round(ENCODED_WIDTH * scale)
    mask = cv2.resize(mask, (w_scaled, h_scaled), interpolation=cv2.INTER_NEAREST)
    row = (h_scaled - h_out) // 2
    col = (w_scaled - w_out) // 2
    return mask[row : row + h_out, col : col + w_out]


def find_mask(mask_dir: Path, view_index: int) -> Path:
    candidates = (
        mask_dir / f"{view_index:03d}.png",
        mask_dir / f"{view_index:06d}.png",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No mask for view {view_index} under {mask_dir}")


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [geometry for geometry in loaded.geometry.values() if isinstance(geometry, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No triangle mesh in {path}")
        loaded = trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Expected triangle mesh in {path}, got {type(loaded)}")
    if len(loaded.vertices) == 0 or len(loaded.faces) == 0:
        raise ValueError(f"Empty mesh: {path}")
    return loaded


def cull_mesh(
    mesh: trimesh.Trimesh,
    camera_dir: Path,
    mask_dir: Path,
    image_shape: tuple[int, int],
    translation_scale: float,
    min_view_support: int,
    dilation_radius: int,
    device: torch.device,
) -> trimesh.Trimesh:
    if min_view_support < 1 or min_view_support > NUM_DTU_VIEWS:
        raise ValueError(f"Invalid min_view_support={min_view_support}")
    if dilation_radius < 0:
        dilation_radius = max(1, round(5 * max(image_shape) / RAW_WIDTH))

    vertices_np = np.asarray(mesh.vertices)
    vertices = torch.from_numpy(vertices_np).to(device=device, dtype=torch.float32)
    vertices = torch.cat((vertices, torch.ones_like(vertices[:, :1])), dim=-1).T
    support = torch.zeros(vertices.shape[1], dtype=torch.int16, device=device)
    height, width = image_shape

    for view_index in tqdm(range(NUM_DTU_VIEWS), desc="Projecting DTU masks"):
        intrinsic, world_to_camera = read_camera(
            camera_dir / f"{view_index:08d}_cam.txt", translation_scale
        )
        intrinsic = adjust_intrinsic_for_dataset_crop(
            preprocess_intrinsic(intrinsic), image_shape
        )
        intrinsic4 = np.eye(4, dtype=np.float32)
        intrinsic4[:3, :3] = intrinsic
        projection = torch.from_numpy(intrinsic4 @ world_to_camera).to(device)

        mask = preprocess_mask(find_mask(mask_dir, view_index), image_shape) > 127
        if dilation_radius > 0:
            mask = binary_dilation(mask, disk(dilation_radius))
        mask_tensor = torch.from_numpy(mask.astype(np.float32))[None, None].to(device)

        with torch.no_grad():
            camera_points = projection @ vertices
            pixels = camera_points[:2] / camera_points[2:3].clamp_min(1e-6)
            grid = pixels.T
            grid[:, 0] = grid[:, 0] / (width - 1) * 2 - 1
            grid[:, 1] = grid[:, 1] / (height - 1) * 2 - 1
            valid = (
                (camera_points[2] > 0)
                & torch.isfinite(grid).all(dim=-1)
                & ((grid >= -1) & (grid <= 1)).all(dim=-1)
            )
            sampled = F.grid_sample(
                mask_tensor,
                grid[None, None],
                mode="nearest",
                padding_mode="zeros",
                align_corners=True,
            )[0, 0, 0]
            support += (valid & (sampled > 0.5)).to(support.dtype)

    support_np = support.cpu().numpy()
    vertex_keep = support_np >= min_view_support
    face_keep = vertex_keep[np.asarray(mesh.faces)].all(axis=1)
    original_vertices, original_faces = len(mesh.vertices), len(mesh.faces)
    mesh.update_faces(face_keep)
    mesh.remove_unreferenced_vertices()
    print(
        f"Mask culling: vertices {original_vertices}->{len(mesh.vertices)}, "
        f"faces {original_faces}->{len(mesh.faces)}, "
        f"support={min_view_support}/{NUM_DTU_VIEWS}, dilation={dilation_radius}"
    )
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError("Mask culling removed the entire mesh")
    return mesh


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scan_dir = args.dtu_test_root / f"scan{args.scan_id}"
    camera_dir = args.dtu_test_root / "cameras"
    mask_dir = scan_dir / "mask"
    if not camera_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"Invalid DTU test root: {args.dtu_test_root}")

    mesh = load_mesh(args.input_mesh)
    if not args.skip_cull:
        mesh = cull_mesh(
            mesh=mesh,
            camera_dir=camera_dir,
            mask_dir=mask_dir,
            image_shape=tuple(args.image_shape),
            translation_scale=args.translation_scale,
            min_view_support=args.min_view_support,
            dilation_radius=args.mask_dilation_radius,
            device=resolve_device(args.device),
        )
        experiment_mesh_path = args.output_dir / "culled_mesh_experiment.ply"
        mesh.export(experiment_mesh_path)

    official_mesh = mesh.copy()
    official_mesh.vertices = np.asarray(official_mesh.vertices) * args.mesh_scale_to_official
    official_mesh_path = args.output_dir / "evaluation_mesh_official.ply"
    official_mesh.export(official_mesh_path)

    eval_script = Path(__file__).resolve().parent / "eval.py"
    command = [
        sys.executable,
        str(eval_script),
        "--data",
        str(official_mesh_path),
        "--scan",
        str(args.scan_id),
        "--mode",
        "mesh",
        "--dataset_dir",
        str(args.dtu_official),
        "--vis_out_dir",
        str(args.output_dir),
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()


