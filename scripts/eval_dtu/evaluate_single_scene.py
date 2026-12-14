import argparse
import glob
import json
import os
import re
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

import render_utils as rend_util


SCENE_NAME_PATTERN = re.compile(r"^(scan\d+)(?:_train)?(?:_(\d+))?$")


def parse_scene_name(scene_name: str) -> str:
    match = SCENE_NAME_PATTERN.match(scene_name)
    if match is None:
        raise ValueError(f"Unsupported scene name: {scene_name}")
    return match.group(1)


def ordered_unique(indices: list[int]) -> list[int]:
    ordered = []
    for idx in indices:
        if idx not in ordered:
            ordered.append(idx)
    return ordered


def load_context_indices(index_path: str | None, scene_name: str, fallback_count: int) -> list[int]:
    if index_path is None:
        return list(range(fallback_count))

    raw = json.loads(Path(index_path).read_text())
    if scene_name in raw and raw[scene_name] is not None:
        return ordered_unique(list(raw[scene_name]["context"]))

    base_scene = parse_scene_name(scene_name)
    grouped_context = []
    for key, entry in raw.items():
        if entry is None:
            continue
        if parse_scene_name(key) == base_scene:
            grouped_context.extend(entry["context"])

    if grouped_context:
        return ordered_unique(grouped_context)

    raise KeyError(f"Could not find scene {scene_name} or base scene {base_scene} in {index_path}")


def get_image_source_shape(image_dir: str, fallback_shape: tuple[int, int] | None) -> tuple[int, int]:
    image_paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    if not image_paths:
        if fallback_shape is None:
            raise FileNotFoundError(f"No PNG images found in {image_dir}")
        return fallback_shape

    image = cv2.imread(image_paths[0], cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Failed to read image {image_paths[0]}")
    return image.shape[:2]


def adjust_intrinsics_for_crop(intrinsics: np.ndarray, source_shape: tuple[int, int], target_shape: tuple[int, int]) -> np.ndarray:
    h_in, w_in = source_shape
    h_out, w_out = target_shape

    scale_factor = max(h_out / h_in, w_out / w_in)
    h_scaled = round(h_in * scale_factor)
    w_scaled = round(w_in * scale_factor)

    row = (h_scaled - h_out) // 2
    col = (w_scaled - w_out) // 2

    adjusted = intrinsics.copy()
    scale_x = w_scaled / w_in
    scale_y = h_scaled / h_in
    adjusted[0, 0] *= scale_x
    adjusted[1, 1] *= scale_y
    adjusted[0, 2] = adjusted[0, 2] * scale_x - col
    adjusted[1, 2] = adjusted[1, 2] * scale_y - row
    return adjusted


def resize_and_crop_mask(
    mask: np.ndarray,
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> np.ndarray:
    h_in, w_in = source_shape
    h_out, w_out = target_shape

    if mask.shape[:2] != source_shape:
        mask = cv2.resize(mask, (w_in, h_in), interpolation=cv2.INTER_NEAREST)

    scale_factor = max(h_out / h_in, w_out / w_in)
    h_scaled = round(h_in * scale_factor)
    w_scaled = round(w_in * scale_factor)
    mask = cv2.resize(mask, (w_scaled, h_scaled), interpolation=cv2.INTER_NEAREST)

    row = (h_scaled - h_out) // 2
    col = (w_scaled - w_out) // 2
    return mask[row : row + h_out, col : col + w_out]


def load_mask(mask_dir: str, view_idx: int, source_shape: tuple[int, int], target_shape: tuple[int, int]) -> np.ndarray:
    path = os.path.join(mask_dir, f"{view_idx:03d}.png")
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Failed to read mask {path}")
    return resize_and_crop_mask(mask, source_shape, target_shape)


def projection_coverage(
    vertices: np.ndarray,
    projection: np.ndarray,
    image_shape: tuple[int, int],
) -> float:
    """Return the fraction of sampled vertices projecting inside one image."""
    if len(vertices) > 10000:
        sample_indices = np.linspace(0, len(vertices) - 1, 10000, dtype=np.int64)
        vertices = vertices[sample_indices]
    vertices_h = np.concatenate(
        (vertices, np.ones((len(vertices), 1), dtype=vertices.dtype)),
        axis=-1,
    )
    camera_points = vertices_h @ projection[:3, :4].T
    uv = camera_points[:, :2] / np.clip(camera_points[:, 2:3], 1e-8, None)
    height, width = image_shape
    valid = (
        np.isfinite(uv).all(axis=-1)
        & (camera_points[:, 2] > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )
    return float(valid.mean())


def cull_scan(
    scene_name,
    mesh_path,
    result_mesh_file,
    instance_dir,
    index_path,
    image_shape,
    min_view_support=2,
    mask_dilation_radius=-1,
    mesh_coordinate_space="auto",
):
    del scene_name, index_path  # Culling deliberately uses every available mask.
    image_dir = f"{instance_dir}/images"
    image_paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    cam_file = f"{instance_dir}/cameras.npz"
    camera_dict = np.load(cam_file)
    n_images = len(image_paths)
    scale_mats = [camera_dict[f"scale_mat_{idx}"].astype(np.float32) for idx in range(n_images)]
    world_mats = [camera_dict[f"world_mat_{idx}"].astype(np.float32) for idx in range(n_images)]

    source_shape = get_image_source_shape(image_dir, fallback_shape=None)
    if mask_dilation_radius < 0:
        mask_dilation_radius = max(1, round(5 * max(image_shape) / 1600))

    mesh = trimesh.load(mesh_path)
    vertices_np = np.asarray(mesh.vertices)
    if mesh_coordinate_space == "auto":
        probe_views = np.linspace(
            0, n_images - 1, min(8, n_images), dtype=np.int64
        )
        world_score = np.mean(
            [
                projection_coverage(vertices_np, world_mats[idx], source_shape)
                for idx in probe_views
            ]
        )
        normalized_score = np.mean(
            [
                projection_coverage(
                    vertices_np,
                    world_mats[idx] @ scale_mats[idx],
                    source_shape,
                )
                for idx in probe_views
            ]
        )
        mesh_coordinate_space = (
            "world" if world_score >= normalized_score else "normalized"
        )
        print(
            "Mesh coordinate-space auto detection: "
            f"world_coverage={world_score:.3f}, "
            f"normalized_coverage={normalized_score:.3f}, "
            f"selected={mesh_coordinate_space}"
        )

    projection_mats = {}
    intrinsics_all = {}
    pose_all = {}
    for idx, (scale_mat, world_mat) in enumerate(zip(scale_mats, world_mats)):
        P = (
            world_mat
            if mesh_coordinate_space == "world"
            else world_mat @ scale_mat
        )[:3, :4]
        projection_mats[idx] = P
        intrinsics, pose = rend_util.load_K_Rt_from_P(None, P)
        intrinsics = adjust_intrinsics_for_crop(intrinsics, source_shape, image_shape)
        intrinsics_all[idx] = torch.from_numpy(intrinsics).float()
        pose_all[idx] = torch.from_numpy(pose).float()

    mask_dir = f"{instance_dir}/mask"
    available_views = []
    for mask_path in sorted(glob.glob(os.path.join(mask_dir, "*.png"))):
        try:
            view_idx = int(Path(mask_path).stem)
        except ValueError:
            continue
        if 0 <= view_idx < n_images:
            available_views.append(view_idx)
    available_views = ordered_unique(available_views)

    selected_views = []
    for view_idx in available_views:
        projection = projection_mats[view_idx]
        duplicate = any(
            np.allclose(
                projection,
                projection_mats[other],
                atol=1e-6,
                rtol=1e-6,
            )
            for other in selected_views
        )
        if not duplicate:
            selected_views.append(view_idx)

    if len(selected_views) < min_view_support:
        raise ValueError(
            f"Need at least {min_view_support} independent masked views for culling, "
            f"but found {len(selected_views)} in {mask_dir}."
        )

    masks = {
        idx: load_mask(mask_dir, idx, source_shape, image_shape)
        for idx in selected_views
    }
    print(
        f"Culling with all masks: {len(available_views)} files, "
        f"{len(selected_views)} independent cameras, "
        f"min_view_support={min_view_support}, "
        f"mask_dilation_radius={mask_dilation_radius}"
    )

    width = image_shape[1]
    height = image_shape[0]
    vertices = mesh.vertices

    vertices = torch.from_numpy(vertices).cuda()
    vertices = torch.cat((vertices, torch.ones_like(vertices[:, :1])), dim=-1)
    vertices = vertices.permute(1, 0).float()

    support_count = torch.zeros(
        vertices.shape[1], dtype=torch.int16, device=vertices.device
    )
    for view_idx in tqdm(selected_views, desc="Counting foreground-mask support"):
        pose = pose_all[view_idx]
        w2c = torch.inverse(pose).cuda()
        intrinsic = intrinsics_all[view_idx].cuda()

        with torch.no_grad():
            cam_points = intrinsic @ w2c @ vertices
            pix_coords = cam_points[:2, :] / (cam_points[2, :].unsqueeze(0) + 1e-6)
            pix_coords = pix_coords.permute(1, 0)
            pix_coords[..., 0] /= width - 1
            pix_coords[..., 1] /= height - 1
            pix_coords = (pix_coords - 0.5) * 2
            valid = (
                (cam_points[2, :] > 0)
                & ((pix_coords > -1.0) & (pix_coords < 1.0)).all(dim=-1)
            )

            maski = masks[view_idx]
            if maski.ndim == 3:
                maski = maski[:, :, 0]
            maski = maski > 127
            if mask_dilation_radius > 0:
                maski = binary_dilation(maski, disk(mask_dilation_radius))
            maski = torch.from_numpy(maski.astype(np.float32))[None, None].cuda()

            sampled_mask = F.grid_sample(
                maski,
                pix_coords[None, None],
                mode="nearest",
                padding_mode="zeros",
                align_corners=True,
            )[0, -1, 0]

            support_count += (valid & (sampled_mask > 0.0)).to(
                support_count.dtype
            )

    support_count_np = support_count.cpu().numpy()
    support_summary = ", ".join(
        f">={count}:{int((support_count_np >= count).sum())}"
        for count in range(1, min(5, len(selected_views)) + 1)
    )
    print(
        "Vertex foreground support: "
        f"min={int(support_count_np.min())}, "
        f"max={int(support_count_np.max())}, "
        f"mean={float(support_count_np.mean()):.2f}, "
        f"{support_summary}"
    )
    vertex_mask = support_count_np >= min_view_support
    face_mask = vertex_mask[mesh.faces].all(axis=1)
    original_vertices = len(mesh.vertices)
    original_faces = len(mesh.faces)
    mesh.update_faces(face_mask)
    mesh.remove_unreferenced_vertices()
    print(
        "Mesh all-mask support filtering: "
        f"vertices {original_vertices}->{len(mesh.vertices)}, "
        f"faces {original_faces}->{len(mesh.faces)}"
    )

    if mesh_coordinate_space == "normalized":
        scale_mat = scale_mats[0]
        mesh.vertices = mesh.vertices * scale_mat[0, 0] + scale_mat[:3, 3][None]
    mesh.export(result_mesh_file)
    del mesh


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Arguments to evaluate the mesh.")
    parser.add_argument("--input_mesh", type=str, help="path to the mesh to be evaluated")
    parser.add_argument("--scan_id", type=str, help="scan id of the input mesh")
    parser.add_argument("--scene_name", type=str, default=None, help="scene key, e.g. scan105 or scan105_00")
    parser.add_argument("--output_dir", type=str, default="evaluation_results_single", help="path to the output folder")
    parser.add_argument("--mask_dir", type=str, default="mask", help="path to 2DGS-formatted DTU root")
    parser.add_argument("--DTU", type=str, default="Offical_DTU_Dataset", help="path to the GT DTU point clouds")
    parser.add_argument(
        "--index_path",
        type=str,
        default="assets/evaluation_index_dtu_local_nctx2.json",
        help="evaluation index used to select context views",
    )
    parser.add_argument(
        "--image_shape",
        type=int,
        nargs=2,
        default=(256, 256),
        metavar=("HEIGHT", "WIDTH"),
        help="final cropped image shape used during evaluation",
    )
    parser.add_argument(
        "--skip_cull",
        action="store_true",
        help="skip visibility culling and evaluate the input mesh directly",
    )
    parser.add_argument(
        "--min_view_support",
        type=int,
        default=2,
        help="minimum number of independent foreground masks supporting each vertex",
    )
    parser.add_argument(
        "--mask_dilation_radius",
        type=int,
        default=-1,
        help=(
            "foreground-mask dilation radius at --image_shape; negative uses "
            "an automatic radius scaled to the image resolution"
        ),
    )
    parser.add_argument(
        "--mesh_coordinate_space",
        choices=("auto", "normalized", "world"),
        default="auto",
        help="input mesh coordinate system; auto selects by camera projection coverage",
    )
    args = parser.parse_args()

    out_dir = args.output_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    scene_name = args.scene_name if args.scene_name is not None else f"scan{args.scan_id}"
    ply_file = args.input_mesh
    result_mesh_file = os.path.join(out_dir, "culled_mesh.ply")
    eval_mesh_file = ply_file

    if not args.skip_cull:
        cull_scan(
            scene_name=scene_name,
            mesh_path=ply_file,
            result_mesh_file=result_mesh_file,
            instance_dir=os.path.join(args.mask_dir, f"scan{args.scan_id}"),
            index_path=args.index_path,
            image_shape=tuple(args.image_shape),
            min_view_support=args.min_view_support,
            mask_dilation_radius=args.mask_dilation_radius,
            mesh_coordinate_space=args.mesh_coordinate_space,
        )
        eval_mesh_file = result_mesh_file

    script_dir = os.path.dirname(os.path.abspath(__file__))
    cmd = [
        sys.executable,
        f"{script_dir}/eval.py",
        "--data",
        eval_mesh_file,
        "--scan",
        str(args.scan_id),
        "--mode",
        "mesh",
        "--dataset_dir",
        args.DTU,
        "--vis_out_dir",
        out_dir,
    ]
    subprocess.run(cmd, check=True)
