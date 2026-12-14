"""Infer camera-Z depth, camera normals and a TSDF mesh from a COLMAP scene.

Example::

    python inference.py --scene /data/scene --checkpoint re10k.ckpt

Depth bounds always come from positive observed sparse-point depths. Outputs
use the original COLMAP coordinate system and reconstruction units.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import warnings
from datetime import datetime

import numpy as np
from PIL import Image

from src.geometry.colmap import (
    estimate_bounds, find_mask, image_geometry, load_rgb, read_model, select_jobs,
)
from src.geometry.geometry_export import (
    DepthMapFiles, depth_colors, depth_to_normals, normal_colors, orient_normals, save_mesh,
)


def load_encoder(project, checkpoint, overrides):
    """Build the CoSplat encoder without the renderer, trainer or DSINE teacher."""
    import torch
    from dacite import from_dict
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from src.model.encoder import EncoderCfg, get_encoder

    with initialize_config_dir(config_dir=str(project / "config"), version_base=None):
        cfg = compose(config_name="main", overrides=[
            "mode=test", "wandb.mode=disabled", "dataset.view_sampler.num_context_views=3",
            *overrides,
        ])
    cfg.model.encoder.normal_teacher_inference = False
    cfg.model.encoder.normal_teacher_mode = "external"
    encoder_config = OmegaConf.to_container(cfg.model.encoder, resolve=True)
    encoder = get_encoder(from_dict(EncoderCfg, encoder_config))

    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = data.get("state_dict", data.get("model", data))
    state = {key.removeprefix("module."): value for key, value in state.items()}
    if any(key.startswith("encoder.") for key in state):
        state = {key.removeprefix("encoder."): value for key, value in state.items()
                 if key.startswith("encoder.")}

    # Older checkpoints may have different Gaussian heads or lack refinement.
    target = encoder.state_dict()
    compatible = {
        key: value for key, value in state.items()
        if key in target and value.shape == target[key].shape
    }
    missing = target.keys() - compatible.keys()
    if not any(key.startswith("normal_predictor.") for key in compatible):
        # Without trained normals, propagating along random tangent planes would
        # corrupt the depth map. Export the backbone depth and its normals.
        encoder.cfg.enable_normal_branch = False
        encoder_config["enable_normal_branch"] = False
        warnings.warn("No normal predictor weights found. Using depth gradients for normals.")
    if missing:
        counts = Counter(key.split(".")[0] for key in missing)
        warnings.warn(f"Unmatched encoder tensors by module: {dict(counts)}")
    encoder.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)}/{len(target)} encoder tensors from {checkpoint}", flush=True)
    return encoder.eval(), encoder_config, data.get("global_step")


def write_manifest(path, manifest):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, required=True, help="COLMAP scene with images/ and sparse/[0/]")
    parser.add_argument("--sparse-dir", type=Path, help="Explicit COLMAP model directory")
    parser.add_argument("--images-dir", type=Path, help="Explicit image root")
    parser.add_argument("--checkpoint", type=Path, help="Required for inference; full model or encoder checkpoint")
    parser.add_argument("--output-dir", type=Path, help="Output directory; existing files with the same names are overwritten")
    parser.add_argument("--views", nargs=3, metavar="IMAGE", help="Infer only these three registered image names")
    parser.add_argument("--height", type=int, default=256, help="Inference height (default: 256)")
    parser.add_argument("--width", type=int, default=320, help="Inference width (default: 320)")
    parser.add_argument("--min-sparse-points", type=int, default=16, help="Use scene sparse quantiles below this view observation count")
    parser.add_argument("--scene-scale", type=float, default=1, help="Uniform model-space scale; exported geometry is restored")
    parser.add_argument("--override", action="append", default=[], help="Repeatable Hydra override, e.g. model.encoder.num_scales=1")
    parser.add_argument("--export-mesh", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mesh-resolution", type=int, default=512)
    parser.add_argument("--mesh-min-component-triangles", type=int, default=50)
    parser.add_argument("--validate-only", action="store_true", help="Read images and write sparse ranges/groups without loading a model")
    args = parser.parse_args()
    if min(args.height, args.width) < 32 or args.height % 32 or args.width % 32:
        parser.error("Height and width must be positive multiples of 32")
    if args.min_sparse_points < 1 or not np.isfinite(args.scene_scale) or args.scene_scale <= 0:
        parser.error("Minimum sparse point count and scene scale must be positive")
    if args.mesh_resolution <= 0 or args.mesh_min_component_triangles < 0:
        parser.error("Invalid mesh resolution or component threshold")
    if not args.validate_only and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("Inference requires an existing --checkpoint")
    project = Path(__file__).resolve().parent
    images_dir = args.images_dir or args.scene / "images"
    sparse_dir = args.sparse_dir
    if sparse_dir is None:
        sparse_dir = args.scene / "sparse" / "0"
        if not sparse_dir.is_dir():
            sparse_dir = args.scene / "sparse"
    cameras, images, points = read_model(sparse_dir)
    if len(images) < 3:
        parser.error("At least three registered images are required")
    poses = {image.image_id: image.w2c() for image in images}
    intrinsics = {image.image_id: image_geometry(cameras[image.camera_id], args.height, args.width)[0] for image in images}
    by_id = {image.image_id: image for image in images}
    mask_directory = args.scene / "masks"
    mask_paths = {image.image_id: find_mask(mask_directory, image.name) for image in images}

    @lru_cache(maxsize=6)
    def image_data(image_id):
        image = by_id[image_id]
        return load_rgb(images_dir / image.name, cameras[image.camera_id], args.height, args.width,
                        mask_path=mask_paths[image_id])

    bounds, visible_ids = estimate_bounds(
        images, points, poses, intrinsics, args.min_sparse_points,
        mask_loader=lambda image_id: image_data(image_id)[2] if mask_paths[image_id] is not None else None,
    )
    jobs, skipped = select_jobs(images, points, poses, visible_ids, args.views)
    for image_id in sorted({key for job in jobs for key in job["inputs"]}):
        image_data(image_id)
    output = args.output_dir or project / "outputs" / "inference" / f"{args.scene.name}_{datetime.now():%Y%m%d_%H%M%S}"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "inference.json"
    manifest = {
        "status": "validated" if args.validate_only else "running",
        "scene": str(args.scene.resolve()), "sparse_dir": str(sparse_dir.resolve()),
        "images_dir": str(images_dir.resolve()),
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "image_shape": [args.height, args.width], "scene_scale": args.scene_scale,
        "foreground_masks": {"directory": str(mask_directory.resolve()) if mask_directory.is_dir() else None,
                             "matched_images": sum(path is not None for path in mask_paths.values()),
                             "convention": "zero is background; nonzero is foreground"},
        "coordinates": "original COLMAP world; camera-Z depth in reconstruction units; camera-facing XYZ normals",
        "depth_range_protocol": {"source": "sparse_observations", "quantiles": [0.01, 0.99],
                                 "margins": [0.8, 1.2], "min_view_points": args.min_sparse_points,
                                 "mask_filter": "foreground sparse observations when a view mask is available"},
        "cameras": {str(image.image_id): {"name": image.name, **bounds[image.image_id],
                     "foreground_mask": str(mask_paths[image.image_id].resolve()) if mask_paths[image.image_id] else None,
                     "intrinsics_normalized": intrinsics[image.image_id].tolist(),
                     "c2w": np.linalg.inv(poses[image.image_id]).tolist()} for image in images},
        "groups": jobs, "skipped": skipped, "outputs": [],
    }
    write_manifest(manifest_path, manifest)
    print(f"Prepared {len(jobs)} three-view groups; skipped {len(skipped)} reference images. Saved {manifest_path}", flush=True)
    if args.validate_only:
        return

    run_scene_inference(args, project, output, manifest, image_data)


def run_scene_inference(args, project, output, manifest, image_data, model=None):
    """Shared three-view prediction/export for prepared native-coordinate cameras."""
    cameras = {int(key): value for key, value in manifest["cameras"].items()}
    intrinsics = {key: np.asarray(value["intrinsics_normalized"]) for key, value in cameras.items()}
    bounds = cameras
    jobs = manifest["groups"]
    # cuda:0 is the first logical GPU exposed by the caller's environment.
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available; check CUDA_VISIBLE_DEVICES and GPU availability")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    print(f"CUDA_VISIBLE_DEVICES={visible_devices!r}; using {device} ({torch.cuda.get_device_name(device)})", flush=True)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    if model is None:
        encoder, config, checkpoint_step = load_encoder(project, args.checkpoint, args.override)
        encoder = encoder.to(device)
    else:
        encoder, config, checkpoint_step = model
    manifest_path = output / "inference.json"
    manifest["config"] = config
    manifest["checkpoint_step"] = checkpoint_step
    manifest["device"] = {"logical": str(device), "cuda_visible_devices": visible_devices,
                          "name": torch.cuda.get_device_name(device)}
    write_manifest(manifest_path, manifest)
    for job_index, job in enumerate(jobs, 1):
        ids = job["inputs"]
        rgb = np.stack([image_data(key)[0] for key in ids])
        k = np.stack([intrinsics[key] for key in ids])
        c2w = np.stack([cameras[key]["c2w"] for key in ids])
        c2w[:, :3, 3] *= args.scene_scale
        near = np.array([bounds[key]["near"] for key in ids]) * args.scene_scale
        far = np.array([bounds[key]["far"] for key in ids]) * args.scene_scale
        context = {
            "image": torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2)[None].to(device, dtype=torch.float32) / 255,
            "intrinsics": torch.tensor(k[None], device=device, dtype=torch.float32),
            "extrinsics": torch.tensor(c2w[None], device=device, dtype=torch.float32),
            "near": torch.tensor(near[None], device=device, dtype=torch.float32),
            "far": torch.tensor(far[None], device=device, dtype=torch.float32),
            "index": torch.tensor([ids], device=device, dtype=torch.int64),
        }
        with torch.inference_mode():
            prediction = encoder(context, global_step=checkpoint_step or 0, deterministic=True,
                                 geometry_only=True, scene_names=[Path(manifest["scene"]).name])
        depth_maps = prediction["depths"][0].float().cpu().numpy() / args.scene_scale
        head = prediction.get("normals")
        normal_maps = None if head is None else head[0].float().cpu().numpy().transpose(0, 2, 3, 1)
        for position in job["save_positions"]:
            image_id = ids[position]
            depth = depth_maps[position]
            valid = image_data(image_id)[2] & np.isfinite(depth) & (depth > 0)
            depth = np.where(valid, depth, 0).astype(np.float32)
            if normal_maps is None:
                normals, normal_valid = depth_to_normals(depth, k[position])
            else:
                normals = orient_normals(normal_maps[position], k[position])
                normal_valid = np.linalg.norm(normals, axis=-1) > 0
            normals = np.where((valid & normal_valid)[..., None], normals, 0).astype(np.float32)
            directory = output / "views" / f"{image_id:08d}"
            directory.mkdir(parents=True, exist_ok=True)
            np.save(directory / "depth.npy", depth)
            np.save(directory / "normal.npy", normals)
            Image.fromarray(rgb[position]).save(directory / "rgb.png")
            Image.fromarray(valid.astype(np.uint8) * 255).save(directory / "valid_mask.png")
            Image.fromarray(depth_colors(depth, bounds[image_id]["near"], bounds[image_id]["far"])).save(directory / "depth.png")
            Image.fromarray(normal_colors(normals, valid & normal_valid)).save(directory / "normal.png")
            manifest["outputs"].append({"image_id": image_id, "name": cameras[image_id]["name"],
                                        "directory": str(directory.relative_to(output)), "input_view_ids": ids,
                                        "normal_source": "depth_gradient" if normal_maps is None else "student_head"})
        write_manifest(manifest_path, manifest)
        print(f"[{job_index}/{len(jobs)}] inputs {ids}", flush=True)
        del prediction, context

    if args.export_mesh:
        import open3d as o3d

        records = manifest["outputs"]
        directories = [output / record["directory"] for record in records]
        depths = DepthMapFiles([directory / "depth.npy" for directory in directories], args.height, args.width)
        colors = (np.asarray(Image.open(directory / "rgb.png"), dtype=np.float32) / 255 for directory in directories)
        ids = [record["image_id"] for record in records]
        mesh_directory = output / "mesh"
        mesh_directory.mkdir(exist_ok=True)
        manifest["mesh"] = save_mesh(
            o3d, mesh_directory, depths, colors,
            np.stack([intrinsics[key] for key in ids]),
            np.stack([cameras[key]["c2w"] for key in ids]),
            np.array([bounds[key]["far"] for key in ids]),
            args.mesh_resolution, args.mesh_min_component_triangles,
        )
    manifest["status"] = "complete"
    write_manifest(manifest_path, manifest)
    print(f"Saved {len(manifest['outputs'])} depth/normal predictions to {output}", flush=True)
    return encoder, config, checkpoint_step


if __name__ == "__main__":
    main()
