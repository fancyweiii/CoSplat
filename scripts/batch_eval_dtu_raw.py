"""Batch-evaluate exported meshes with raw DTU_TEST cameras and masks."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


SCAN_PATTERN = re.compile(r"^scan(\d+)(?:_train)?(?:_.*)?$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh_root", type=Path, required=True)
    parser.add_argument("--dtu_test_root", type=Path, required=True)
    parser.add_argument("--dtu_official", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument(
        "--eval_script",
        type=Path,
        default=Path("scripts/eval_dtu/evaluate_single_scene_raw.py"),
    )
    parser.add_argument(
        "--image_shape", type=int, nargs=2, default=(256, 256), metavar=("H", "W")
    )
    parser.add_argument("--min_view_support", type=int, default=2)
    parser.add_argument("--mask_dilation_radius", type=int, default=-1)
    parser.add_argument("--translation_scale", type=float, default=1.0 / 200.0)
    parser.add_argument("--mesh_scale_to_official", type=float, default=200.0)
    parser.add_argument("--skip_cull", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def scan_id(scene_name: str) -> int:
    match = SCAN_PATTERN.match(scene_name)
    if match is None:
        raise ValueError(f"Unsupported scene directory: {scene_name}")
    return int(match.group(1))


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.mesh_root / "eval_dtu_raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_dirs = sorted(
        (path for path in args.mesh_root.iterdir() if path.is_dir() and path.name.startswith("scan")),
        key=lambda path: scan_id(path.name),
    )

    summaries = {}
    for scene_dir in scene_dirs:
        mesh_path = scene_dir / "mesh" / "TSDF_gs_post_mesh.ply"
        if not mesh_path.is_file():
            print(f"Skipping {scene_dir.name}: missing {mesh_path}")
            continue
        current_scan = scan_id(scene_dir.name)
        scene_output = output_dir / scene_dir.name
        scene_output.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(args.eval_script),
            "--input_mesh",
            str(mesh_path),
            "--scan_id",
            str(current_scan),
            "--dtu_test_root",
            str(args.dtu_test_root),
            "--dtu_official",
            str(args.dtu_official),
            "--output_dir",
            str(scene_output),
            "--image_shape",
            str(args.image_shape[0]),
            str(args.image_shape[1]),
            "--min_view_support",
            str(args.min_view_support),
            "--mask_dilation_radius",
            str(args.mask_dilation_radius),
            "--translation_scale",
            str(args.translation_scale),
            "--mesh_scale_to_official",
            str(args.mesh_scale_to_official),
            "--device",
            args.device,
        ]
        if args.skip_cull:
            command.append("--skip_cull")
        print("Running:", " ".join(command))
        subprocess.run(command, check=True)

        result_path = scene_output / "results.json"
        if result_path.is_file():
            summaries[scene_dir.name] = json.loads(result_path.read_text())

    if not summaries:
        raise RuntimeError(f"No meshes were evaluated under {args.mesh_root}")
    (output_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    metric_names = set.intersection(
        *(set(metrics) for metrics in summaries.values())
    )
    averages = {
        metric: sum(float(metrics[metric]) for metrics in summaries.values())
        / len(summaries)
        for metric in sorted(metric_names)
    }
    (output_dir / "summary_avg.json").write_text(
        json.dumps(averages, indent=2), encoding="utf-8"
    )
    print("Average metrics:", averages)


if __name__ == "__main__":
    main()


