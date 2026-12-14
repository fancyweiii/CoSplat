"""Read registered COLMAP views, align images and select covisible triplets."""
from __future__ import annotations

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from PIL import Image


CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
PARAMETER_COUNTS = {name: count for name, count in CAMERA_MODELS.values()}
SIMPLE_MODELS = {
    "SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL",
    "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE",
}


@dataclass(frozen=True)
class Camera:
    model: str
    width: int
    height: int
    params: np.ndarray

    def intrinsic(self):
        if self.model in SIMPLE_MODELS:
            focal, cx, cy = self.params[:3]
            fx = fy = focal
        else:
            fx, fy, cx, cy = self.params[:4]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


@dataclass(frozen=True)
class RegisteredImage:
    image_id: int
    camera_id: int
    name: str
    qvec: np.ndarray
    tvec: np.ndarray
    point_ids: frozenset[int]

    def w2c(self):
        norm = np.linalg.norm(self.qvec)
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError(f"Invalid quaternion for {self.name}")
        w, x, y, z = self.qvec / norm
        pose = np.eye(4)
        pose[:3, :3] = [
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
        ]
        pose[:3, 3] = self.tvec
        if not np.isfinite(pose).all():
            raise ValueError(f"Non-finite camera pose for {self.name}")
        return pose


def unpack(handle, layout):
    size = struct.calcsize("<" + layout)
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated COLMAP file: {handle.name}")
    return struct.unpack("<" + layout, data)


def text_lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.lstrip().startswith("#"):
                yield line.strip()


def read_model(directory):
    """Read standard camera/image/point records, preferring a complete binary model."""
    names = ("cameras", "images", "points3D")
    cameras, images, points = {}, [], {}
    if all((directory / f"{name}.bin").is_file() for name in names):
        with (directory / "cameras.bin").open("rb") as handle:
            for _ in range(unpack(handle, "Q")[0]):
                camera_id, model_id, width, height = unpack(handle, "iiQQ")
                if model_id not in CAMERA_MODELS:
                    raise ValueError(f"Unsupported COLMAP camera model ID {model_id}")
                model, count = CAMERA_MODELS[model_id]
                cameras[camera_id] = Camera(model, width, height, np.array(unpack(handle, "d" * count)))
        with (directory / "images.bin").open("rb") as handle:
            for _ in range(unpack(handle, "Q")[0]):
                image_id, *values = unpack(handle, "idddddddi")
                name_bytes = bytearray()
                while True:
                    char = handle.read(1)
                    if not char:
                        raise ValueError("Truncated image name in images.bin")
                    if char == b"\0":
                        break
                    name_bytes.extend(char)
                count = unpack(handle, "Q")[0]
                data = handle.read(24 * count)
                if len(data) != 24 * count:
                    raise ValueError("Truncated observations in images.bin")
                observations = np.frombuffer(data, dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
                point_ids = frozenset(int(x) for x in observations["id"] if x >= 0)
                images.append(RegisteredImage(image_id, int(values[7]), name_bytes.decode("utf-8"),
                                              np.array(values[:4]), np.array(values[4:7]), point_ids))
        with (directory / "points3D.bin").open("rb") as handle:
            for _ in range(unpack(handle, "Q")[0]):
                values = unpack(handle, "QdddBBBd")
                points[values[0]] = np.array(values[1:4])
                count = unpack(handle, "Q")[0]
                if len(handle.read(8 * count)) != 8 * count:
                    raise ValueError("Truncated tracks in points3D.bin")
    elif all((directory / f"{name}.txt").is_file() for name in names):
        for line in text_lines(directory / "cameras.txt"):
            if line:
                camera_id, model, width, height, *params = line.split()
                cameras[int(camera_id)] = Camera(model, int(width), int(height), np.array(params, dtype=np.float64))
        lines = iter(text_lines(directory / "images.txt"))
        for line in lines:
            if not line:
                continue
            fields = line.split(maxsplit=9)
            if len(fields) != 10:
                raise ValueError(f"Malformed COLMAP image header: {line}")
            try:
                observations = next(lines).split()
            except StopIteration as error:
                raise ValueError(f"Missing POINTS2D line for {fields[9]}") from error
            if len(observations) % 3:
                raise ValueError(f"Malformed observations for {fields[9]}")
            point_ids = frozenset(int(x) for x in observations[2::3] if int(x) >= 0)
            images.append(RegisteredImage(int(fields[0]), int(fields[8]), fields[9],
                                          np.array(fields[1:5], dtype=np.float64),
                                          np.array(fields[5:8], dtype=np.float64), point_ids))
        for line in text_lines(directory / "points3D.txt"):
            if line:
                fields = line.split()
                points[int(fields[0])] = np.array(fields[1:4], dtype=np.float64)
    else:
        raise ValueError(f"No complete cameras/images/points3D .bin or .txt model in {directory}")
    if len({image.image_id for image in images}) != len(images) or len({image.name for image in images}) != len(images):
        raise ValueError("COLMAP image IDs and names must be unique")
    for camera in cameras.values():
        expected = PARAMETER_COUNTS.get(camera.model)
        if expected is None or len(camera.params) != expected:
            raise ValueError(f"Unsupported or malformed camera model {camera.model}")
        if camera.model == "THIN_PRISM_FISHEYE":
            raise ValueError("THIN_PRISM_FISHEYE requires a pinhole export from COLMAP image_undistorter")
        if min(camera.width, camera.height) <= 0 or not np.isfinite(camera.params).all():
            raise ValueError("Invalid camera dimensions or parameters")
        if (np.diag(camera.intrinsic())[:2] <= 0).any():
            raise ValueError("Camera focal lengths must be positive")
    if any(image.camera_id not in cameras for image in images):
        raise ValueError("An image refers to a missing camera")
    points = {key: xyz for key, xyz in points.items() if np.isfinite(xyz).all()}
    return cameras, sorted(images, key=lambda image: image.image_id), points


def image_geometry(camera, height, width):
    scale = max(width / camera.width, height / camera.height)
    resized = (max(width, round(camera.width * scale)), max(height, round(camera.height * scale)))
    left, top = (resized[0] - width) // 2, (resized[1] - height) // 2
    intrinsic = camera.intrinsic()
    intrinsic[0] *= resized[0] / camera.width
    intrinsic[1] *= resized[1] / camera.height
    intrinsic[0, 2] -= left
    intrinsic[1, 2] -= top
    intrinsic[0] /= width
    intrinsic[1] /= height
    return intrinsic, resized, (left, top, left + width, top + height)


def find_mask(directory, image_name):
    """Match image-relative names, PNG masks, or COLMAP-style image.ext.png masks."""
    base = directory / image_name
    candidates = [base, base.with_name(base.name + ".png")]
    candidates.extend(base.with_suffix(extension) for extension in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    return next((path for path in candidates if path.is_file()), None)


def load_rgb(path, camera, height, width, mask_path=None):
    """Undistort to the same pinhole K, then resize/crop with calibrated intrinsics."""
    with Image.open(path) as source:
        rgb = np.array(source.convert("RGB"))
    if rgb.shape[:2] != (camera.height, camera.width):
        raise ValueError(f"Image dimensions disagree with COLMAP calibration: {path}")
    valid = np.ones(rgb.shape[:2], dtype=np.uint8) * 255
    foreground = None
    if mask_path is not None:
        with Image.open(mask_path) as source:
            if source.size != (camera.width, camera.height):
                raise ValueError(f"Mask dimensions disagree with the original image: {mask_path}")
            # Preserve 0/1 and palette-index masks as well as 0/255 grayscale.
            values = np.asarray(source)
            if values.ndim != 2:
                values = np.asarray(source.convert("L"))
            foreground = (values > 0).astype(np.uint8) * 255
    if camera.model not in ("PINHOLE", "SIMPLE_PINHOLE"):
        import cv2

        # COLMAP measures pixel centers at half integers, OpenCV at integers.
        intrinsic = camera.intrinsic()
        intrinsic[:2, 2] -= 0.5
        size = (camera.width, camera.height)
        offset = 3 if camera.model in SIMPLE_MODELS else 4
        distortion = camera.params[offset:]
        if "FISHEYE" in camera.model:
            coefficients = np.zeros(4)
            coefficients[:len(distortion)] = distortion
            map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
                intrinsic, coefficients, np.eye(3), intrinsic, size, cv2.CV_32FC1)
        elif camera.model == "FOV":
            yy, xx = np.indices(rgb.shape[:2], dtype=np.float64)
            x = (xx - intrinsic[0, 2]) / intrinsic[0, 0]
            y = (yy - intrinsic[1, 2]) / intrinsic[1, 1]
            radius = np.hypot(x, y)
            omega = float(distortion[0])
            factor = np.ones_like(radius)
            if abs(omega) > 1e-8:
                factor.fill(2 * np.tan(omega / 2) / omega)
                np.divide(np.arctan(2 * radius * np.tan(omega / 2)), omega * radius,
                          out=factor, where=radius > 1e-12)
            map_x = (intrinsic[0, 0] * x * factor + intrinsic[0, 2]).astype(np.float32)
            map_y = (intrinsic[1, 1] * y * factor + intrinsic[1, 2]).astype(np.float32)
        else:
            coefficients = np.zeros(8)
            coefficients[:len(distortion)] = distortion
            map_x, map_y = cv2.initUndistortRectifyMap(
                intrinsic, coefficients, None, intrinsic, size, cv2.CV_32FC1)
        rgb = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.remap(valid, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if foreground is not None:
            foreground = cv2.remap(foreground, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    intrinsic, resized, crop = image_geometry(camera, height, width)
    rgb = np.array(Image.fromarray(rgb).resize(resized, Image.Resampling.LANCZOS).crop(crop))
    # Require the whole interpolation footprint to be inside the source image.
    valid = np.array(Image.fromarray(valid).resize(resized, Image.Resampling.BILINEAR).crop(crop)) == 255
    if foreground is not None:
        foreground = np.array(Image.fromarray(foreground).resize(resized, Image.Resampling.NEAREST).crop(crop)) > 0
        valid &= foreground
    return rgb, intrinsic, valid


def estimate_bounds(images, points, poses, intrinsics, min_points, mask_loader=None):
    observed_depths = {}
    visible_ids = {}
    masked_images = set()
    counts_before_mask = {}
    for image in images:
        mask = None if mask_loader is None else mask_loader(image.image_id)
        if mask is not None:
            masked_images.add(image.image_id)
        ids = sorted(image.point_ids & points.keys())
        if not ids:
            observed_depths[image.image_id] = np.empty(0)
            visible_ids[image.image_id] = frozenset()
            counts_before_mask[image.image_id] = 0
            continue
        xyz = np.stack([points[key] for key in ids])
        pose = poses[image.image_id]
        camera_xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
        z = camera_xyz[:, 2]
        pixels = camera_xyz @ intrinsics[image.image_id].T
        uv = np.divide(pixels[:, :2], z[:, None], out=np.full_like(pixels[:, :2], np.nan), where=z[:, None] > 0)
        valid = np.isfinite(z) & (z > 0) & (uv >= 0).all(axis=1) & (uv < 1).all(axis=1)
        visible_ids[image.image_id] = frozenset(key for key, keep in zip(ids, valid) if keep)
        counts_before_mask[image.image_id] = int(valid.sum())
        if mask is not None:
            height, width = mask.shape
            indices = np.flatnonzero(valid)
            xy = np.floor(uv[indices] * [width, height]).astype(np.int64)
            valid[indices] &= mask[xy[:, 1], xy[:, 0]]
        observed_depths[image.image_id] = z[valid]
    nonempty = [depth for depth in observed_depths.values() if depth.size]
    if not nonempty:
        raise ValueError("No observed positive sparse-point depths inside the processed images")
    scene_depths = np.concatenate(nonempty)
    foreground_depths = [depth for key, depth in observed_depths.items() if key in masked_images and depth.size]
    if masked_images and not foreground_depths:
        raise ValueError("No observed foreground sparse points in the supplied masks; check mask alignment and foreground coverage")
    scene_foreground_depths = np.concatenate(foreground_depths) if foreground_depths else None
    bounds = {}
    for image in images:
        depth = observed_depths[image.image_id]
        fallback = len(depth) < min_points
        masked = image.image_id in masked_images
        fallback_depths = scene_foreground_depths if masked else scene_depths
        low, high = np.quantile(fallback_depths if fallback else depth, [0.01, 0.99])
        near, far = float(0.8 * low), float(1.2 * high)
        if not np.isfinite([near, far]).all() or not 0 < near < far:
            raise ValueError(f"Degenerate sparse depth bounds for {image.name}")
        bounds[image.image_id] = {"near": near, "far": far,
                                  "observed_points": len(depth),
                                  "observed_points_before_mask": counts_before_mask[image.image_id],
                                  "source": ("scene_foreground_sparse_fallback" if fallback else "view_foreground_sparse")
                                  if masked else ("scene_sparse_fallback" if fallback else "view_sparse")}
    return bounds, visible_ids


def select_jobs(images, points, poses, visible_ids, selected_names):
    by_name = {image.name: image for image in images}
    if selected_names:
        if len(set(selected_names)) != 3 or any(name not in by_name for name in selected_names):
            raise ValueError("--views must name three distinct registered COLMAP images")
        return [{"inputs": [by_name[name].image_id for name in selected_names], "save_positions": [0, 1, 2]}], []
    observers = defaultdict(list)
    for image in images:
        for point_id in visible_ids[image.image_id]:
            observers[point_id].append(image.image_id)
    centers = {image.image_id: np.linalg.inv(poses[image.image_id])[:3, 3] for image in images}
    jobs, skipped = [], []
    for image in images:
        reference = image.image_id
        counts = Counter(other for point_id in visible_ids[reference] for other in observers[point_id] if other != reference)
        candidates = []
        for other, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:20]:
            if np.linalg.norm(centers[reference] - centers[other]) <= 1e-12:
                continue
            shared = sorted(visible_ids[reference] & visible_ids[other])
            # Deterministic sampling bounds the cost of scoring a strong overlap.
            selected = np.linspace(0, len(shared) - 1, min(len(shared), 512), dtype=int)
            xyz = np.stack([points[shared[i]] for i in selected])
            left, right = xyz - centers[reference], xyz - centers[other]
            denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
            cosine = np.divide((left * right).sum(axis=1), denominator,
                               out=np.ones_like(denominator), where=denominator > 0)
            angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            sigma = np.where(angle < 5, 1.5, 10)
            score = len(shared) * float(np.exp(-0.5 * ((angle - 5) / sigma) ** 2).mean())
            candidates.append((score, other))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        if len(candidates) < 2:
            skipped.append({"image_id": reference, "name": image.name, "reason": "fewer than two covisible cameras with a nonzero baseline"})
            continue
        jobs.append({"inputs": [reference, candidates[0][1], candidates[1][1]], "save_positions": [0]})
    if not jobs:
        raise ValueError("No three-view groups found; check sparse observations or supply --views")
    return jobs, skipped
