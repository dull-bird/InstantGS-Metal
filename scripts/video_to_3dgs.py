#!/usr/bin/env python3
# Copyright 2026 InstantGS-Metal Contributors
# Licensed under the Apache License, Version 2.0
"""Convert a local video to a dense COLMAP-style scene and a Metal-trained PLY."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def sample(video, folder, count):
    folder.mkdir()
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_entries",
        "format=duration", "-of", "csv=p=0", str(video)
    ]))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Video needs a finite, positive duration")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", str(video),
        "-map", "0:v:0", "-vf", f"fps={count / duration:.12g},scale=1024:1024:force_original_aspect_ratio=decrease",
        "-frames:v", str(count), str(folder / "%04d.png")
    ], check=True)
    paths = sorted(folder.glob("*.png"))
    if len(paths) != count:
        raise ValueError(f"Expected {count} samples, got {len(paths)}")
    return paths


def predict(paths, model_dir, device, resolution):
    # Require a local snapshot. Never resolve a model name over the network.
    for name in ("config.json", "model.safetensors"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    digest = hashlib.sha256((model_dir / "model.safetensors").read_bytes()).hexdigest()
    if digest != "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf":
        raise ValueError("Expected the verified DA3-Small checkpoint. Run video setup again.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from depth_anything_3 import cfg
    from depth_anything_3.utils.io.input_processor import InputProcessor
    from depth_anything_3.utils.io.output_processor import OutputProcessor
    from safetensors.torch import load_file

    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS unavailable. Use --device cpu for an explicit CPU test.")
    # Use the installed architecture, never dynamic object paths from user inputs.
    config = Path(cfg.__file__).parent / "configs" / "da3-small.yaml"
    model = cfg.create_object(cfg.load_config(str(config)))
    weights = load_file(str(model_dir / "model.safetensors"), device="cpu")
    state = {k.removeprefix("model."): v for k, v in weights.items()}
    # DA3-Small omits six auxiliary ray projections. The camera decoder path
    # discards ray predictions. Require every depth and camera tensor.
    unused = {f"head.scratch.output_conv2_aux.{i}.2.{part}"
              for i in (1, 2, 3) for part in ("weight", "bias")}
    missing, extra = model.load_state_dict(state, strict=False)
    if extra or set(missing) - unused:
        raise ValueError("Incompatible DA3-Small checkpoint")
    del state
    del weights
    model.eval().to(torch.device(device))
    inputs, _, _ = InputProcessor()([str(p) for p in paths], process_res=resolution)
    with torch.inference_mode():
        raw = model(inputs.unsqueeze(0).to(device), use_ray_pose=False)
        output = OutputProcessor()(raw)
    image = inputs.permute(0, 2, 3, 1).numpy()
    image = image * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
    output.processed_images = np.rint(image.clip(0, 1) * 255).astype(np.uint8)
    if device == "mps":
        torch.mps.synchronize()
    return output


def write_scene(pred, scene, budget, detail_frames=None):
    """Write PINHOLE cameras, WXYZ world-to-camera poses and colored depth samples."""
    depth = np.array(pred.depth, dtype=np.float64, copy=True)
    rgb = np.asarray(pred.processed_images)
    k = np.asarray(pred.intrinsics, dtype=np.float64)
    ext = np.asarray(pred.extrinsics, dtype=np.float64)
    if depth.ndim != 3 or depth.shape[0] < 2:
        raise ValueError("Expected at least two depth maps")
    n, h, w = depth.shape
    if rgb.shape != (n, h, w, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected processed uint8 RGB images aligned with depth")
    if k.shape != (n, 3, 3) or ext.shape not in ((n, 3, 4), (n, 4, 4)):
        raise ValueError("Missing or invalid camera matrices")
    if not np.isfinite(k).all() or not np.isfinite(ext).all() or (k[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Invalid camera parameters")
    rot = ext[:, :3, :3]
    if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=0.01) or (np.linalg.det(rot) <= 0).any():
        raise ValueError("Invalid camera rotation")
    rotation = Rotation.from_matrix(rot)
    rot = rotation.as_matrix()

    valid = np.isfinite(depth) & (depth > 0)
    if pred.conf is not None:
        conf = np.asarray(pred.conf)
        if conf.shape != depth.shape:
            raise ValueError("Confidence and depth dimensions differ")
        valid &= np.isfinite(conf)
        for i in range(n):
            if valid[i].any():
                valid[i] &= conf[i] >= np.quantile(conf[i][valid[i]], 0.35)
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("A frame has no usable depth")
    # Relative reconstruction scale is arbitrary. Scale translation and depth
    # together to keep most samples beyond the engine's near clipping plane.
    scale = 4.0 / np.median(depth[valid])
    translation = ext[:, :3, 3] * scale
    # Use camera zero as the viewer's world frame. This is a rigid change
    # of basis shared by every camera and seed, including the translation.
    rot = rot @ rot[0].T
    translation = translation - rot @ translation[0]
    quat = np.roll(Rotation.from_matrix(rot).as_quat(), 1, axis=1)
    centers = -np.einsum("nji,nj->ni", rot, translation)
    if np.max(np.linalg.norm(centers - centers[0], axis=1)) < 1e-4:
        raise ValueError("No usable camera baseline. Record a moving camera.")
    depth *= scale
    valid &= (depth > 0.3) & (depth < 2000)
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("A frame is outside the clipping range")
    # DA3 resizes the whole frame. Only the photometric targets change
    # resolution. Depth, seed colors and unprojection keep their own grid.
    tw, th = w, h
    if detail_frames is not None:
        if len(detail_frames) != n:
            raise ValueError("Expected one detail image per camera")
        with Image.open(detail_frames[0]) as source:
            tw, th = source.size
    sparse = scene / "sparse" / "0"
    sparse.mkdir(parents=True)
    images = scene / "images"
    images.mkdir()
    rng = np.random.default_rng(42)
    cameras, poses, cloud = [], [], []
    for i in range(n):
        name = f"{i + 1:04d}.png"
        if detail_frames is None:
            Image.fromarray(rgb[i]).save(images / name, compress_level=1)
        else:
            with Image.open(detail_frames[i]) as source:
                target = source.convert("RGB")
                if target.size != (tw, th):
                    target = target.resize((tw, th), Image.Resampling.LANCZOS)
                target.save(images / name, compress_level=1)
        fx, fy = k[i, 0, 0], k[i, 1, 1]
        cx, cy = k[i, :2, 2]
        # The Metal loader subtracts 0.5 from COLMAP's corner-based principal point.
        sx, sy = tw / w, th / h
        cameras.append(f"{i+1} PINHOLE {tw} {th} {fx*sx} {fy*sy} {(cx+0.5)*sx} {(cy+0.5)*sy}\n")
        fields = " ".join(f"{v:.12g}" for v in [*quat[i], *translation[i]])
        poses.append(f"{i+1} {fields} {i+1} {name}\n\n")
        idx = np.flatnonzero(valid[i])
        if len(idx) > budget // n:
            idx = rng.choice(idx, budget // n, replace=False)
        y, x = np.divmod(idx, w)
        z = depth[i, y, x]
        xyz = np.column_stack(((x - cx) * z / fx, (y - cy) * z / fy, z))
        world = (xyz - translation[i]) @ rot[i]
        cloud.append(np.column_stack((world, rgb[i, y, x])))
    cloud = np.vstack(cloud)
    if len(cloud) == 0:
        raise ValueError("No valid depth samples generated")
    (sparse / "cameras.txt").write_text("".join(cameras))
    (sparse / "images.txt").write_text("".join(poses))
    # No feature tracks are inferred. This is the engine's text input subset.
    np.savetxt(sparse / "points3D.txt", np.column_stack((np.arange(1, len(cloud)+1), cloud)),
               fmt="%d %.9g %.9g %.9g %d %d %d 0")
    return {"width": tw, "height": th, "frames": n, "seeds": len(cloud),
            "first_fov_y": math.degrees(2 * math.atan(h / (2 * k[0, 1, 1])))}


def peak_mib(who):
    peak = resource.getrusage(who).ru_maxrss
    return round(peak / (1024**2 if sys.platform == "darwin" else 1024), 2)


def train(cli, out, steps, seeds, detail=False):
    # At 80..100 steps the fixed-density schedule keeps the exact seed count.
    if detail and steps not in (800, 1600):
        raise ValueError("Use 800 or 1600 steps for higher resolution")
    if not detail and not 80 <= steps <= 100:
        raise ValueError("Use 80 to 100 steps for fixed-density training")
    capacity = ((seeds + 255) // 256) * 256
    if detail:
        capacity = 500000 if steps == 1600 else 300000
    cmd = [str(cli), "--scene", str(out / "scene"), "--output", str(out),
           "--preset", "quality" if steps == 1600 else "fast", "--backend", "butterfly", "--iterations", str(steps),
           "--max-gaussians", str(capacity),
           "--export-ply", str(out / "model.ply"), "--render-holdout", str(out / "preview.png"),
           "--metrics-json", str(out / "metrics.json")]
    if not detail:
        cmd.append("--no-sample-bbox-faces")
    with (out / "metal.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=cli.parent)
    metrics = json.loads((out / "metrics.json").read_text())
    count = metrics["final_gaussian_count"]
    if metrics["train_iterations"] != steps or not 0 < count <= capacity or (not detail and count != seeds):
        raise RuntimeError("Unexpected iteration or Gaussian count. Inspect metal.log")
    if not all((out / f).stat().st_size for f in ("preview.png", "model.ply")):
        raise RuntimeError("Missing preview or model")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True, help="Local DA3-Small snapshot")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--resolution", type=int, default=504)
    parser.add_argument("--points", type=int, default=100000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--steps", type=int)
    mode.add_argument("--detail", action="store_true", help="Train 800 steps with higher-resolution RGB and densification")
    mode.add_argument("--quality", action="store_true", help="Train 1600 steps with official Quality schedule")
    parser.add_argument("--cli", type=Path, default=Path(__file__).resolve().parents[1] / "build/instantgs-metal")
    parser.add_argument("--prepared-frames", action="store_true", help="Read numbered PNG frames from a directory")
    parser.add_argument("--scene-only", action="store_true")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 1600 if args.quality else (800 if args.detail else 100)
    high_resolution = args.detail or args.quality
    if not (2 <= args.frames <= 64 and 1000 <= args.points <= 300000 and (high_resolution or 80 <= args.steps <= 100)):
        parser.error("Use 2..64 frames, 1000..300000 points and 80..100 steps")
    if not 224 <= args.resolution <= 1024 or args.resolution % 14:
        parser.error("Use a multiple of 14 from 224 to 1024")
    if args.device == "mps" and args.frames * args.resolution**2 > 12 * 504**2:
        parser.error("Reduce resolution or frame count to keep MPS attention memory bounded")
    valid_input = args.video.is_dir() if args.prepared_frames else args.video.is_file()
    if not valid_input or not args.model.is_dir() or (not args.scene_only and not args.cli.is_file()):
        parser.error("Check the video, model directory and built CLI")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print("Sampling video", flush=True)
    start = time.perf_counter()
    if args.prepared_frames:
        paths = [args.video / f"{i+1:04d}.png" for i in range(args.frames)]
        if not all(path.is_file() for path in paths):
            parser.error("Expected sequential PNG frames starting at 0001.png")
        with Image.open(paths[0]) as first:
            size = first.size
        for path in paths[1:]:
            with Image.open(path) as img:
                if abs((img.width / img.height) / (size[0] / size[1]) - 1) > .01:
                    parser.error("Expected consistent frame aspect ratios")
    else:
        paths = sample(args.video.resolve(), out / "frames", args.frames)
    sampled = time.perf_counter()
    print("Estimating cameras and depth", flush=True)
    pred = predict(paths, args.model.resolve(), args.device, args.resolution)
    inferred = time.perf_counter()
    if len(pred.depth) != len(paths):
        raise ValueError("Model output and input frame counts differ")
    print("Building the point cloud", flush=True)
    report = write_scene(pred, out / "scene", args.points, paths if high_resolution else None)
    prepared = time.perf_counter()
    report.update(device=args.device, ffmpeg_s=None if args.prepared_frames else sampled-start, model_load_and_inference_s=inferred-sampled,
                  scene_write_s=prepared-inferred, python_peak_rss_mib=peak_mib(resource.RUSAGE_SELF))
    if not args.scene_only:
        print("Training on Metal", flush=True)
        metrics = train(args.cli.resolve(), out, args.steps, report["seeds"], high_resolution)
        report.update(final_gaussians=metrics["final_gaussian_count"], detail=high_resolution,
                      cli_wall_s=time.perf_counter()-prepared, train_s=metrics["train_seconds"],
                      steps=metrics["train_iterations"], metal_device=metrics["device"],
                      preview="training view 0")
    report.update(total_s=time.perf_counter()-start, largest_child_peak_rss_mib=peak_mib(resource.RUSAGE_CHILDREN))
    result = json.dumps(report, indent=2, allow_nan=False)
    (out / "timings.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
