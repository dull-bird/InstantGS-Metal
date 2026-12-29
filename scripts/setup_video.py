#!/usr/bin/env python3
# Copyright 2026 InstantGS-Metal Contributors
# Licensed under the Apache License, Version 2.0
"""Install optional video dependencies per user, outside the repository."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path.home() / "Library/Application Support/InstantGS-Metal/Video"
SOURCE = "https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/tar.gz/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
MODEL = "https://huggingface.co/depth-anything/DA3-SMALL/resolve/e08cab65ca0ec38e7826075418411ab90cab4da3/"


def fetch(url, path, digest):
    def valid(file):
        return file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == digest

    if valid(path):
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "download"
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                        "--proto", "=https", "--retry", "2", "--connect-timeout", "15",
                        "--max-time", "600", "-o", str(temp), url], check=True)
        if not valid(temp):
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        temp.replace(path)


def main():
    for tool in ("uv", "ffmpeg", "ffprobe", "curl"):
        if not shutil.which(tool):
            raise SystemExit(f"Missing {tool}. Install uv and FFmpeg before setup.")
    ROOT.mkdir(parents=True, exist_ok=True)
    marker = ROOT / "ready-v1"
    marker.unlink(missing_ok=True)
    env = ROOT / "venv"
    if not (env / "bin/python").exists():
        subprocess.run(["uv", "venv", "--python", "3.12", str(env)], check=True)
    subprocess.run([
        "uv", "pip", "install", "--python", str(env / "bin/python"), "--no-build",
        "--no-config", "--index-url", "https://pypi.org/simple",
        "torch==2.9.1", "torchvision==0.24.1", "numpy==1.26.4", "scipy==1.17.1",
        "pillow==13.0.0", "safetensors==0.8.0", "addict==2.4.0", "omegaconf==2.4.0",
        "einops==0.8.2", "imageio==2.39.0", "opencv-python-headless==4.11.0.86", "tqdm==4.70.2"
    ], check=True)
    archive = ROOT / "da3.tar.gz"
    fetch(SOURCE, archive, "98aa2dd53ab44b96cef5190ae4841c6ae51797d099b784e08e12a1a55bd3a69b")
    with tarfile.open(archive) as package:
        for entry in package:
            parts = Path(entry.name).parts
            if not entry.isfile() or ".." in parts or len(parts) < 4 or parts[1:3] != ("src", "depth_anything_3"):
                continue
            if parts[3] not in {"model", "cfg.py", "specs.py", "configs", "utils"}:
                continue
            if parts[3] == "configs" and parts[-1] != "da3-small.yaml":
                continue
            if parts[3] == "utils" and parts[4] in {"export", "pose_align.py", "model_loading.py"}:
                continue
            target = ROOT.joinpath("da3", *parts[2:])
            if target.suffix in {".py", ".yaml"}:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(package.extractfile(entry).read())
    weights = ROOT / "da3-small"
    weights.mkdir(exist_ok=True)
    fetch(MODEL + "config.json", weights / "config.json",
          "a486e29e82b7ab4a7d4cefc1ea4526cfe2ae438a572c8ca98917cfbcde7447d2")
    fetch(MODEL + "model.safetensors", weights / "model.safetensors",
          "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf")
    marker.touch()
    print("Video import is ready.")


if __name__ == "__main__":
    main()
