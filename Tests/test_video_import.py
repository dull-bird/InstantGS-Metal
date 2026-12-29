# Copyright 2026 InstantGS-Metal Contributors
# Licensed under the Apache License, Version 2.0
"""Geometry checks without a model download or Apple hardware."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from scripts.video_to_3dgs import train, write_scene


class ReconstructionTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        # Two cameras looking in the same direction with a baseline of 0.5.
        ext = np.repeat(np.eye(4)[None], 2, axis=0)
        ext[:, :3, :3] = Rotation.from_euler("y", 37, degrees=True).as_matrix()
        ext[:, :3, 3] = [[2, 1, 1], [1.5, 1, 1]]
        rgb = np.zeros((2, 100, 100, 3), dtype=np.uint8)
        rgb[:, :, :, 0] = np.arange(100)
        rgb[:, :, :, 1] = np.arange(100)[:, None]
        self.pred = SimpleNamespace(
            depth=np.full((2, 100, 100), 2.0), processed_images=rgb, conf=None,
            intrinsics=np.repeat(np.array([[[80, 0, 46], [0, 75, 47], [0, 0, 1]]]), 2, axis=0),
            extrinsics=ext,
        )

    def test_geometry(self):
        report = write_scene(self.pred, self.root, 20000)
        self.assertEqual(report["seeds"], 20000)
        folder = self.root / "sparse/0"
        cams = (folder / "cameras.txt").read_text().splitlines()
        self.assertEqual(cams[0].split()[-2:], ["46.5", "47.5"])
        poses = (folder / "images.txt").read_text().splitlines()
        self.assertEqual(len(poses), 4)
        self.assertEqual(poses[1], "")
        np.testing.assert_allclose(np.fromstring(poses[2].split("0002.png")[0], sep=" ")[1:8],
                                   [1, 0, 0, 0, -1, 0, 0], atol=1e-8)
        points = np.loadtxt(folder / "points3D.txt")
        np.testing.assert_allclose(points[[4746, 14746], 1:7], [[0, 0, 4, 46, 47, 0],
                                                              [1, 0, 4, 46, 47, 0]], atol=1e-8)

    def test_detail_does_not_move_points(self):
        frames = [self.root / f"{i}.png" for i in range(2)]
        for f in frames:
            Image.new("RGB", (204, 200), (13, 27, 51)).save(f)
        report = write_scene(self.pred, self.root, 20000, frames)
        self.assertEqual((report["width"], report["height"]), (204, 200))
        folder = self.root / "sparse/0"
        intrinsics = (folder / "cameras.txt").read_text().splitlines()[0].split()[4:]
        np.testing.assert_allclose(np.array(intrinsics, float), [163.2, 150, 94.86, 95])
        np.testing.assert_allclose(np.loadtxt(folder / "points3D.txt")[4746, 1:4], [0, 0, 4], atol=1e-12)
        with Image.open(self.root / "images/0001.png") as image:
            self.assertEqual(image.getpixel((203, 199)), (13, 27, 51))

    def test_no_parallax(self):
        self.pred.extrinsics[1] = self.pred.extrinsics[0]
        with self.assertRaisesRegex(ValueError, "baseline"):
            write_scene(self.pred, self.root, 20000)

    def test_reject_invalid_depth(self):
        self.pred.depth[0] = np.nan
        with self.assertRaisesRegex(ValueError, "usable depth"):
            write_scene(self.pred, self.root, 20000)

    def test_quality_presets(self):
        for steps, preset, capacity, no_bbox in [(100, "fast", "20224", True),
                                                 (800, "fast", "300000", False),
                                                 (1600, "quality", "500000", False)]:
            for name in ("preview.png", "model.ply"):
                (self.root / name).write_bytes(b"test")
            count = 20000 if steps == 100 else 24000
            (self.root / "metrics.json").write_text(json.dumps(
                {"train_iterations": steps, "final_gaussian_count": count}))
            with patch("scripts.video_to_3dgs.subprocess.run") as run:
                train(self.root / "cli", self.root, steps, 20000, detail=steps > 100)
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("--preset") + 1], preset)
                self.assertEqual(command[command.index("--max-gaussians") + 1], capacity)
                self.assertEqual("--no-sample-bbox-faces" in command, no_bbox)

    def test_density_window(self):
        with self.assertRaisesRegex(ValueError, "fixed-density"):
            train(None, self.root, 120, 20000)


if __name__ == "__main__":
    unittest.main()
