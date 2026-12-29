# Choose a reconstruction path

**For a short video on a Mac**, choose Import Video. The app samples RGB frames and uses [DA3-Small](https://huggingface.co/depth-anything/DA3-SMALL) to predict camera intrinsics, poses and depth together. It writes the text subset of the COLMAP format used by InstantGS, without running COLMAP or a feature matcher. No 2D feature tracks or bundle adjustment are produced.

**For a larger collection with weak overlap or repeated structures**, consider [GLUEMAP](https://github.com/colmap/gluemap) from ETH Zürich. It combines local neural reconstruction with global alignment and bundle adjustment. The [paper, Table 3](https://arxiv.org/html/2605.26103v1) reports CO3Dv2 pose AUC at 30° of 90.4 for GLUEMAP, 90.7 for π³ with bundle adjustment and 56.4 for the SIFT baseline, averaged across 10, 20 and 40 images. These are published pose scores. They say nothing about Metal training time or splat quality.

The [official installation guide](https://github.com/colmap/gluemap/blob/main/INSTALL.md) requires CUDA at runtime. Use a separate compatible system to generate the reconstruction. In the Mac viewer choose **Open → Import GLUEMAP Result…**. Select the folder containing `cameras`, `images` and `points3D` files (all binary or all text), then the original image directory. Use undistorted pinhole inputs with matching filenames. The viewer reads both locations through temporary links and leaves the originals in place. This import path was checked with a compatible binary reconstruction. GLUEMAP inference has not been tested on this Mac.

**For an iPhone with LiDAR**, the app uses ARKit camera poses and scene depth. A physical iPhone test is still pending.

## Other models reviewed in December 2026

- [Oxford and Meta’s VGGT-Ω](https://github.com/facebookresearch/vggt-omega) can estimate cameras and depth from images. Its checkpoints require access approval. For comparisons see the authors’ [reproduction notes](https://github.com/facebookresearch/vggt-omega/blob/main/reproduction.md).
- [MapAnything](https://github.com/facebookresearch/map-anything) supports mixed geometry inputs. Its [Apache checkpoint](https://huggingface.co/facebook/map-anything-apache) has its own terms. Check the exact variant before use.
- [WorldMirror 3 and Delta3R](https://github.com/Wang-pengfei/WorldMirror-3) address unordered views and streaming video respectively. The project page still described a planned release at the time of review.

These are research references. Only DA3-Small is integrated for local video inference.

## Local video setup

Install [uv](https://docs.astral.sh/uv/), open the Mac app and choose Video or Photos. The app uses AVFoundation for movies and ImageIO for stills. Use two or more overlapping views of a static subject. Keep the orientation and aspect ratio consistent. The file picker and drag and drop use the same selection rules. The [installer](../scripts/setup_video.py) downloads a Python 3.12 environment, a pinned [Depth Anything 3 source archive](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4), and the 137 MB DA3-Small checkpoint. It checks SHA-256 for the source archive, model config and weights. Downloads are stored in your user Library under `Application Support/InstantGS-Metal/Video`. The DA3-Small model card lists Apache 2.0. Other weights and dependencies have independent terms. No weights ship with InstantGS.

Use a steady shot of a static subject with visible texture. Walk around it and avoid zooms, cuts and pure camera rotation. After setup the video runs locally. Select **Show in Finder** to see the PLY, first-view PNG, timings and intermediate scene in `Movies/InstantGS`. Keep `timings.json` next to `model.ply` to restore the initial camera. Delete the output folder when you no longer need the source frames and model.

### Command line

Install [FFmpeg](https://ffmpeg.org/) for command-line video decoding. The default is Quick. Append `--detail` for 800 steps or `--quality` for 1,600 steps (official InstantGS Quality schedule). Both modes train on the larger sampled RGB frames with rescaled camera intrinsics and allow the Gaussian pool to grow. Depth estimation stays on the smaller image grid. To use prepared PNGs, replace the video argument with the directory and add `--prepared-frames --frames 12` for files numbered from `0001.png` to `0012.png`. Prepared-frame timings exclude decoding.

```sh
python3 scripts/setup_video.py
runtime="$HOME/Library/Application Support/InstantGS-Metal/Video"
PYTHONPATH="$runtime/da3" "$runtime/venv/bin/python" scripts/video_to_3dgs.py \
  clip.mp4 --model "$runtime/da3-small" --output output_instantgs/first-run
```

Choose a new output directory for each run. Use `--scene-only` to stop after reconstruction. For lower memory use, try `--frames 8 --resolution 392`. The app estimates depth from up to 12 frames with a 504-pixel target long edge. The MPS guard limits the product of frame count and squared resolution. A 12-frame, 700-pixel trial was stopped near 30 GB of process footprint on a 32 GB Mac. Long or detailed scenes need a different sampling strategy.

The [converter](../scripts/video_to_3dgs.py) discards low-confidence depth samples and uses a fixed random seed to sample points from each view. It transforms camera translations and points into the same relative scale and uses the first camera as the world frame. The exported coordinates are not metric. Fixed-density Quick mode (`80–100` steps) passes `--no-sample-bbox-faces` and keeps the exact seeded point count without densification.

### What the timings mean

The [M6 measurements](../benchmarks/video_m6.csv) use three separate process launches after setup and warm-up. The five-second input was encoded from the first 60 Truck images at 12 fps. No input poses, calibration or points went into DA3. All 12 sampled frames were used for reconstruction and training. The PNG is a training view, so no held-out PSNR or SSIM is reported. These timings do not predict arbitrary phone footage.

- `model_s` includes PyTorch import, model loading, preprocessing, MPS inference and transfer of predictions to the CPU.
- `scene_s` includes unprojection, point sampling and image and text output.
- `cli_s` includes the nested `train_s`, scene loading, preview, offscreen renders and PLY export. Do not add training twice.
- `process_s` includes Python startup and shutdown, measured with macOS `/usr/bin/time -l`. `peak_footprint_bytes` is the process footprint from that tool. It is neither dedicated GPU memory nor a simultaneous sum of all child processes.

### Where the time goes on M6

These are separate profiling runs with the same 12 Truck frames as the video test, at 504×280. Each row gives three measurements in seconds. The frontend and training profiles were collected independently. Use the process measurements above for end-to-end latency.

| Stage | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Checkpoint hash | 0.0566 | 0.0456 | 0.0466 |
| Torch, DA3 and related imports | 1.2010 | 0.6196 | 0.5893 |
| Construct model and load weights on MPS | 0.1632 | 0.1340 | 0.1561 |
| Preprocess inputs | 0.0650 | 0.0522 | 0.0664 |
| DA3 forward pass, including input transfer | 1.9911 | 1.6035 | 1.5244 |
| Process outputs | 0.0238 | 0.0258 | 0.0354 |
| Metal training timer, 100 steps | 0.675038 | 0.674362 | 0.673673 |
| GPU time within those 100 steps | 0.669208 | 0.669396 | 0.668817 |

The [video script](../scripts/video_to_3dgs.py) starts a fresh process for each import. Frontend profiling used a wall clock with MPS synchronization around the model stages, including the first forward pass. Import time excludes Python startup and top-level imports. The training profile used the fast preset, butterfly backend, 99,996 seeds and black background. A temporary instrumented build summed Metal command buffer end minus start timestamps over the seven batches in [train_steps](../Core/InstantGSEngine.mm). The training timer includes those batches. Their duration does not measure GPU occupancy.

The viewer can render a trained scene with a forward pass. Training also computes losses and gradients and updates Gaussian parameters. Compare hardware with the same inputs, resolution, point count, step schedule, quality target and timing boundaries. No paired CUDA measurement was made here.

## iPhone signing checklist

1. On a Mac with Xcode and XcodeGen, run `make ios` in the repository root, then `cd Apps/iOSApp && xcodegen generate && open InstantGSiOS.xcodeproj`.
2. Select the InstantGSiOS target, choose a development team and a unique bundle identifier under Signing & Capabilities, and enable automatic signing. Save persistent project settings locally before regenerating.
3. Connect and trust the iPhone, enable Developer Mode, select the physical device and run. Allow camera access. Use a LiDAR-equipped iPhone for depth seeding.
4. Capture several overlapping views, finish capture, train and inspect the model. Verify gestures, export and sharing before measuring device performance. An unsigned generic build only checks compilation, linking and packaging.
