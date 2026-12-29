# InstantGS-Metal

[简体中文](README_CN.md) · [M6 measurements](benchmarks/m6.csv) · [Apache 2.0](LICENSE)

Turn a video or overlapping photos into a 3D Gaussian scene on Apple Silicon. Orbit around the result, compare models and export PLY or SPLAT. The native C++20 and Metal 3.1 engine faithfully ports the core training algorithms of official [InstantGS](https://github.com/jonggul2/InstantGS) (Apache-2.0, [paper](https://arxiv.org/abs/2612.29510)).

**[Download for Mac · Apple Silicon](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/InstantGS-Metal-3.8.0-beta.1-arm64.zip)** · [Beta notes and checksums](https://github.com/dull-bird/InstantGS-Metal/releases/tag/v3.8.0-beta.1)

macOS 14 or later. This beta is ad hoc signed and has no Apple notarization. Gatekeeper may block it, and `v3.8.0-beta.1` predates the faithful InstantGS port on `main`. Build from source below to run the latest engine.

## Real scenes from photographs

InstantGS-Metal trained and rendered these previews on an Apple M6 using the **pre-port `v3.8.0-beta.1` (`981b514`) engine** (3,500 steps). See the [faithful-port ETH3D evaluation below](#faithful-instantgs-port-eth3d-results-apple-m6) for measured improvements on `main`. Courtyard and Kicker follow smooth camera paths. Terrace cycles through four training views because the earlier build showed ghosting on interpolated views. Click a preview to enlarge it.

| Courtyard | Kicker | Terrace |
| :---: | :---: | :---: |
| [![Moving past deck chairs in a brick courtyard](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/courtyard.webp)](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/courtyard.webp) | [![Moving around a round table and bookshelves](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/kicker.webp)](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/kicker.webp) | [![Four views of the terrace, windows and lawn](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/terrace.webp)](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/terrace.webp) |
| 38 photos · **53.05 s** | 31 photos · **48.71 s** | 23 photos · **51.76 s** |

All photos were used for training with ETH3D’s camera poses and sparse points. Times cover training only, excluding loading and rendering. These previews have no held-out test split.

[ETH3D](https://www.eth3d.net/datasets) · T. Schöps et al., CVPR 2017. The three reconstructed animations are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [training settings and credits](https://github.com/dull-bird/InstantGS-Metal/releases/tag/eth3d-gallery-1).

Videos by the dataset authors, separate from our renders · [DL3DV-10K highlights](https://dl3dv-10k.github.io/DL3DV-10K/assets/img/teaser1080-2x.mp4) · [Mip-NeRF 360 garden](https://jonbarron.info/mipnerf360/img/gardenvase_720.mp4)

## Synthetic scenes

[![A pool house during Metal training and a full orbit, with a running training timer](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/villa.gif)](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/villa.mp4)

[Watch training and a 360° orbit · MP4](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/villa.mp4) · The training clock shows actual accumulated Metal training time on M6. This separate demonstration uses 96 synthetic images with known camera poses and 100,800 colored surface samples. The first four seconds are a timelapse.

[![Input frames beside a 3,500-step reconstruction, with total and training time](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/reconstruction.gif)](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/reconstruction.mp4)

[Watch the comparison · MP4](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/reconstruction.mp4) · [Download the input clip](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/lighthouse-input.mp4)

The left side shows the 12 original frames. The right shows the exported model from interpolated viewpoints. The Quality run on M6 took **64.56 s** from frame extraction through export, including **60.81 s** for 3,500 Metal steps at 1024×640. DA3-Small estimated cameras and depth from RGB alone. Fine edges still show artifacts. This single command-line run excludes setup and Python startup. The app uses a different frame decoder. Both demos use original synthetic scenes.

**macOS 14+ on Apple Silicon** — The CLI and Metal pipelines were tested on an Apple M6. The viewer requests 120 Hz on supported displays. Actual presentation rate depends on the scene and display.

**iOS 17+** — The [app sources and XcodeGen configuration](Apps/iOSApp) are included. The framework, Swift type check and unsigned Release app build passed for generic iOS devices. Signing, capture and performance on a physical iPhone remain unverified.

## Open your first scene

Unzip the download and move InstantGSViewer to Applications. Choose **Try Lighthouse Offline** to train the bundled example with no downloads. To build the viewer from source instead, use Xcode with the Metal toolchain and run `make && open build/InstantGSViewer.app` in the repository root. The source checkout excludes the sample and release artwork.

| Input | How to open it |
| --- | --- |
| Short video | Drop a QuickTime-compatible clip or choose **Video…**. AVFoundation samples 12 frames. |
| Photos | Choose **Photos…** or drag two or more JPEG, HEIC, PNG or TIFF files with similar aspect ratios. |
| Photo folder | Choose **Folder…**. The app samples up to 12 photos in natural filename order from the top level. |
| Reconstructed scene | Drop the scene folder or use **Open → Import GLUEMAP Result…** for two separate folders. |
| Gaussian PLY | Drop the model, use **Open PLY…** or choose the app in Finder’s Open With menu. |

1. **Choose quality.** Quick runs 100 fixed-density steps (`--no-sample-bbox-faces`), Detail runs 800, Default CLI runs 1,000, and Quality runs 1,600 (official InstantGS schedule). Photo and video reconstruction require [uv](https://docs.astral.sh/uv/). First use downloads Python packages, DA3 code and the [137 MB DA3-Small weights](https://huggingface.co/depth-anything/DA3-SMALL). The app processes images locally. Only the command-line video decoder needs FFmpeg.
2. **Inspect the result.** The model opens from the first camera pose. Drag to orbit, right-drag to pan and scroll to zoom. Choose **Show in Finder** for the model, preview and timings in `Movies/InstantGS`.
3. **Already have camera poses?** Use **Open Scene…** for a scene with `images/` and `sparse/0/`, then choose **Train**. For separate model and photo directories choose **Open → Import GLUEMAP Result…**. [ETH Zürich’s GLUEMAP](https://github.com/colmap/gluemap) requires CUDA for reconstruction. The Mac app imports its output.

**M6 video test.** A five-second clip encoded from the first 60 Truck photos supplied only RGB. We sampled 12 frames at 504×280, seeded 99,996 colored points and trained for 100 steps. Across three separate launches after warm-up, median Metal training took **0.681 s** and median process time including Python startup and export was **4.01 s**. First use can take longer. Every view contributed to training. The preview is an input view. [Stage timings](benchmarks/video_m6.csv) · [Reconstruction options and iPhone signing](docs/Reconstruction.md)

**GPU timing.** In a separate profile of the same Truck frames, 100 steps took 0.674 s with a median of 0.669 s in Metal command buffers. Video reconstruction also spends time on DA3 inference (1.604 s) and Python imports (0.620 s). [Timing method and limitations](docs/Reconstruction.md)

## Faithful InstantGS port summary

Core training algorithms on `main` are faithfully ported from official [InstantGS](https://github.com/jonggul2/InstantGS) (Apache-2.0, see [NOTICE](NOTICE)). The table below explicitly separates 1:1 ported algorithms from Metal-specific adaptations.

### Training pipeline (official InstantGS → Metal 3.1)

| Algorithm / module | Faithful InstantGS behavior | Metal 3.1 adaptation | Source |
| --- | --- | --- | --- |
| Initialization & storage | Keep all finite SfM points (`opacity = 0.2`), add 6-face bbox grid (`6×16×16 = 1,536`, `opacity = 0.05`, `dc = 0`), exact 3-NN `log(sqrt(max(mean_d2, 1e-7)))` scales, 63-bit Morton order, 4-level image pyramid (`1/8x, 1/4x, 1/2x, 1x`). | Bounded shared UMA pool; FP32 DC + 32-Gaussian Block-INT8 AC SH (FP8 E5M3 ceiling scale + PCG32 SR). | [CommonTypes.h](Shaders/CommonTypes.h), [ColmapIO.mm](Core/ColmapIO.mm), [OfficialDensity.hpp](Core/OfficialDensity.hpp) |
| Projection & tile walk | EWA blur `0.1`, near plane `0.2`, AA Mip opacity compensation (`opa * sqrt(det_raw / det)`), tight ellipse-slice tile walk scaled by `compact_box_mult` (Default `1.0`, Quality `0.7`). | Adaptive 24-bit (3-pass) or 32-bit (4-pass) GPU-indirect RadixSort. | [Projection.metal](Shaders/Projection.metal), [RadixSort.metal](Shaders/RadixSort.metal) |
| Forward rasterization | Front-to-back 16×16 tile blending, `alpha` in `[1/256, 255/256]`, power cutoff `-ln(256)`, stop transmittance `1/8192`. | 64-splat threadgroup batches. | [RasterForward.metal](Shaders/RasterForward.metal) |
| Loss | Official fused 3×3 L1 + D-SSIM + L2 (`inv_n = 1/(3·W·H)`, zero-padded borders; Default `0.2 / 6.0`, Quality `0.65 / 15.0`). | 20×20 threadgroup SRAM halo (~7.1 KB); legacy 11×11 edge-aware loss kept as `--loss-mode edge_aware`. | [LossAndSuperTiles.metal](Shaders/LossAndSuperTiles.metal) |
| Backward & frequency stats | AbsGS positional gradients, SH-to-position gradient, AA Mip opacity chain rule, `maxT_hit` tracking, multiscale structure tensor (`kScales = {1.0, 1.5, 2.25, 3.375}`), 3×3×3 anisotropic spatial probes. | Selectable `butterfly` (default), `matrix` (8×8 simdgroup MMA), or `atomic` reference; FP16 structure tensor maps computed only for used `(frame, level)` pairs. | [RasterBackward.metal](Shaders/RasterBackward.metal), [StructureTensor.metal](Shaders/StructureTensor.metal), [OptimizerAndDensity.metal](Shaders/OptimizerAndDensity.metal) |
| Multi-view batching & optimizer | Sequential per-view accumulation (`batch_sizes = [4, 2]` Default, `[8, 2]` Quality), Sparse Adam with global-step bias correction, scale regularization, opacity entropy penalty, per-band RGB Adam for SH AC (`v[band]` shared), FP32 tail EMA residuals. | FP32 Adam moments (no CUDA FP8/FP16 range scaling required); tail EMA rebased every 200 steps in FP32. | [OptimizerAndDensity.metal](Shaders/OptimizerAndDensity.metal), [InstantGSEngine.mm](Core/InstantGSEngine.mm) |
| Density events & compaction | Long-axis consistency split, structure-tensor anisotropic `sqrt(12)` split filtered by 27-cell `probeKeepBits`, `OptimizerPruneKey` quantile prune, opacity ceiling `0.8`, opacity decay `0.9`, 63-bit Morton compaction. | Compaction and Block-INT8 SH re-quantization run on host over unified memory (zero PCIe copy); per-splat children capped at 64. | [OfficialDensity.hpp](Core/OfficialDensity.hpp) |

### Apple-platform additions

| Module | Apple Silicon & Metal implementation | Verification status | Source |
| --- | --- | --- | --- |
| Scene I/O | Load COLMAP binary or text files, decode images with ImageIO, and export PLY and SPLAT. | Host tests cover PLY reload and SPLAT export. | [ColmapIO.mm](Core/ColmapIO.mm), [PlyExporter.cpp](Core/PlyExporter.cpp) |
| CLI & recording | Evaluate held-out views, time GPU kernels and record H.264 orbit videos. | M6 measurements below. | [CLI_main.mm](Core/CLI_main.mm), [DemoRecorder.mm](Core/DemoRecorder.mm) |
| SwiftUI viewer | Use MetalKit for orbit, pan and keyboard navigation. Compare two models or a snapshot and the live result. | Split renders tested on M6. The viewer requests 120 Hz. | [Apps/MacViewer](Apps/MacViewer), [InstantGSEngine.hpp](Core/InstantGSEngine.hpp), [RasterForward.metal](Shaders/RasterForward.metal) |
| Parity tests | Compare CPU gradient implementations against FP64 finite differences and check Metal buffer offsets. | Host tests on Linux and macOS, plus pipeline initialization on M6. | [test_fp64_parity.mm](Tests/test_fp64_parity.mm), [InstantGSMath.hpp](Core/InstantGSMath.hpp) |
| iOS capture & training | Convert ARKit poses to pinhole cameras, seed points from LiDAR depth and expose training and viewing in SwiftUI. | SDK build and type check passed. iPhone validation pending. | [Apps/iOSApp](Apps/iOSApp), [build_ios_framework.sh](scripts/build_ios_framework.sh) |

## Train from a COLMAP scene in Terminal

Use Xcode with the Metal toolchain. Run these commands from the repository root with your own scene containing `images/` and `sparse/0/`.

```sh
make
make test
./build/instantgs-metal --scene /path/to/scene \
  --preset fast --backend butterfly --eval \
  --metrics-json metrics.json --render-holdout holdout.png \
  --export-ply model.ply
open build/InstantGSViewer.app
```

To compare training stages, add `--compare-split --split-snapshot-step 50 --render-split holdout_split.png`. The top half shows the frozen snapshot and the bottom half shows the final result. Add `--record-demo demo.mp4` to record an orbit locally. No dataset, model or rendered media is bundled.

On Linux, `make test` builds only the host C++20 math and parity tests. Metal training and the viewer require Apple hardware.

## Faithful InstantGS port ETH3D results (Apple M6)

Controlled comparison between the previous implementation (`981b514`, Sobel fixed-depth seeding, single-view stepping, Fisher pruning) and the faithful InstantGS port on `main` (`--eval`, every 8th sorted image held out, `max_gaussians = 500,000`, `butterfly` backend).

| Scene | Mode | Render | Iters (view passes) | Train s | ms/view | ST s | Final splats | PSNR (dB) ↑ | SSIM ↑ | ΔPSNR | ΔSSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| terrace | Base Default | 1600×1066 | 1,500 (1,500) | 31.33 | 20.89 | — | 167,315 | 14.929 | 0.5722 | — | — |
| terrace | **New Default** | 1600×1066 | 1,000 (3,598) | 52.37 | 14.55 | 0.132 | 379,147 | **24.509** | **0.8585** | **+9.58** | **+0.2863** |
| terrace | Base Quality | 2048×1364 | 3,500 (3,500) | 138.56 | 39.59 | — | 316,344 | 15.467 | 0.6199 | — | — |
| terrace | **New Quality** | 1600×1066 | 1,600 (8,594) | 158.30 | 18.42 | 0.270 | 498,893 | **24.901** | **0.8634** | **+9.43** | **+0.2435** |
| kicker | Base Default | 1600×1066 | 1,500 (1,500) | 25.22 | 16.81 | — | 145,335 | 17.654 | 0.6995 | — | — |
| kicker | **New Default** | 1600×1066 | 1,000 (3,598) | 46.57 | 12.94 | 0.169 | 275,238 | **23.475** | **0.8286** | **+5.82** | **+0.1291** |
| kicker | Base Quality | 2048×1364 | 3,500 (3,500) | 136.28 | 38.94 | — | 289,715 | 18.845 | 0.7459 | — | — |
| kicker | **New Quality** | 1600×1066 | 1,600 (8,594) | 180.43 | 20.99 | 0.311 | 498,557 | **24.310** | **0.8322** | **+5.46** | **+0.0863** |
| courtyard | Base Default | 1600×1066 | 1,500 (1,500) | 26.63 | 17.75 | — | 293,519 | 18.209 | 0.6465 | — | — |
| courtyard | **New Default** | 1600×1066 | 1,000 (3,598) | 53.66 | 14.91 | 0.203 | 465,372 | **23.304** | **0.8378** | **+5.10** | **+0.1913** |
| courtyard | Base Quality | 2048×1365 | 3,500 (3,500) | 141.12 | 40.32 | — | 500,000 | 19.687 | 0.7224 | — | — |
| courtyard | **New Quality** | 1600×1066 | 1,600 (8,594) | 141.38 | 16.45 | 0.343 | 498,896 | **22.648** | **0.8256** | **+2.96** | **+0.1033** |

- **Floater sensitivity** (interpolated midpoint `t = 0.5`, pixel fraction changing `> 60` RGB sum between `z_near = 0.2` and `1.5`, Quality models): **Terrace `19.43% → 0.01%`**, Kicker `6.92% → 5.91%` (the Kicker holdout view still shows translucent haze over the extreme-angle foosball table), Courtyard `0.00% → 0.00%` (foreground blob removed on held-out view).
- **Notes on fairness & limits**: Default runs match resolution (`1600×1066`). Baseline Quality ran at `2048×1364`/`1365`, whereas New Quality ran at `1600×1066` and hit the `500,000` test cap on all three scenes (the official Quality preset defaults to `1,000,000`; on Courtyard, New Default at 465K splats scored higher than cap-limited New Quality). Wall-clock time rose on Default/Quality because each multi-view step processes 2–8 views sequentially; per-view-pass time fell from `16.8–40.3 ms` to `12.9–21.0 ms`. Structure tensor precompute (`ST s`) took `0.132–0.343 s`.

## Historical v3.7 results (pre-port, supplied camera poses)

Each row below is the arithmetic mean of 12 equally weighted scene and preset combinations. Percentage changes use the ratio of means. [Full results](benchmarks/m6.csv) include all three versions. Fields missing from the earlier records are blank.

| Version | Held-out PSNR (dB) ↑ | SSIM ↑ | ms/step ↓ | Final Gaussians |
| --- | ---: | ---: | ---: | ---: |
| v3.4 | 16.6494 | 0.65425 | 13.8401 | 234,192 |
| v3.6 | 18.3070 | 0.70566 | 14.4395 | 310,631 |
| **v3.7** | **18.7416** | **0.71064** | 15.3213 | 282,096 |

- **Compared with v3.4**, v3.7 improved PSNR and SSIM in all 12 runs, averaging +2.092 dB and +0.05639. It used 20.46% more Gaussians and took 10.70% longer per step.
- **Compared with v3.6**, PSNR rose by 0.435 dB on average. Only Playroom/default fell (−0.032 dB). All 12 models used fewer Gaussians (−9.19% on average). SSIM rose by 0.00498 overall but fell on all three Truck presets. Steps took 6.11% longer overall, with small speed gains on Playroom/fast and DrJohnson/fast.

### v3.7 by scene

The `butterfly` backend ran 800, 1,500 and 3,500 steps for `fast`, `default` and `quality`. With `--eval`, the loader sorts filenames and holds out every eighth image starting at index zero. Quality metrics average the held-out views on black with classic EWA projection (`eps2d = 0.3`). This evaluates scenes with supplied COLMAP poses.

The table lists the reported render dimensions and training timer. Offscreen FPS uses 30 renders of the default camera. The quality runs also captured a split view, and Truck/quality recorded video. Timing is from individual runs, without repeated trials.

| Scene | Preset | Render | Train / held out | Train s | ms/step | Gaussians | PSNR (dB) | SSIM | Offscreen FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| truck | fast | 979×546 | 219 / 32 | 10.92 | 13.650 | 187,469 | 19.819 | 0.7136 | 324.5 |
| truck | default | 979×546 | 219 / 32 | 21.73 | 14.486 | 250,552 | 20.874 | 0.7523 | 299.4 |
| truck | quality | 979×546 | 219 / 32 | 63.62 | 18.176 | 448,579 | 21.860 | 0.7944 | 242.3 |
| train | fast | 980×545 | 263 / 38 | 12.55 | 15.683 | 205,453 | 16.205 | 0.6011 | 294.3 |
| train | default | 980×545 | 263 / 38 | 24.15 | 16.101 | 231,505 | 17.278 | 0.6442 | 272.4 |
| train | quality | 980×545 | 263 / 38 | 67.60 | 19.314 | 317,698 | 18.130 | 0.6923 | 233.2 |
| playroom | fast | 1264×832 | 196 / 29 | 7.27 | 9.091 | 171,443 | 12.342 | 0.5772 | 325.0 |
| playroom | default | 1264×832 | 196 / 29 | 20.01 | 13.338 | 304,349 | 15.275 | 0.6872 | 198.4 |
| playroom | quality | 1264×832 | 196 / 29 | 81.05 | 23.157 | 609,230 | 19.652 | 0.7946 | 122.3 |
| drjohnson | fast | 1280×842 | 230 / 33 | 7.94 | 9.925 | 153,572 | 18.677 | 0.7010 | 379.1 |
| drjohnson | default | 1332×876 | 230 / 33 | 19.40 | 12.934 | 197,065 | 21.109 | 0.7572 | 320.7 |
| drjohnson | quality | 1332×876 | 230 / 33 | 63.00 | 18.001 | 308,240 | 23.679 | 0.8127 | 255.0 |

### Comparing backward kernels

Run `./build/instantgs-metal --scene /path/to/scene --bench-ab ab_report.json`. On Truck, each backend started from the same Gaussian pool and ran 20 warm-up steps followed by 100 timed steps. GPU command buffer timestamps gave **15.7913 ms/step** for butterfly, **18.2468** for matrix and **82.3309** for atomic. This measures a separate GPU workload from the full training runs above.

## How it works

- [Core](Core) loads COLMAP cameras and points, builds an image pyramid and schedules training. A bounded Gaussian pool shares memory with the GPU.
- [Metal shaders](Shaders) project Gaussians, sort tile and depth keys, and composite tiles front to back. Training combines L1 and D-SSIM, backpropagates with the selected kernel and updates visible Gaussians with sparse Adam.
- [Mac viewer](Apps/MacViewer) lets you compare an early snapshot with a live model using the same camera. [Parity tests](Tests/test_fp64_parity.mm) check gradients against FP64 finite differences and audit buffer offsets.

## iPhone development

Run `make ios` on macOS to build the device framework and shaders and type-check the Swift sources. With [XcodeGen](https://github.com/yonaskolb/XcodeGen) installed, generate the app project and choose a signing team and device in Xcode.

```sh
cd Apps/iOSApp
xcodegen generate
open InstantGSiOS.xcodeproj
```

The capture path targets ARKit devices with LiDAR. No iPhone timing or image quality results are available.

## License and credits

The source is released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for the research references and credits for Tanks and Temples and Deep Blending.
