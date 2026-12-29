# InstantGS-Metal

[简体中文](README_CN.md) · [M6 measurements](benchmarks/m6.csv) · [Apache 2.0](LICENSE)

Train 3D Gaussian splats from a COLMAP scene, inspect them in a SwiftUI viewer and export a `.ply` or `.splat` model. This independent implementation draws on [InstantGS](https://arxiv.org/abs/2612.29510) and runs the training loop in C++20, Objective-C++ and Metal 3.1.

**macOS 14+ on Apple Silicon** — The CLI and Metal pipelines were tested on an Apple M6. The viewer requests 120 Hz on supported displays. Actual presentation rate depends on the scene and display.

**iOS 17+** — The [app sources and XcodeGen configuration](Apps/iOSApp) are included. The framework build and Swift type check passed against the iPhoneOS SDK. Building and running the complete app on an iPhone, including capture and performance tests, remains unverified.

## Start on macOS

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

## Apple M6 results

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
