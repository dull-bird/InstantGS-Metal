# InstantGS-Metal

[English](README.md) · [M6 实测数据](benchmarks/m6.csv) · [Apache 2.0](LICENSE)

从 COLMAP 场景训练三维高斯模型，在 SwiftUI 查看器里检查结果，并导出 `.ply` 或 `.splat`。本项目参考 [InstantGS 论文](https://arxiv.org/abs/2612.29510)，用 C++20、Objective-C++ 和 Metal 3.1 独立实现训练与渲染。

**macOS 14+ 和 Apple Silicon** — 命令行训练与 Metal 管线已在 Apple M6 上实测。查看器在支持的屏幕上请求 120 Hz 刷新率，实际显示帧率取决于场景与屏幕。

**iOS 17+** — 已提供 [App 源码和 XcodeGen 配置](Apps/iOSApp)。基于 iPhoneOS SDK 的框架构建和 Swift 类型检查已通过。完整 App 仍待 iPhone 真机编译、安装、采集验证与性能实测。

## 在 macOS 上运行

安装带 Metal 工具链的 Xcode，准备含 `images/` 和 `sparse/0/` 的 COLMAP 场景，在仓库根目录执行以下命令。

```sh
make
make test
./build/instantgs-metal --scene /path/to/scene \
  --preset fast --backend butterfly --eval \
  --metrics-json metrics.json --render-holdout holdout.png \
  --export-ply model.ply
open build/InstantGSViewer.app
```

如需比较训练前后的画面，追加 `--compare-split --split-snapshot-step 50 --render-split holdout_split.png`。上半屏显示第 50 步的快照，下半屏显示最终结果。追加 `--record-demo demo.mp4` 可在本地录制环绕视频。仓库不附带数据集、模型或场景渲染素材。

Linux 上的 `make test` 只运行宿主 C++20 数学与一致性测试。Metal 训练和查看器需要 Apple 硬件。

## Apple M6 实测

每个版本均按 4 个场景 × 3 种预设等权计算算术平均值，百分比按各版本均值之比计算。[逐项数据](benchmarks/m6.csv) 覆盖三个版本，旧版记录中没有的字段留空。

| 版本 | 留出集 PSNR（dB）↑ | SSIM ↑ | 每步耗时（ms）↓ | 最终高斯数 |
| --- | ---: | ---: | ---: | ---: |
| v3.4 | 16.6494 | 0.65425 | 13.8401 | 234,192 |
| v3.6 | 18.3070 | 0.70566 | 14.4395 | 310,631 |
| **v3.7** | **18.7416** | **0.71064** | 15.3213 | 282,096 |

- **相对 v3.4**，v3.7 的 12 组 PSNR 和 SSIM 全部上升，平均分别提升 2.092 dB 和 0.05639。最终高斯数增加 20.46%，每步耗时增加 10.70%。
- **相对 v3.6**，PSNR 平均提升 0.435 dB，仅 Playroom/default 回落 0.032 dB。12 组高斯数全部减少，均值下降 9.19%。SSIM 平均上升 0.00498，但 Truck 的三种预设都下降。每步耗时平均增加 6.11%，只有 Playroom/fast 和 DrJohnson/fast 略快。

### v3.7 分场景数据

`butterfly` 后端的 `fast`、`default`、`quality` 分别训练 800、1,500、3,500 步。`--eval` 将图像按文件名排序，从索引 0 开始每 8 张留出 1 张。使用已有 COLMAP 位姿、黑色背景和经典 EWA 投影（`eps2d = 0.3`），对留出视角的 PSNR 和 SSIM 分别取平均。

表中列出各次运行记录的渲染尺寸与训练计时。离屏 FPS 用默认相机渲染 30 帧测得。所有 quality 运行都生成了分屏图，Truck/quality 还录制了视频。每组只有一次计时，未做重复试验。

| 场景 | 预设 | 渲染尺寸 | 训练 / 留出视角 | 训练秒数 | 每步毫秒 | 高斯数 | PSNR（dB） | SSIM | 离屏 FPS |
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

### 反向内核对比

运行 `./build/instantgs-metal --scene /path/to/scene --bench-ab ab_report.json` 可对比三种后端。Truck 场景中，各后端从相同的初始高斯池开始，预热 20 步，计时 100 步。按 GPU 命令缓冲区时间戳计算，butterfly 每步 **15.7913 ms**，matrix **18.2468 ms**，atomic **82.3309 ms**。此项单独测量 GPU 工作负载，计时范围与上表的完整训练不同。

## 实现概览

- [核心库](Core) 读取 COLMAP 相机和稀疏点，建立图像金字塔并调度训练。容量有上限的高斯池与 GPU 共享内存。
- [Metal 着色器](Shaders) 完成投影、分块与深度排序、从前到后的合成。训练使用 L1 和 D-SSIM 损失，经选定内核反向传播后，以稀疏 Adam 更新可见高斯。
- [Mac 查看器](Apps/MacViewer) 用同一相机对比早期快照和当前模型。[一致性测试](Tests/test_fp64_parity.mm) 用 FP64 有限差分检查梯度，并核对缓冲区绑定偏移。

## iPhone 开发

在 macOS 运行 `make ios` 构建设备框架与着色器，并检查 Swift 类型。安装 [XcodeGen](https://github.com/yonaskolb/XcodeGen) 后运行以下命令，再在 Xcode 中选择签名团队和设备。

```sh
cd Apps/iOSApp
xcodegen generate
open InstantGSiOS.xcodeproj
```

采集功能面向支持 ARKit 且配备 LiDAR 的设备。目前没有 iPhone 实测耗时或画质数据。

## 许可与致谢

源码采用 [Apache 2.0](LICENSE) 许可。研究参考文献及 Tanks and Temples、Deep Blending 数据集致谢见 [NOTICE](NOTICE)。
