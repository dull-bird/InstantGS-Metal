# InstantGS-Metal

[English](README.md) · [M6 实测数据](benchmarks/m6.csv) · [Apache 2.0](LICENSE)

用视频或一组有重叠视角的照片在 Mac 上重建三维高斯场景。可以旋转查看、对比模型，导出 PLY 或 SPLAT。训练引擎参考 [InstantGS 论文](https://arxiv.org/abs/2612.29510)，使用 C++20 和 Metal 独立实现。

**[下载 Mac 版 · Apple Silicon](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/InstantGS-Metal-3.8.0-beta.1-arm64.zip)** · [测试版说明与校验值](https://github.com/dull-bird/InstantGS-Metal/releases/tag/v3.8.0-beta.1)

需要 macOS 14 或更高版本。测试版仅有本地临时签名，未经 Apple 公证，系统可能阻止打开。下方也提供源码构建方法。

## 实拍场景重建

下方动图由 InstantGS-Metal 在 Apple M6 上训练并渲染。三段都展示 **3,500 步后的最终模型**。庭院和阅览室采用连续运镜。露台在插值视角下有明显重影，因此轮播四个实拍机位的渲染结果。点击动图可放大查看。

| Courtyard · 庭院 | Kicker · 阅览室 | Terrace · 露台 |
| :---: | :---: | :---: |
| [![镜头沿砖墙前的桌椅横移](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/courtyard.webp)](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/courtyard.webp) | [![镜头绕过圆桌，展示室内书架](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/kicker.webp)](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/kicker.webp) | [![四个机位展示露台座椅、窗户和草坪](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/terrace.webp)](https://github.com/dull-bird/InstantGS-Metal/releases/download/eth3d-gallery-1/terrace.webp) |
| 38 张照片 · **53.05 秒** | 31 张照片 · **48.71 秒** | 23 张照片 · **51.76 秒** |

使用 ETH3D 提供的相机位姿和稀疏点，全部照片参与训练。时间只计训练，不含加载和渲染。画面用于展示效果，未留出独立测试视角。

[ETH3D 数据集](https://www.eth3d.net/datasets) · T. Schöps 等，CVPR 2017。三段重建动图按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 发布。查看[训练设置与署名](https://github.com/dull-bird/InstantGS-Metal/releases/tag/eth3d-gallery-1)。

数据集作者的原始演示（非本项目渲染） · [DL3DV-10K 场景集锦](https://dl3dv-10k.github.io/DL3DV-10K/assets/img/teaser1080-2x.mp4) · [Mip-NeRF 360 花园](https://jonbarron.info/mipnerf360/img/gardenvase_720.mp4)

## 合成场景演示

[![泳池别墅从训练到 360° 环绕，画面中显示累计训练耗时](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/villa.gif)](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/villa.mp4)

[观看训练与环绕录像 · MP4](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/villa.mp4) · 画面中的计时器显示 M6 上实际累计的训练耗时。这个独立演示用了 96 张已知相机位姿的合成图像和 100,800 个带颜色的表面点，前 4 秒是延时录像。

[![左侧为输入视频，右侧为 3,500 步重建效果，底部标出总耗时和训练耗时](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/reconstruction.gif)](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/reconstruction.mp4)

[观看左右对比 · MP4](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/reconstruction.mp4) · [下载 4 秒输入视频](https://github.com/dull-bird/InstantGS-Metal/releases/download/v3.8.0-beta.1/lighthouse-input.mp4)

左边是 12 帧原始画面，右边是从导出的模型沿插值相机路径渲染的新视角。M6 上这次 Quality 模式从抽帧到导出共 **64.56 秒**，其中 1024×640、3,500 步 Metal 训练用时 **60.81 秒**。DA3-Small 仅凭 RGB 画面估计相机和深度，细小边缘仍有重影。数据来自单次命令行运行，未计入首次安装与 Python 启动。App 使用另一套解码器。两段录像均采用原创合成场景。

**macOS 14+ 和 Apple Silicon** — 命令行训练与 Metal 管线已在 Apple M6 上实测。查看器在支持的屏幕上请求 120 Hz 刷新率，实际显示帧率取决于场景与屏幕。

**iOS 17+** — 已提供 [App 源码和 XcodeGen 配置](Apps/iOSApp)。iPhoneOS 框架、Swift 类型检查和完整 App 的无签名 Release 构建均已通过。签名安装、采集和性能仍待 iPhone 真机验证。

## 打开第一个场景

解压后把 InstantGSViewer 拖到「应用程序」。点 **Try Lighthouse Offline** 就能在本地训练内置样例，无需下载依赖。也可用带 Metal 工具链的 Xcode 在仓库根目录运行 `make && open build/InstantGSViewer.app`。源码仓库不含安装包里的样例和图标。

| 现有素材 | 打开方式 |
| --- | --- |
| 一段短视频 | 拖入系统支持解码的视频，或点 **Video…**。AVFoundation 抽取 12 帧。 |
| 多张照片 | 点 **Photos…** 或拖入至少两张宽高比一致、有重叠视角的 JPEG、HEIC、PNG 或 TIFF 照片。 |
| 照片文件夹 | 点 **Folder…**，按文件名自然顺序从顶层均匀选取最多 12 张。 |
| 已重建场景 | 拖入场景目录，或用 **Open → Import GLUEMAP Result…** 分别指定模型与照片目录。 |
| 高斯 PLY | 拖入模型、点 **Open PLY…**，或从 Finder「打开方式」选择本应用。 |

1. **选择画质**。Quick 训练 100 步，Detail 训练 800 步，Quality 训练 3,500 步。照片和视频重建需要 [uv](https://docs.astral.sh/uv/)，首次运行会下载 Python 依赖、DA3 源码和 [137 MB 的 DA3-Small 权重](https://huggingface.co/depth-anything/DA3-SMALL)。素材在本地处理，只有命令行视频解码需要 FFmpeg。
2. **查看结果**。训练结束后从第一帧的相机位置打开模型。拖动旋转，右键拖动平移，滚轮缩放。点 **Show in Finder** 在 `Movies/InstantGS` 查看模型、预览图与耗时记录。
3. **已有重建结果**。用 **Open Scene…** 选择含 `images/` 和 `sparse/0/` 的目录，再点 **Train**。若 [ETH Zürich GLUEMAP](https://github.com/colmap/gluemap) 的模型和照片分开存放，选择 **Open → Import GLUEMAP Result…**，先选模型目录，再选照片目录。GLUEMAP 官方推理依赖 CUDA，Mac 端仅导入结果。

**M6 视频测试**。用 Truck 前 60 张图像合成 5 秒视频，仅输入 RGB，抽取 12 帧，在 504×280 下用 99,996 个彩色点训练 100 步。预热后独立运行三次，Metal 训练中位数 **0.681 秒**，包含 Python 进程启动和模型导出的总耗时中位数 **4.01 秒**。所有视角都用于训练，预览不代表留出集画质。首次加载可能更慢。[分段数据](benchmarks/video_m6.csv) · [重建方案与 iPhone 签名清单](docs/Reconstruction.md)

**GPU 计时**。对同一组 Truck 视频帧单独复测，100 步训练耗时中位数为 0.674 秒，其中 Metal 命令缓冲区的 GPU 时间合计中位数为 0.669 秒。视频流程还包含 DA3 前向推理（1.604 秒）和 Python 依赖导入（0.620 秒）等工作。[计时方法及边界](docs/Reconstruction.md)

## Apple Silicon 与 Metal 移植对照

训练管线根据公开论文独立实现。第二张表列出为 Apple 平台新增的工具、应用和测试。

### Apple M6 上的训练管线

| 算法 / 模块 | 针对 Apple Silicon 与 Metal 的实际改造 | 源码 |
| --- | --- | --- |
| 高斯存储与初始化 | CPU 与 GPU 共用有容量上限的 Metal 缓冲区。对点做 Morton 排序，按三个近邻估计初始尺度。球谐零阶系数保留 FP32，高阶系数每 32 个高斯一组量化为 INT8。 | [CommonTypes.h](Shaders/CommonTypes.h)、[InstantGSEngine.mm](Core/InstantGSEngine.mm)、[ColmapIO.mm](Core/ColmapIO.mm) |
| 投影与分块 | 使用标定内参和 EWA 投影（`eps2d = 0.3`），剔除非活跃块，将块编号和深度打包为 24 或 32 位排序键。 | [Projection.metal](Shaders/Projection.metal) |
| 基数排序 | 通过 `simd_ballot` 和前缀和让每个线程处理 8 对键值。GPU 按键宽间接调度 3 趟或 4 趟排序。 | [RadixSort.metal](Shaders/RadixSort.metal)、[InstantGSEngine.mm](Core/InstantGSEngine.mm) |
| 前向光栅化 | 在 16×16 像素块内从前向后合成，每批缓存 64 个高斯，剩余透射率低于 0.0001 时提前结束。 | [RasterForward.metal](Shaders/RasterForward.metal) |
| 损失与活跃分块 | 融合 L1、可分离 D-SSIM 和可选的边缘损失。按视角累计误差，选择后续步骤要处理的 32×32 区域。 | [LossAndSuperTiles.metal](Shaders/LossAndSuperTiles.metal) |
| 反向内核 | 提供蝶形归约（`simd_shuffle_xor`）、8×8 SIMD 矩阵运算和逐像素原子累加三种实现，可切换对比。 | [RasterBackward.metal](Shaders/RasterBackward.metal) |
| 优化与密度控制 | 压缩可见高斯列表，执行稀疏 Adam。回收 Fisher 剪枝释放的槽位，再分裂或克隆选中的高斯。每个命令缓冲区最多批处理 20 步。 | [OptimizerAndDensity.metal](Shaders/OptimizerAndDensity.metal)、[InstantGSEngine.mm](Core/InstantGSEngine.mm) |

### Apple 平台新增功能

| 模块 | Apple Silicon 与 Metal 实际实现 | 验证状态 | 源码 |
| --- | --- | --- | --- |
| 场景输入与模型导出 | 读取二进制或文本 COLMAP 文件，用 ImageIO 解码图像，支持导出 PLY 和 SPLAT。 | 宿主测试覆盖 PLY 回读和 SPLAT 导出。 | [ColmapIO.mm](Core/ColmapIO.mm)、[PlyExporter.cpp](Core/PlyExporter.cpp) |
| 命令行与录制 | 评测留出视角，测量 GPU 内核耗时，录制 H.264 环绕视频。 | M6 实测见下文。 | [CLI_main.mm](Core/CLI_main.mm)、[DemoRecorder.mm](Core/DemoRecorder.mm) |
| SwiftUI 查看器 | 通过 MetalKit 实现旋转、平移和键盘漫游，支持双模型对比或对比快照与实时结果。 | M6 已生成分屏渲染图。查看器请求 120 Hz。 | [Apps/MacViewer](Apps/MacViewer)、[InstantGSEngine.hpp](Core/InstantGSEngine.hpp)、[RasterForward.metal](Shaders/RasterForward.metal) |
| 一致性测试 | 用 FP64 有限差分核对 CPU 梯度实现，检查 Metal 缓冲区绑定偏移。 | Linux 和 macOS 宿主测试通过，M6 管线初始化通过。 | [test_fp64_parity.mm](Tests/test_fp64_parity.mm)、[InstantGSMath.hpp](Core/InstantGSMath.hpp) |
| iOS 采集与训练 | 转换 ARKit 相机位姿，用 LiDAR 深度初始化点云，提供 SwiftUI 训练和查看界面。 | SDK 框架构建和类型检查通过，iPhone 真机待验。 | [Apps/iOSApp](Apps/iOSApp)、[build_ios_framework.sh](scripts/build_ios_framework.sh) |

## 在终端训练 COLMAP 场景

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

## Apple M6 已知位姿实测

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
