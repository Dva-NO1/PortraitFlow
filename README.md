# PortraitFlow（映盒布丁）

高性能 GPU 加速非破坏性图像处理引擎（C++17 独立核心库 `libPortraitFlow`），基于统一 DAG 计算图、共享频率分解、无缝分块（Tiling）、内存/显存池复用与 GPU 数据驻留架构设计，与 UI 框架完全解耦（不依赖 Qt 或任何 GUI 库）。

> 唯一需求与架构依据见 [ENGINE-SPEC.md](ENGINE-SPEC.md)。本 README 严格区分**已实现并实测验证**与**未完成/待补**内容，所有性能数据均来自本机真实运行输出，详见 [docs/benchmark-results.md](docs/benchmark-results.md)、[docs/p0-bottleneck-analysis.md](docs/p0-bottleneck-analysis.md) 与 [docs/decisions.md](docs/decisions.md)。

---

## 1. 架构设计

### 1.1 系统架构图

```mermaid
flowchart TD
    SRC["SourceNode（只读原始图像 RGBA32F）"] --> GRAPH["ComputeGraph（统一 DAG：拓扑排序 / 环检测 / 细粒度脏传播 / ROI Halo 反推）"]
    GRAPH --> SPLIT["FrequencySplitNode（共享高低频分解：可分离高斯 L + 高频残差 H）"]
    SPLIT -->|low, high| SKIN["SkinSmoothingNode（高低频磨皮：保边双边滤波 + 瑕疵抑制）"]
    SKIN -->|low, high| TEX["TextureEnhanceNode（质感：柔膝高频增强 + 中间调微反差）"]
    TEX -->|low, high| HYD["HydrationNode（水润：肤色高光通透感 + 微高光光泽）"]
    HYD -->|low, high| MERGE["FrequencyMergeNode（重建 clamp(L + H)）"]

    MERGE --> PREV["实时预览（分辨率缩放 + 同图同语义）"]
    MERGE --> ROI["100% 原像素视口（按需局部计算 + 局部 D2H 回读）"]
    MERGE --> EXP["完整原尺寸导出（33MP+ 零接缝分块）"]

    POOL["资源管理：HostBufferPool + OpenCLBufferPool（GPU 全链驻留）"] -.-> GRAPH
    BACKEND["ComputeBackend 抽象层"] -.-> SPLIT
    BACKEND -.-> SKIN
    BACKEND -.-> TEX
    BACKEND -.-> HYD
    BACKEND -.-> MERGE

    BACKEND --> CPU["CPU 多线程参考后端（ThreadPool + 分块并行）"]
    BACKEND --> OCL["OpenCL GPU 后端（动态加载 OpenCL.dll，已实测）"]
    BACKEND --> VK["Vulkan Compute 后端（动态加载 vulkan-1.dll + SPIR-V，已实测）"]
```

### 1.2 核心设计要点

- **统一计算图（DAG）与增量重算**：节点通过显式命名端口（如 `"image"`、`"low"`、`"high"`）连接，支持环检测、确定性拓扑排序（Kahn 算法）与死分支裁剪（`required_subgraph`）。修改某节点参数或开关状态时，仅失效该节点及其下游缓存，上游与无关并行分支不重算。
- **非破坏性编辑模型**：`SourceNode` 持有只读 `ConstImagePtr`（原始图像永不就地修改）；所有效果均为参数化节点，支持运行时调参、零拷贝旁路开关（`set_enabled`）以及基于图依赖重连的任意重排。
- **共享频率基（Shared Computation）**：`FrequencySplitNode` 一次性完成可分离高斯分频并输出 `("low", "high")`，下游磨皮、质感、水润三项算子直接消费共享频带，无需每项效果重复分频与重建；同时每个算子也保留独立 `"image"` 端口模式，用于与传统独立算子链路进行公平基准对比。
- **零接缝分块（Tile）与 100% ROI 视口**：`ComputeGraph::execute` 按逆拓扑序根据各节点 `halo_radius` 自动反推上游所需 ROI；CPU 后端采用每块独立水平暂存区，OpenCL 后端采用全局边界钳位 + `clEnqueueReadBufferRect` 局部回读，保证任意块尺寸（含非 2 的幂如 `97`）与整图计算无接缝、无数值断层。
- **内存/显存池与 GPU 驻留**：`HostBufferPool` 与 `OpenCLBufferPool` 按桶复用缓冲区，通过带生命周期保护的 RAII 释放回调自动归还池中；OpenCL 链路中间节点输出全程驻留显存（`SyncState::DeviceOnly`），避免中间 CPU 读回。
- **预览与导出统一语义**：`PortraitSession` 的 `render_preview`、`render_roi`、`render_export` 复用同一个 `ComputeGraph` 与同一套算子内核，仅输入分辨率与按比例缩放的空间半径（`resolution_scale`）不同。

### 1.3 目录结构

```text
PortraitFlow/
├── CMakeLists.txt                     # C++17 CMake 工程（库 / 测试 / 基准 / 演示）
├── ENGINE-SPEC.md                     # 项目技术定义文档（唯一需求依据）
├── README.md                          # 本文档
├── include/portraitflow/              # 公开 C++17 头文件（无 GUI 依赖）
│   ├── types.hpp                      # 基础类型、Rect、ParamValue、统计结构
│   ├── image.hpp                      # ImageBuffer（双端同步状态）与 HostBufferPool
│   ├── image_utils.hpp                # 合成测试图、双线性缩放、PPM 导出、误差与接缝指标
│   ├── tiling.hpp                     # TileScheduler 分块与 Halo 划分
│   ├── backend.hpp                    # ComputeBackend 后端抽象接口与参数定义
│   ├── graph.hpp                      # Node、ComputeGraph（DAG、脏传播、缓存、执行）
│   ├── operators.hpp                  # Source / FrequencySplit / 3 项 P1.5 算子 / Merge
│   └── pipeline.hpp                   # 管线构建器与 PortraitSession（预览/ROI/导出统一入口）
├── src/
│   ├── core/                          # 图像缓冲、内存池、线程池、图像工具
│   ├── graph/                         # DAG 调度、分块器、管线会话
│   ├── backend/                       # CPU 多线程、OpenCL 动态加载与驻留池、Vulkan 占位、工厂
│   └── operators/                     # 分频、磨皮、质感、水润、合并节点实现
├── tests/                             # 自包含单元测试套件（16 项测试，接入 CTest）
├── bench/                             # 按 ENGINE-SPEC 5.1 口径的 CLI 基准程序
├── examples/                          # 非破坏性编辑演示 CLI
└── docs/
    ├── benchmark-results.md           # 本机真实基准测试输出报告（含 P0 分段关键路径表）
    ├── p0-bottleneck-analysis.md      # P0 关键路径分段计时与瓶颈定位报告
    └── decisions.md                   # 自主工程决策记录
```

---

## 2. 构建与运行（Windows）

### 2.1 依赖说明

- **必需**：C++17 编译器（Visual Studio 2022 MSVC、LLVM-MinGW / Clang、或 MinGW-w64 GCC）+ CMake >= 3.16（推荐搭配 Ninja）。
- **OpenCL GPU 后端**：**无需安装 OpenCL SDK**。引擎通过自包含最小 OpenCL 1.2 C ABI 头（`src/backend/opencl_loader.hpp`）在运行时动态加载系统 `OpenCL.dll`（Linux 下 `libOpenCL.so.1`），并实时编译内嵌 OpenCL C 内核。只要系统已安装支持 OpenCL 的显卡驱动（如 NVIDIA / AMD 驱动），即可直接启用 GPU 加速；也可通过 `-DPORTRAITFLOW_ENABLE_OPENCL=OFF` 在编译期关闭。
- **Vulkan Compute 后端**：**无需本机预装完整 Vulkan SDK**。CMake 优先检测本机 `VulkanHeaders` / `VULKAN_SDK`，未找到时通过 `FetchContent` 自动拉取官方 `KhronosGroup/Vulkan-Headers`（`vulkan-sdk-1.4.341.0`）；着色器 GLSL 源码位于 `src/backend/shaders/*.comp`，仓库已附带由官方 `glslang 16.7.0`（`--target-env vulkan1.2 --spirv-val -O`）验证并打包的 SPIR-V 字节码头 `src/backend/shaders/vulkan_spv_shaders.hpp`。运行时通过 `src/backend/vulkan_loader.hpp` 动态加载系统 `vulkan-1.dll`（Linux 下 `libvulkan.so.1`），零 `vulkan-1.lib` 链接依赖；亦可通过 `-DPORTRAITFLOW_ENABLE_VULKAN=OFF` 关闭。

> **本机验证环境说明**：本机未预装 MSVC / Windows SDK / Vulkan SDK，开发与实测使用了本机已有 `CMake 4.0.3`、`Ninja 1.12.1`（来自 `C:\Espressif\tools`），并临时下载便携版 `LLVM-MinGW (clang 23.1.7, x86_64-w64-windows-gnu UCRT)` 与官方 `glslang 16.7.0` 至会话临时目录完成编译、SPIR-V 校验与实测（未做系统安装、未改注册表、未放入本仓库）；GPU 实测通过系统已有 `OpenCL.dll` 与 `vulkan-1.dll` 运行在 `NVIDIA GeForce RTX 5060 Laptop GPU`（OpenCL 3.0 CUDA / Vulkan 1.4.329）上。

### 2.2 构建命令

#### 方式 A：Visual Studio (MSVC)

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

#### 方式 B：Clang / MinGW-w64 + Ninja（本机实测方式）

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
cmake --build build -j
```

构建产物（位于 `build/`，已被 `.gitignore` 忽略）：
- `libPortraitFlow.a`（MSVC 下为 `PortraitFlow.lib`）：独立核心静态库
- `portraitflow_tests.exe`：单元测试可执行文件
- `portraitflow_bench.exe`：性能基准测试 CLI
- `portraitflow_demo.exe`：非破坏性编辑演示 CLI

### 2.3 运行测试、演示与基准

```powershell
# 1. 运行全部单元测试（CTest）
ctest --test-dir build --output-on-failure -V

# 2. 运行演示程序（默认不产生任何本地文件；可加 --out-ppm output.ppm 导出预览图）
.\build\portraitflow_demo.exe

# 3. 运行完整基准测试（默认同时跑 CPU / OpenCL / Vulkan，打印表格并可写入 Markdown）
.\build\portraitflow_bench.exe --output docs/benchmark-results.md

# 基准程序常用参数
.\build\portraitflow_bench.exe --help
# --backend cpu|opencl|vulkan|all
# --preview-w 1920 --preview-h 1280
# --full-w 7008 --full-h 4672
# --roi-w 1280 --roi-h 720
# --tile-size 256 --iters 3 --output docs/benchmark-results.md
```

---

## 3. 本机实测基准摘要

完整实测表格与方法说明见 [docs/benchmark-results.md](docs/benchmark-results.md)。

- **实测硬件**：32 逻辑线程 CPU；`NVIDIA GeForce RTX 5060 Laptop GPU`（OpenCL 3.0 CUDA 26 CUs 8150 MB；Vulkan 1.4.329 DEVICE_LOCAL 7899 MB）
- **边界声明**：所有基准数据基于程序生成的**合成人像测试图**（用于算法正确性、分块接缝与性能验证，**不代表真实照片画质验收**）；`5 / 9 / 15` 项效果叠加通过复用 P1.5 三项算子的不同参数实例进行**架构扩展性模拟**，**不代表 15 种不同美颜算法**。

关键实测指标（`tile_size = 256`，3 项 P1.5 效果共享管线，中位数）：

| 场景 | CPU (32 线程) | OpenCL GPU (含 D2H / 驻留) | Vulkan GPU (含 D2H / 驻留) |
| --- | ---: | ---: | ---: |
| 预览档 `1920x1280` 首次冷缓存 | 87.53 ms | 24.63 ms / — | 30.49 ms / — |
| 预览档 `1920x1280` 热缓存命中 | 0.002 ms | 0.006 ms / — | 0.003 ms / — |
| 预览档 `1920x1280` 稳态全量重算 | 68.59 ms | 15.38 ms / **7.98 ms** | 12.81 ms / **3.13 ms** |
| 预览档 `1920x1280` 仅调末节点增量重算 | 10.78 ms | 9.74 ms / **3.47 ms** | 9.44 ms / **1.17 ms** |
| 100% 原像素 ROI `1280x720`（33MP 图）稳态 | 61.67 ms | 9.60 ms / **3.56 ms** | 15.35 ms / **6.19 ms** |
| 100% 原像素 ROI 增量末节点 | 4.04 ms | 6.43 ms / **1.03 ms** | 8.33 ms / **0.539 ms** |
| 33MP 全尺寸导出 `7008x4672` 首次冷缓存 | 1434.86 ms | 299.99 ms / — | 345.75 ms / — |
| 33MP 全尺寸导出稳态全量重算 | 901.17 ms | 169.33 ms / **89.67 ms** | 325.02 ms / **167.39 ms** |

多效果共享收益、增量重算与关键路径实测（预览档 `1920x1280`）：
- **共享频率基收益（15 项扩展性模拟）**：CPU 从 `551.05 ms` 降至 `229.21 ms`（**2.40x，节省 58.4%**）；OpenCL 从 `72.62 ms` 降至 `24.68 ms`（**2.94x，节省 66.0%**）；Vulkan 从 `40.02 ms` 降至 `20.56 ms`（**1.95x，节省 48.6%**，新增效果边际耗时仅 `0.436 ms/eff`）。
- **增量重算收益（15 项仅改末节点，执行 `2 / 18` 节点）**：CPU **23.39x**（`10.40 ms` vs `243.29 ms`）；OpenCL GPU 驻留 **9.40x**（`2.56 ms` vs `24.07 ms`）；Vulkan GPU 驻留 **9.87x**（`1.08 ms` vs `10.67 ms`，GPU 硬件 Kernel `0.801 ms`）。
- **P0 关键路径定位与 P1 Vulkan 验证**（详见 [docs/p0-bottleneck-analysis.md](docs/p0-bottleneck-analysis.md)）：CPU / OpenCL / Vulkan 三端均通过 `max_abs < 1e-3, rmse < 1e-4` 数值一致性校验，OpenCL 与 Vulkan 在 5 项串联下均为 `ensure_host_output=true` 仅 1 次 D2H（37.5 MB）、`ensure_host_output=false` 零 D2H。

---

## 4. 当前实现状态表（逐项对照 `ENGINE-SPEC.md` P0–P4）

| 阶段 / 模块 | 对应文档能力 | 状态 | 说明与诚实边界 |
| --- | --- | --- | --- |
| **P0** | 性能基线、分段关键路径计时与瓶颈定位 | **已完成** | 已按 5.1 口径分项实测，并实现 H2D / Compute / Composite / Sync Wait / D2H / Overhead / GPU Kernel HW 分段统计，瓶颈报告见 `docs/p0-bottleneck-analysis.md`。 |
| **P1** | 计算后端抽象层与 CPU 多线程参考后端 | **已完成** | `ComputeBackend` 抽象接口 + 32 线程 `ThreadPool` 分块并行参考实现，与 GPU 严格共用算法语义。 |
| **P1** | OpenCL GPU 驻留计算后端 | **已完成** | 动态加载系统 `OpenCL.dll`，已在 RTX 5060 实测通过；支持显存池复用、零中间读回、局部 ROI 回读；CPU vs OpenCL 数值一致性单测通过（`max_abs < 1e-3`, `rmse < 1e-4`）。 |
| **P1** | Vulkan Compute 后端 | **已完成** | 通过 `FetchContent` 拉取 `Vulkan-Headers`（`vulkan-sdk-1.4.341.0`）并动态加载系统 `vulkan-1.dll`；7 个 GLSL 计算着色器经 `glslang 16.7.0` 编译校验打包为 SPIR-V；已在 RTX 5060 实测通过（19 项单测含 CPU/OpenCL/Vulkan 三端一致性 `< 1e-3`、零接缝分块、局部 ROI 回读、显存池复用与 `VkQueryPool` 硬件计时）。 |
| **P1.5** | 统一计算图（DAG）与细粒度增量缓存 | **已完成** | 支持节点/端口/参数/环检测/拓扑排序/脏传播/并行分支隔离/旁路开关/重连重排，单测验证未受影响节点 `execution_count` 零增长且输出与全量重算一致（`< 1e-6`）。 |
| **P1.5** | 非破坏性编辑与预览/ROI/导出统一管线 | **已完成** | 原始图像只读不可变；`PortraitSession` 预览、100% ROI 与原尺寸导出共用同一 DAG 与算子语义。 |
| **P1.5** | 无缝图块化（Tiling）与 Halo 传播 | **已完成** | 逆拓扑序反推各节点 Halo，支持任意块尺寸（单测覆盖 `0/64/97/128`）零接缝与局部 ROI 精确一致。 |
| **P1.5** | 内存池与显存池资源管理 | **已完成** | `HostBufferPool` 与 `OpenCLBufferPool` 按桶复用，单测验证池命中率、峰值受控及 GPU 零中间读回。 |
| **P1.5** | 三项示例算子与频率分解共享 | **已完成** | 高低频磨皮、质感、水润三项算子接入统一 DAG 并真实共享 `FrequencySplitNode`；支持 0–15 项扩展性模拟基准。 |
| **P1.5** | 算子融合（Operator Fusion） | **未完成** | 当前各像素级算子（磨皮/质感/水润/合并）仍分步独立 Kernel 派发，尚未做多算子自动 Kernel 融合（如将相邻像素级算子合并为单次显存读写）。 |
| **P2** | 剩余人像精修算子迁移 | **未完成** | 色彩类（肤色、美白、红润、提亮）、几何形变类（瘦脸、五官、身体形变）尚未接入。 |
| **P3** | 基础数据准备层（RAW 显影 / 人脸与人体识别 / 静态语义蒙版） | **未完成** | 当前仅有内置合成图与简化肤色权重函数，未接入 LibRaw/RAW 解码、人脸关键点/语义分割模型及 ICC 色彩管理。 |
| **P3** | 异步任务调度、换片预加载与 GPU 直显画布交换 | **未完成** | 当前为同步图执行接口；从基准可见预览档 PCIe D2H 回读占约 5–6 ms，后续需接图形上下文零回读直显与异步取消队列。 |
| **P4** | 深度计算优化（Halide / 自定义融合编译器） | **未完成** | 按文档定位保留在 P4 按需评估阶段。 |

---

## 5. 后续开发路线

1. **补齐 P1 Vulkan Compute 后端**：安装 Vulkan SDK（`vulkan/vulkan.h` + `glslc`），将现有 6 个内核编译为 SPIR-V，接入统一 `ComputeBackend` 与设备内存池，并与 OpenCL / CPU 做同口径基准与误差对比。
2. **落地 P1.5/P3 像素级算子融合**：在图编译期将连续无 Halo 节点（如 `TextureEnhance -> Hydration -> FrequencyMerge`）自动融合为单个 GPU 内核，消除中间显存读写，进一步压低多效果边际耗时。
3. **推进 P2 算子迁移与真实照片画质验收**：接入真实 RAW/JPEG 解码与色彩管理（sRGB / Display P3 / 线性工作空间），逐步迁移肤色、美白、几何形变等算子，并用真实人像照片建立画质与精度容差回归集。
4. **完善 P3 全链路调度与零回读渲染**：引入可取消的异步任务调度器（防滑块拖拽堆积）、后台换片预加载，以及与上层渲染画布共享 GPU 纹理/显存句柄，消除预览路径的 PCIe D2H 回读开销。
