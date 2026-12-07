# PortraitFlow（映盒布丁）

> **当前版本：`v1.1.1` 可嵌入、三模式异构调度与显存/CPU 优化发行版** · [宿主集成指南 (EMBEDDING.md)](EMBEDDING.md) · [版本更新日志 (CHANGELOG.md)](CHANGELOG.md) · [最小宿主示例 (examples/minimal-host/)](examples/minimal-host/) · [三模式混合示例 (examples/hybrid-host/)](examples/hybrid-host/) · [v1.1.1 优化实测报告 (docs/v1.1.1-optimization-report.md)](docs/v1.1.1-optimization-report.md)

高性能 GPU 加速及 CPU+GPU 协同的非破坏性图像处理引擎（C++17 核心库 `PortraitFlow`：提供 `Auto` / `CPU` / `GPU` / `Hybrid` 三模式动态调度、纯 C11 稳定嵌入 ABI `c_api.h`、无内部依赖纯头文件 C++17 RAII 封装 `embed.hpp`，以及 Shared + Static CMake/pkg-config 分发包），基于统一 DAG 计算图、共享频率分解、无缝分块（Tiling）、内存/显存池复用与 GPU 数据驻留架构设计，与 UI 框架完全解耦（不依赖 Qt 或任何 GUI 库）。

> 唯一需求与架构依据见 [ENGINE-SPEC.md](ENGINE-SPEC.md)。本 README 严格区分**已实现并实测验证**与**未完成/待补**内容，所有性能数据均来自本机真实运行输出，详见 [docs/benchmark-results.md](docs/benchmark-results.md)、[docs/v1.1.1-optimization-report.md](docs/v1.1.1-optimization-report.md)、[docs/v1.1.0-hybrid-benchmark.md](docs/v1.1.0-hybrid-benchmark.md)、[docs/p0-bottleneck-analysis.md](docs/p0-bottleneck-analysis.md) 与 [docs/decisions.md](docs/decisions.md)。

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
    IO["基础数据准备层：stb / libtiff / LibRaw RAW / libfacedetection CNN"] --> GRAPH
    CACHE["MultiLevelCache：L1 解码 / L2 分析蒙版 / L3 渲染与依赖版本校验"] -.-> GRAPH
    SCHED["AsyncTaskScheduler：InteractivePreview > Thumbnail > BatchExport + 预加载"] --> GRAPH
    MERGE --> ICC["ColorManager (LittleCMS)：Linear sRGB / sRGB / Display P3 + ICC 嵌入导出"]
    GRAPH <--> JSON["JSON 无损会话序列化（nlohmann/json）"]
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
├── CMakeLists.txt                     # C++17 CMake 工程（v1.1.1，Shared+Static 库 / 纯净 install / 测试 / 基准 / 演示）
├── CHANGELOG.md                       # Keep a Changelog 版本变更日志（v1.0.0 – v1.1.1）
├── EMBEDDING.md                       # 宿主软件嵌入集成指南（CMake / pkg-config / C11 / C++17 / 三模式调度 / ABI 兼容）
├── ENGINE-SPEC.md                     # 项目技术定义文档（唯一需求依据）
├── README.md                          # 本文档
├── .gitattributes                     # 跨平台换行与二进制规则
├── .github/workflows/ci.yml           # GitHub Actions 自动化构建、CTest、纯净安装与外部宿主消费验证 CI
├── cmake/
│   ├── PortraitFlowConfig.cmake.in    # find_package(PortraitFlow 1.0 / 1.1) 包配置模板
│   └── portraitflow.pc.in             # pkg-config 元数据模板
├── include/portraitflow/              # 公开头文件（无 GUI 依赖）
│   ├── export.h                       # 版本宏（1.1.1）、ABI 版本号（1）与 PF_API 导出宏
│   ├── c_api.h                        # 纯 C11 稳定可嵌入 ABI（30 个 PF_API 入口，含三模式与 HybridStats）
│   ├── embed.hpp                      # 纯头文件 C++17 RAII 封装（仅依赖 c_api.h 与 STL）
│   ├── types.hpp                      # 基础类型、ExecutionMode、HybridStats、Rect、ParamValue、统计结构
│   ├── image.hpp                      # ImageBuffer（双端同步状态、HostAllocator）与 HostBufferPool
│   ├── image_utils.hpp                # 合成测试图、双线性缩放、PPM 导出、误差与接缝指标
│   ├── tiling.hpp                     # TileScheduler 分块与 Halo 划分
│   ├── backend.hpp                    # ComputeBackend 后端抽象接口与参数定义
│   ├── graph.hpp                      # Node、ComputeGraph（DAG、脏传播、双端驻留缓存、HybridCostModel、execute_hybrid）
│   ├── operators.hpp                  # Source / 纹理 / 色彩 / 几何形变节点（全接入 DAG）
│   ├── io.hpp                         # 统一图像解码/编码（JPEG/PNG/BMP/TGA/PPM/TIFF/LibRaw + ICC）
│   ├── face_analysis.hpp              # CNN 人脸与关键点检测、语义蒙版生成与合成数据器
│   ├── color_management.hpp           # LittleCMS 线性/sRGB/Display P3 色彩管理与 ICC 导出
│   ├── session_io.hpp                 # 非破坏性 JSON 会话保存/还原
│   ├── cache.hpp                      # L1/L2/L3 多级缓存与 Spec 4.3 上游依赖失效策略
│   ├── scheduler.hpp                  # 优先级异步任务调度器与 BatchProcessor
│   └── pipeline.hpp                   # 管线构建器（P1.5/P2 预设）与 PortraitSession（含 *_with_mode 接口）
├── src/
│   ├── c_api/                         # C11 ABI 实现（portraitflow_c_api.cpp，向后兼容 v1.0.1 struct_size）
│   ├── core/                          # 图像缓冲（含池化读回）、内存池、线程池、图像工具
│   ├── graph/                         # DAG 调度、hybrid_executor.{hpp,cpp} 动态混合调度器、算子融合、分块器、管线会话
│   ├── io/                            # stb / libtiff / LibRaw 解码、PNG/JPEG/TIFF ICC 嵌入读取
│   ├── analysis/                      # libfacedetection CNN 人脸与语义蒙版
│   ├── color/                         # ColorManager（LittleCMS ICC 创建/识别/转换）
│   ├── session/                       # nlohmann/json 会话序列化与反序列化
│   ├── runtime/                       # MultiLevelCache (L1/L2/L3) 与 AsyncTaskScheduler / BatchProcessor
│   ├── backend/                       # CPU、OpenCL、Vulkan（11 个 GLSL/SPIR-V 着色器）、工厂
│   └── operators/                     # 纹理（磨皮/质感/水润）、色彩（4项）、几何形变（3项）
├── tests/                             # 单元测试（33 项核心单测含显存预算复用与混合调度 + 10 项 test_embed_api.cpp）
├── bench/                             # 按 ENGINE-SPEC 5.1 及三模式口径的 CLI 基准程序
├── examples/                          # demo_main / batch_main CLI + minimal-host/ + hybrid-host/ 独立外部宿主示例
└── docs/
    ├── benchmark-results.md           # 本机真实基准测试输出报告（Table 1–7）
    ├── v1.1.1-optimization-report.md  # v1.1.1 显存复用消除 33MP Vulkan OOM、CPU 加速与前后对比实测报告
    ├── v1.1.0-hybrid-benchmark.md     # v1.1.0 三模式与 CPU+GPU 混合调度基线实测报告
    ├── p0-bottleneck-analysis.md      # P0 关键路径分段计时与瓶颈定位报告
    ├── p4-halide-evaluation.md        # P4 Halide 同口径评估与不接入决策报告
    ├── clean-build-verification.md    # P4 洁净克隆可复现构建验证记录
    └── decisions.md                   # P0–P4 自主工程决策汇总
```

---

## 2. 构建与运行（Windows）

### 2.1 依赖说明

- **必需**：C++17 编译器（Visual Studio 2022 MSVC、LLVM-MinGW / Clang、或 MinGW-w64 GCC）+ CMake >= 3.16（推荐搭配 Ninja）。
- **OpenCL GPU 后端**：**无需安装 OpenCL SDK**。引擎通过自包含最小 OpenCL 1.2 C ABI 头（`src/backend/opencl_loader.hpp`）在运行时动态加载系统 `OpenCL.dll`（Linux 下 `libOpenCL.so.1`），并实时编译内嵌 OpenCL C 内核。只要系统已安装支持 OpenCL 的显卡驱动（如 NVIDIA / AMD 驱动），即可直接启用 GPU 加速；也可通过 `-DPORTRAITFLOW_ENABLE_OPENCL=OFF` 在编译期关闭。
- **Vulkan Compute 后端**：**无需本机预装完整 Vulkan SDK**。CMake 优先检测本机 `VulkanHeaders` / `VULKAN_SDK`，未找到时通过 `FetchContent` 自动拉取官方 `KhronosGroup/Vulkan-Headers`（`vulkan-sdk-1.4.341.0`）；着色器 GLSL 源码位于 `src/backend/shaders/*.comp`（共 11 个着色器，覆盖 P1.5 + P2 全算子与融合内核），仓库已附带由官方 `glslang 16.7.0`（`--target-env vulkan1.2 --spirv-val -O`）验证并打包的 SPIR-V 字节码头 `src/backend/shaders/vulkan_spv_shaders.hpp`。运行时通过 `src/backend/vulkan_loader.hpp` 动态加载系统 `vulkan-1.dll`（Linux 下 `libvulkan.so.1`），零 `vulkan-1.lib` 链接依赖；亦可通过 `-DPORTRAITFLOW_ENABLE_VULKAN=OFF` 关闭。
- **图像解码与 CNN 人脸检测依赖（P2）**：**无需手动预装任何第三方开发库**。CMake 通过 `FetchContent` 自动拉取并静态编译 `stb`（PNG/JPEG/BMP/TGA）、`libtiff v4.7.1`、`LibRaw 0.22.3`（RAW / DNG 16-bit 显影）与 `ShiqiYu/libfacedetection`（纯 C++ CNN 人脸检测与 5 关键点定位）；构建完全自包含（可通过 `PORTRAITFLOW_ENABLE_LIBTIFF` / `LIBRAW` / `FACEDETECT` 选项开关）。
- **色彩管理与 JSON 会话依赖（P3）**：CMake 通过 `FetchContent` 自动拉取并静态编译 `mm2/Little-CMS`（`lcms2.20` 私有静态目标 `portraitflow_lcms2`，`cmake --install` 零第三方文件污染，用于生成/解析/转换 sRGB 与 Display P3 ICC 配置文件，并嵌入/解析 PNG `iCCP`、JPEG `APP2`、TIFF `TIFFTAG_ICCPROFILE`）与 `nlohmann/json`（`v3.12.0`，用于非破坏性 JSON 编辑会话往返）。

> **本机验证环境说明**：本机未预装 MSVC / Windows SDK / Vulkan SDK，开发与实测使用了本机已有 `CMake 4.0.3`、`Ninja 1.12.1`（来自 `C:\Espressif\tools`），并临时下载便携版 `LLVM-MinGW (clang 23.1.7, x86_64-w64-windows-gnu UCRT)` 与官方 `glslang 16.7.0` 至会话临时目录完成编译、SPIR-V 校验与实测（未做系统安装、未改注册表、未放入本仓库）；GPU 实测通过系统已有 `OpenCL.dll` 与 `vulkan-1.dll` 运行在 `NVIDIA GeForce RTX 5060 Laptop GPU`（OpenCL 3.0 CUDA / Vulkan 1.4.329）上。

### 2.2 构建与安装命令

`CMakeLists.txt` 默认开启 `-DPORTRAITFLOW_BUILD_SHARED=ON`，一次构建同时产出**默认隐藏符号的共享库**（仅导出 30 个 `PF_API` 入口）与**静态库归档**，支持 `cmake --install` 导出 CMake 包配置与 `pkg-config`。如需仅构建静态库，可传入 `-DPORTRAITFLOW_BUILD_SHARED=OFF`。

#### 方式 A：Visual Studio (MSVC)

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DPORTRAITFLOW_BUILD_SHARED=ON
cmake --build build --config Release
cmake --install build --config Release --prefix C:\opt\PortraitFlow
```

#### 方式 B：Clang / MinGW-w64 + Ninja（本机实测方式）

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DPORTRAITFLOW_BUILD_SHARED=ON
cmake --build build -j
cmake --install build --prefix C:\opt\PortraitFlow
```

构建与安装产物（`build/` 已被 `.gitignore` 忽略）：
- **共享库 (`PortraitFlow::portraitflow`)**：MinGW 下为 `libPortraitFlow.dll` + `libPortraitFlow.dll.a`（MSVC 下为 `PortraitFlow.dll` + `PortraitFlow.lib`，Linux 下为 `libPortraitFlow.so.1.1.1`）
- **静态库 (`PortraitFlow::portraitflow_static` / `PortraitFlow::PortraitFlow`)**：`libPortraitFlowStatic.a`（MSVC 下为 `PortraitFlowStatic.lib`）
- **安装导出文件（零第三方污染）**：`include/portraitflow/*.h(pp)`、`lib/cmake/PortraitFlow/PortraitFlowConfig*.cmake`、`lib/pkgconfig/portraitflow.pc`
- **测试与 CLI 可执行文件**：
  - `portraitflow_tests.exe`：33 项核心引擎单元测试（含 `test_hybrid_execution.cpp` 与 `vram_budget_and_multistage_reuse`，CTest：`PortraitFlowUnitTests`）
  - `portraitflow_embed_tests.exe`：10 项链接共享库 `PortraitFlow::portraitflow` 的嵌入 C ABI / DLL / RAII / 三模式单元测试（CTest：`PortraitFlowEmbedTests`）
  - `portraitflow_bench.exe`：性能基准测试 CLI（含 `--hybrid-benchmark`）
  - `portraitflow_demo.exe`：非破坏性编辑演示 CLI（支持 `--mode` / `--hybrid-threshold`）
  - `portraitflow_batch.exe`：多图批量队列、后台预加载与并发抢占 CLI（支持 `--mode` / `--hybrid-threshold`）

### 2.3 运行测试、演示与基准

```powershell
# 1. 运行全部单元测试（CTest：33 + 10）
ctest --test-dir build --output-on-failure -V

# 2. 运行演示程序（支持 --mode auto|cpu|gpu|hybrid --hybrid-threshold <ms>）
.\build\portraitflow_demo.exe
.\build\portraitflow_demo.exe --mode hybrid --hybrid-threshold -1

# 3. 运行批量队列与并发交互抢占演示 CLI（支持 --mode / --hybrid-threshold）
.\build\portraitflow_batch.exe --count 6 --backend vulkan --mode hybrid --prefetch 2 --inject-previews 3

# 4. 运行完整 P0-P4 基准测试或 v1.1.0 三模式混合基准测试
.\build\portraitflow_bench.exe --output docs/benchmark-results.md
.\build\portraitflow_bench.exe --hybrid-benchmark docs/v1.1.0-hybrid-benchmark.md

# 基准程序常用参数
.\build\portraitflow_bench.exe --help
# --backend cpu|opencl|vulkan|all
# --mode auto|cpu|gpu|hybrid --hybrid-threshold <float_ms>
# --hybrid-benchmark <markdown-path>
# --preview-w 1920 --preview-h 1280
# --full-w 7008 --full-h 4672
# --roi-w 1280 --roi-h 720
# --tile-size 256 --iters 3 --output docs/benchmark-results.md
```

---

## 3. 快速嵌入示例

安装引擎后（见第 2.2 节 `cmake --install`），下游宿主项目只需通过标准 CMake `find_package(PortraitFlow 1.0)` 引入 `PortraitFlow::portraitflow`，即可零内部依赖完成集成（纯 C11 `c_api.h` 用法、`pkg-config` 集成、自定义分配器与线程安全契约详见 [EMBEDDING.md](EMBEDDING.md)）：

```cmake
# 宿主项目 CMakeLists.txt
cmake_minimum_required(VERSION 3.16)
project(my_host_app LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

find_package(PortraitFlow 1.0 CONFIG REQUIRED)
add_executable(my_host_app main.cpp)
target_link_libraries(my_host_app PRIVATE PortraitFlow::portraitflow)
```

```cpp
// main.cpp — 仅包含公开纯头文件 RAII 封装
#include <portraitflow/embed.hpp>
#include <cstdint>
#include <vector>

int main() {
    namespace pf = portraitflow::embed;
    pf::Context ctx;  // 默认 BackendKind::Auto（Vulkan -> OpenCL -> CPU）
    ctx.load_preset_graph(pf::PresetKind::P2Portrait, 5, true, true);
    ctx.set_param("SkinSmoothing", "strength", 0.65f);

    std::vector<uint8_t> src(320u * 240u * 4u, 180u);
    std::vector<uint8_t> dst(src.size(), 0u);
    pf::ImageView in{src.data(), 320, 240, 0, pf::PixelFormat::Rgba8Unorm, pf::ColorSpace::Srgb};
    pf::ImageMutView out{dst.data(), 320, 240, 0, pf::PixelFormat::Rgba8Unorm, pf::ColorSpace::Srgb};
    ctx.process(in, out);
    return 0;
}
```

完整可编译外部工程见基础示例 [`examples/minimal-host/`](examples/minimal-host/) 与三模式混合示例 [`examples/hybrid-host/`](examples/hybrid-host/)：

```powershell
cmake -S examples/minimal-host -B build-host -G Ninja -DCMAKE_PREFIX_PATH="C:\opt\PortraitFlow"
cmake --build build-host -j
.\build-host\portraitflow_minimal_host.exe

# 或构建并运行 v1.1.0 三模式 / HYBRID 示例（find_package(PortraitFlow 1.1)）：
cmake -S examples/hybrid-host -B build-hybrid-host -G Ninja -DCMAKE_PREFIX_PATH="C:\opt\PortraitFlow"
cmake --build build-hybrid-host -j
.\build-hybrid-host\portraitflow_hybrid_host.exe
```

---

## 4. 三模式执行与 CPU+GPU 混合调度（v1.1.0）

`v1.1.0` 新增 `AUTO` / `CPU` / `GPU` / `HYBRID` 三模式执行支持，覆盖核心引擎（`ExecutionMode`、`ComputeGraph::execute_hybrid`）、纯 C11 ABI（`pf_execution_mode_t`、`pf_hybrid_stats_t`）、C++17 RAII（`embed::ExecutionMode`、`embed::HybridStats`）与全套 CLI（`--mode auto|cpu|gpu|hybrid --hybrid-threshold <float_ms>`），默认 `AUTO` 完全保持 `v1.0.1` 行为不变。

### 4.1 动态队列调度、成本模型与回退策略

- **动态原子块队列 + Straggler Tail-Guard**：`HybridExecutor` 以 `TileScheduler` 图块为单位构建无静态百分比切分的动态队列——GPU 端自适应拉取同行连续块批次（随余量自动收缩至 1），CPU 端线程并发窃取单块（内部经 32 px 子块并行）；当预测单块 CPU 耗时超过 GPU 剩余队列预估耗时时，**Straggler Tail-Guard** 阻止 CPU 继续拉块，避免尾块拖慢整帧。
- **成本感知门控（`HybridCostModel`）**：由“实测算子画像先验 + 运行时 EMA 自适应校准”驱动，内置 **`1.5 ms`** 默认净收益门槛（`--hybrid-threshold 0` / `0.0f` = 默认 `1.5 ms`，`< 0` = 强制 `0 ms` 并发拆分，`> 0` = 自定义毫秒阈值）。
- **诚实自动回退边界**：
  - **小画幅（如 `512x512`、`1920x1280`）或极轻量链路**：默认 `1.5 ms` 门槛会自动回退至最优单设备（避免线程协调与同步得不偿失）。
  - **零拷贝直显路径（`ensure_host_output = false`）**：自动路由单 GPU（`0/135/135` tiles，`used_fallback=true`），避免 CPU 块经 PCIe 回传 VRAM。
  - **HYBRID 有效收益场景**：大画幅主机回读导出（4K `3840x2160` / 33MP `7008x4672`）的色彩链及 OpenCL+CPU 并发负载。

### 4.2 v1.1.1 本机实测数据摘要（`docs/v1.1.1-optimization-report.md`）

以下实测数字均直接采自 `portraitflow_bench --hybrid-benchmark --iters 3`（硬件：`AMD Ryzen 9 7945HX` 32 逻辑线程 CPU + `NVIDIA GeForce RTX 5060 Laptop GPU` 7899 MB `DEVICE_LOCAL`，`tile_size = 256`，3 次运行中位数，Warm-Source 稳态导出；与 `v1.1.0` 完整前后对比见 [docs/v1.1.1-optimization-report.md](docs/v1.1.1-optimization-report.md)）：

| 负载与后端 | 分辨率 | CPU | 单 GPU | HYBRID (default) | HYBRID (forced `-1.0f`) | 实测结论（含相对 v1.1.0 变化） |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 3 项纹理链 (Vulkan) | `512x512` | **12.79 ms** | 1.05 ms | 1.31 ms (回退 `0/4/4`) | 1.98 ms (`1/3/4`) | CPU 提速 **1.28x**（原 16.42 ms）；小图默认门控准确回退单 GPU |
| 10 项全算子 + 人脸分析 (Vulkan) | `512x512` | **61.99 ms** | 45.59 ms | **44.38 ms** (回退 `0/4/4`) | 47.60 ms (`1/3/4`) | 修复 `FaceAnalysis` 污染成本模型，小图不再误触发并发 |
| 3 项纹理链 (Vulkan) | `1920x1280` | **52.92 ms** | 8.73 ms | **8.30 ms** (回退 `0/40/40`) | 8.53 ms (`2/38/40`) | CPU 提速 **1.23x**（原 65.17 ms），默认门控安全回退 |
| 4 项色彩链 (Vulkan) | `3840x2160` | **39.80 ms** | 23.59 ms | 21.79 ms (回退 `0/135/135`) | **20.84 ms** (`5/130/135`) | 4K 色彩强制并发提速至单 GPU 的 **1.13x** / CPU 的 **1.91x** |
| 3 项纹理链 (OpenCL) | `7008x4672` | **608.39 ms** | 102.47 ms | **87.37 ms** (`25/507/532`) | **86.89 ms** (`26/506/532`) | CPU 提速 **1.28x** 放大混合收益：默认门控即提速单 GPU **1.17x**（原 101.55 ms） |
| 10 项全算子未融合 (Vulkan) | `7008x4672` | **1324.13 ms** | **618.02 ms** | **607.80 ms** (回退 `0/532/532`) | **680.83 ms** (`85/447/532`) | **彻底消除 v1.1.0 33MP Vulkan OOM**（Table 5 单 GPU `566.08 ms`；冷启 `729.56 ms`） |
| 10 项全算子未融合 (OpenCL) | `7008x4672` | **1324.13 ms** | **579.67 ms** | **570.63 ms** (回退 `0/532/532`) | **626.80 ms** (`85/447/532`) | 显存预算复用消除 WDDM 换页，单 GPU **1.77x** / 默认 HYBRID **2.11x**（原 1024.54 / 1204.53 ms） |
| 10 项全算子融合 (Vulkan) | `7008x4672` | **1110.68 ms** | **556.23 ms** | **548.02 ms** (回退 `0/532/532`) | **662.37 ms** (`82/450/532`) | CPU 提速 **1.20x**，强制 HYBRID 提速 **1.33x**（原 881.92 ms），冷启强制 HYBRID **1.52x** |
| 10 项全算子 `ensure_host=false` (Vulkan) | `3840x2160` | **331.85 ms** | 155.63 ms | **150.92 ms** (回退 `0/135/135`) | **153.61 ms** (回退 `0/135/135`) | 设备驻留直显严格单 GPU 不回传 |

---

## 5. 本机实测基准摘要（P0–P4）

完整实测表格与方法说明见 [docs/benchmark-results.md](docs/benchmark-results.md)。

- **实测硬件**：32 逻辑线程 CPU；`NVIDIA GeForce RTX 5060 Laptop GPU`（OpenCL 3.0 CUDA 26 CUs 8150 MB；Vulkan 1.4.329 DEVICE_LOCAL 7899 MB）
- **边界声明**：所有基准数据基于程序生成的**合成人像测试图**（用于算法正确性、分块接缝与性能验证，**不代表真实照片画质验收**）；`0..9` 项效果叠加全部来自已实现的 **9 个不同 P2 算子**，仅 `15` 项在 10 个独立算子池（纹理 3 + 色彩 4 + 几何 3）基础上叠加 5 个多参数实例以测试大图扩展性。

关键实测指标（`tile_size = 256`，3 项 P2 跨组效果 `SkinSmoothing + SkinTone + FaceSlim`，中位数）：

| 场景 | CPU (32 线程) | OpenCL GPU (含 D2H / 驻留) | Vulkan GPU (含 D2H / 驻留) |
| --- | ---: | ---: | ---: |
| 预览档 `1920x1280` 首次冷缓存 | 281.29 ms | 22.96 ms / — | 26.70 ms / — |
| 预览档 `1920x1280` 热缓存命中 | 0.020 ms | 0.028 ms / — | 0.019 ms / — |
| 预览档 `1920x1280` 稳态全量重算 | 256.49 ms | 10.96 ms / **4.80 ms** | 9.52 ms / **2.92 ms** |
| 预览档 `1920x1280` 仅调末节点增量重算 | 18.11 ms | 4.02 ms / **1.03 ms** | 6.01 ms / **0.577 ms** |
| 100% 原像素 ROI `1280x720`（33MP 图）稳态 | 127.02 ms | 9.07 ms / **2.25 ms** | 7.85 ms / **1.12 ms** |
| 100% 原像素 ROI 增量末节点 | 9.38 ms | 1.62 ms / **0.525 ms** | 3.03 ms / **0.164 ms** |
| 33MP 全尺寸导出 `7008x4672` 首次冷缓存 | 3014.41 ms | 257.81 ms / — | 286.04 ms / — |
| 33MP 全尺寸导出稳态全量重算 | 2832.38 ms | 135.72 ms / **62.43 ms** | 140.21 ms / **45.71 ms** |

P3 优化与实测亮点（预览 `1920x1280` / 33MP 导出 / 批量队列）：
- **P0 瓶颈消除（`HostBufferPool::ensure_host_backing` 池化回读）**：GPU 最终读回复用预提交主机内存块，33MP 全尺寸稳态 `graph_overhead_ms` 从 P2 的 OpenCL `28.34 ms` / Vulkan `16.86 ms` 降至 **`1.60 ms` / `0.122 ms`**，33MP 全量总耗时随之从 `202.85 / 212.08 ms` 压低至 **`135.72 / 140.21 ms`**（Table 4 Host Pool 命中率 `4 / 1`，峰值严格固定 `37.5 MB`）。
- **共享频率基收益（15 项 P2 全算子混合叠加）**：CPU 从 `936.79 ms` 降至 `560.71 ms`（**1.67x，节省 40.1%**）；OpenCL 从 `31.39 ms` 降至 `25.27 ms`（**1.24x，节省 19.5%**）；Vulkan 从 `23.60 ms` 降至 `16.35 ms`（**1.44x，节省 30.7%**，`9..15` 边际 `0.691 ms/eff`）。
- **算子融合收益（`enable_fusion=true` vs `false`，8 项连续像素算子 2 次融合派发 `9` 节点）**：OpenCL GPU 驻留 `9.53 ms -> 3.19 ms`（**2.99x，节省 66.5%**，含 D2H `2.11x`）；Vulkan GPU 驻留 `5.30 ms -> 1.82 ms`（**2.91x，节省 65.6%**，含 D2H `1.54x`）。10 项全不同 P2 管线融合 7 个节点：OpenCL 驻留 **1.66x**（`7.14 ms`），Vulkan 驻留 **1.72x**（`3.45 ms`）。
- **增量重算收益（15 项仅改末节点 `Brightening_2`，执行 `1 / 18` 节点）**：CPU **31.10x**（`17.52 ms` vs `544.97 ms`）；OpenCL GPU 驻留 **19.80x**（`0.805 ms` vs `15.94 ms`）；Vulkan GPU 驻留 **18.68x**（`0.528 ms` vs `9.87 ms`）。
- **批量队列、L1/L2 预加载与资源水位（Table 7，12 张 `1280x854` 10 项全算子 + Display P3 ICC）**：OpenCL `3726.12 ms`（`3.22 img/s`，Host `16.7 MB / 91.7%`、VRAM `483.7 MB / 83.6%`，`L1 12 / L2 12` 预加载全命中，4/4 次前台预览并发抢占）；Vulkan `3780.70 ms`（`3.17 img/s`，Host `16.7 MB / 91.7%`、VRAM `483.7 MB / 83.6%`，`L1 12 / L2 12` 预加载全命中，4/4 次前台并发抢占）。

---

## 6. 当前实现状态表（逐项对照 `ENGINE-SPEC.md` P0–P4 与 v1.x 演进）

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
| **P1.5** | 算子融合（Operator Fusion） | **已完成** | 通过 `ExecuteOptions::enable_fusion` 自动将连续无蒙版频率算子链（含可选 `FrequencyMerge`）及连续色彩算子链折叠为单 Kernel Dispatch（CPU / OpenCL / Vulkan 全支持并验证一致性 `< 5e-4`，P3 基准 OpenCL 驻留 **2.99x**、Vulkan 驻留 **2.91x**）。 |
| **P2** | 剩余人像精修算子迁移（纹理 4 / 色彩 4 / 几何形变 3） | **已完成** | 已补全色彩组（肤色/美白/红润/提亮 + 严格选区蒙版端口）与几何组（Wendland C2 + Catmull-Rom 双三次形变内核 + 瘦脸/五官/美体 + 关键点端口编码），CPU / OpenCL / Vulkan 三端通过单调性、零接缝分块、增量重算与数值一致性单测。 |
| **P2** | 基础数据准备层（图像编解码 / LibRaw RAW / CNN 人脸检测与语义蒙版） | **已完成** | 支持 JPEG/PNG/BMP/TGA/PPM/TIFF 读写，静态集成 `LibRaw 0.22.3` 解码 16-bit RAW/DNG（含 DNG 单测验证），静态集成 `libfacedetection` CNN 实现真实人脸检测 + 5 关键点 + 语义蒙版生成（`FaceAnalysisNode`）。 |
| **P3** | 非破坏性 JSON 会话持久化 | **已完成** | 基于 `nlohmann/json` 实现完整会话参数、开关、显式关键点与色彩空间双向无损往返，`load_session_json` 重算逐像素一致（`max_abs_diff == 0.0f`）。 |
| **P3** | 色彩管理与 ICC 配置文件嵌入 | **已完成** | 内部严格 `LinearSRGB` 浮点工作空间；集成静态 `lcms2` 实现 sRGB / Display P3 生成、识别与转换，PNG (`iCCP`) / JPEG (`APP2`) / TIFF 真实嵌入并可往返识别；预览与导出保持色彩语义一致。 |
| **P3** | 多级缓存（L1/L2/L3）与 Spec 4.3 失效策略 | **已完成** | L1 解码、L2 人脸/蒙版与 L3 渲染结果均按分辨率/色彩空间/依赖版本严格隔离，上游曝光/形变自动失效 L2 并拒绝过期 L3（单测验证零误复用与有界 LRU 淘汰）。 |
| **P3** | 优先级异步调度、批量 CLI 与池化读回优化 | **已完成** | `AsyncTaskScheduler` 支持 `InteractivePreview > Thumbnail > BatchExport` 严格抢占与拖拽取消；`BatchProcessor` + `portraitflow_batch.exe` 实现 L1/L2 后台预加载且不阻塞交互预览；`HostBufferPool::ensure_host_backing` 将 33MP 读回分配开销压至 `<= 1.6 ms`。 |
| **P3** | 上层宿主直显画布纹理交换 | **部分完成（引擎侧就绪）** | 引擎已提供零中间读回（`ensure_host_output=false`）及 OpenCL/Vulkan 设备句柄；与朋友宿主 UI（Qt/OpenGL/Vulkan Surface）的零拷贝交换接口因缺宿主源码归入「待外部条件」。 |
| **P4** | Halide 按需评估（选代表算子同口径实测） | **已完成（不接入）** | 选用 `SkinSmoothing` 在隔离环境完成 Halide 22.1.0 CPU/OpenCL/Vulkan AOT 实测：虽 Halide AVX-512 CPU 快于标量 C++ CPU（`11.38 vs 93.48 ms`），但原生 Vulkan（`0.588 ms`）与 OpenCL（`0.893 ms`）全面快于 Halide OpenCL（`1.080 ms`）及 Halide Vulkan（`2.345 ms`，33MP D2H 退化至 `12921 ms`）。依文档「不强制更换后端」原则明确不接入，完整数据见 [docs/p4-halide-evaluation.md](docs/p4-halide-evaluation.md)。 |
| **P4** | 洁净目录独立克隆复现构建验收 | **已完成** | 在全新克隆目录按本 README 命令执行零预装拉取与构建：Configure `55.68 s`、Build `12.59 s`、`CTest 28/28` PASS（`2.72 s`）、无私有路径/无额外 DLL 依赖，详情见 [docs/clean-build-verification.md](docs/clean-build-verification.md)。 |
| **v1.0.1** | 可嵌入 C11 ABI / C++17 RAII / 分发封装 | **已完成** | 新增纯 C11 `c_api.h`（27 个 `PF_API` 导出符号）、零内部依赖 `embed.hpp`、每上下文 `pf_allocator_t` / `pf_log_fn` / `pf_progress_fn` 注入、`PORTRAITFLOW_BUILD_SHARED=ON` 双产物与 `find_package(PortraitFlow 1.0)` / `portraitflow.pc`、`examples/minimal-host/` 与 `tests/test_embed_api.cpp`，详情见 [EMBEDDING.md](EMBEDDING.md) 与 [CHANGELOG.md](CHANGELOG.md)。 |
| **v1.1.0** | 三模式执行（`CPU`/`GPU`/`HYBRID`/`AUTO`）与成本感知混合动态调度 | **已完成** | 新增 `ExecutionMode` / `pf_execution_mode_t`（30 个 `PF_API` 入口，向后兼容 `v1.0.1` `struct_size` 与 `ABI 1`）、`HybridExecutor` 动态原子队列 + Straggler Tail-Guard、`HybridCostModel`（算子画像先验 + EMA 自适应校准 + `1.5 ms` 默认门限 + `ensure_host_output=false` 单 GPU 规则）、双端驻留增量缓存协调、CLI `--mode`/`--hybrid-threshold`、`examples/hybrid-host/`、`test_hybrid_execution.cpp`（32/32 单测 + 10/10 嵌入测试）及 [docs/v1.1.0-hybrid-benchmark.md](docs/v1.1.0-hybrid-benchmark.md)。 |
| **v1.1.1** | 显存预算复用（消除 33MP Vulkan OOM）、CPU 热算子加速、纯净安装与 CI | **已完成** | 实现 `device_memory_budget_bytes()` + 引用计数死缓存显存复用 + Hybrid 阶段缓冲 ping-pong 槽复用 + Vulkan WAR/RAW/WAW 屏障与 OOM 降级回退，彻底消除 33MP 未融合 10 项全算子 Vulkan OOM 且使 OpenCL 33MP 提速 **1.77x–2.11x**；优化 CPU `frequency_split` / `skin_smoothing` / `warp_bicubic` 提速 **1.20x–1.29x**（`< 1e-4` 一致性）；修复 `HybridCostModel` `FaceAnalysis` 计时污染；私有化 `portraitflow_lcms2` 实现零第三方文件泄露的纯净 `cmake --install`；新增 `vram_budget_and_multistage_reuse` 单测（33/33 + 10/10）、`.gitattributes`、GitHub Actions CI 与 [docs/v1.1.1-optimization-report.md](docs/v1.1.1-optimization-report.md)。 |

> **待外部条件说明（诚实边界）**：
> - **朋友现有软件宿主集成**（P3 零拷贝画布呈现）：引擎已实现 UI 完全解耦与设备驻留，实际嵌入式接入需对方提供 **宿主工程源码或插件/渲染接口定义（Qt Widget/Quick / OpenGL / Vulkan Swapchain 句柄传递规范）**。
> - **真实照片画质回归与主观验收**：当前全部自动化验证与基准基于程序生成合成人像图与合成 16-bit Bayer DNG；实际人像美颜肤质、边缘保真与色彩偏好的主观/PSNR-SSIM 回归需对方提供 **真实人像测试样片集（RAW/JPEG）及原算法预期对比输出**。

---

## 7. 后续与外部交接建议

1. **直接拉取可用**：克隆本仓库后按第 2 节命令即可在 Windows（MSVC 或 LLVM-MinGW + Ninja）一键拉取全部依赖并构建运行，无需额外环境配置。
2. **接入宿主软件（待外部条件）**：将宿主渲染纹理/设备队列与 `PortraitSession::render_preview(..., ensure_host=false)` 对接，即可完全消除预览档 D2H 开销（从 `~9.5 ms` 降至 `~2.9 ms` GPU-Only）。
3. **CPU 极致优化可选方向**：如后续需兼顾无独显老旧机器，可按 [docs/p4-halide-evaluation.md](docs/p4-halide-evaluation.md) 评估结论在 `cpu_backend.cpp` 内将 `SkinSmoothing` 改为分块内局部平面化 + SIMD（纯标准 C++，无需引入 Halide 依赖）。
