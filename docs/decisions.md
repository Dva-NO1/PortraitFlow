# PortraitFlow 自主工程决策记录

本文件记录开发过程中遵循项目默认原则（**便携优先、真实实现优先于占位、可复现构建优先于本机便利**）作出的全部自主技术决策与依据。

---

## 全局与工具链决策

1. **便携式编译工具链选择（LLVM-MinGW UCRT x86_64）**
   - **背景**：本机已有 `CMake 4.0.3` 与 `Ninja 1.12.1`（`C:\Espressif\tools`），但未安装 Windows x64 宿主 C++17 编译器（`cl.exe` / `g++` / `clang++`）。
   - **决策**：下载便携版 `LLVM-MinGW (clang 23.1.7, x86_64-w64-windows-gnu UCRT)` 至会话 scratch 目录进行本机编译与实测，不做系统安装、不改注册表、不把编译器放进仓库。
   - **可复现性保障**：仓库 `CMakeLists.txt` 保持纯标准 C++17，不写死任何本机私有路径；所有第三方源码依赖均由 CMake `FetchContent` 自动获取，朋友机器使用 MSVC / Clang / MinGW-w64 均可直接构建。

2. **GPU 基准与计算优先策略**
   - **背景**：本机同时具备 `NVIDIA GeForce RTX 5060 Laptop GPU`（OpenCL 3.0 CUDA / Vulkan 1.4 驱动）与 `AMD Radeon(TM) 610M` 核显。
   - **决策**：后端设备枚举默认按独立显卡 > 核显（NVIDIA > AMD > Intel > CPU）打分选择，确保实测性能真实反映独立 GPU 算力。

---

## Stage P0 决策（2026-12-07）

1. **分段计时队列同步顺序调整**
   - **决策**：在 `ComputeGraph::execute()` 中，将 `backend.synchronize()` 置于 `backend.ensure_host()` / `ensure_host_region()` **之前**执行。
   - **原因**：原先阻塞式 `clEnqueueReadBuffer(..., CL_TRUE)` 在 `synchronize()` 前执行，会导致读回调用隐式等待前置 Kernel 完成，把设备计算等待时间混入 `d2h_ms`。先 `synchronize()` 再读回可将 `sync_wait_ms` 与纯 PCIe `d2h_ms` 清晰拆开，同时仅在队列排空阶段触发一次同步，不破坏图内节点的异步流水线执行。

2. **OpenCL 硬件 Kernel 计时方案（`CL_QUEUE_PROFILING_ENABLE`）**
   - **决策**：在 `opencl_loader.hpp` 中可选动态加载 `clGetEventProfilingInfo` 与 `clReleaseEvent`，优先以 `CL_QUEUE_PROFILING_ENABLE` 创建命令队列，若驱动不支持则自动回退至 `0`。
   - **原因**：可在几乎零额外同步开销的情况下于 `synchronize()` 时一次性采集所有 Kernel 的硬件纳秒级执行时长（`gpu_kernel_ms`），清晰区分主机派发耗时与真实 GPU 执行耗时。

3. **P0 只测不改的边界控制**
   - **决策**：P0 阶段通过分段计时定位出「33MP 导出 `ensure_host` 触发约 500 MB 裸内存分配导致 `~17 ms` Overhead」以及「100% ROI 冷缓存整图 H2D 上传」两项瓶颈，本阶段仅在 [p0-bottleneck-analysis.md](p0-bottleneck-analysis.md) 忠实记录数据与成因，不提前混入 P3 内存/流式改造，保证各阶段演进与基准前后可对比。

---

## Stage P1 决策（2026-12-07）

1. **Vulkan 头文件与 SPIR-V 着色器可复现构建方案**
   - **背景**：本机未安装完整 Vulkan SDK，且不得要求所有拉取仓库的开发者本地必须预装 `glslc` 或 `vulkan-1.lib`。
   - **决策**：
     - 在 `CMakeLists.txt` 中优先查找本机 `VulkanHeaders` / `VULKAN_SDK`，未找到时通过 `FetchContent` 自动获取官方 `KhronosGroup/Vulkan-Headers` (`vulkan-sdk-1.4.341.0`)；
     - 运行时通过 `src/backend/vulkan_loader.hpp` (`VK_NO_PROTOTYPES=1`) 动态加载系统 `vulkan-1.dll` / `libvulkan.so.1`，消除链接期 SDK 依赖；
     - 7 个 `.comp` 计算着色器源码全部保留在 `src/backend/shaders/`，由会话 scratch 中的官方 `glslang 16.7.0` (`-V --target-env vulkan1.2 --spirv-val -O`) 编译校验后，打包生成随仓库分发的标准 C++17 SPIR-V 字节码头文件 `vulkan_spv_shaders.hpp`，使克隆仓库的任意环境无需本地安装 `glslc` 即可直接构建并运行真实 Vulkan Compute。

2. **Vulkan Staging `HOST_CACHED` 内存选型与按阶段内存屏障**
   - **背景**：首轮 Vulkan 基准实测发现，默认选用无缓存写合并内存（`HOST_VISIBLE | HOST_COHERENT`）进行 D2H CPU `memcpy` 时，1920x1280 回读耗高达 `181 ms`（33MP 高达 `2283 ms`）；同时在 532 个互不重叠图块间逐块插入 `vkCmdPipelineBarrier` 会导致 GPU 流水线反复排空。
   - **决策**：
     - Staging 缓冲优先申请 `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`（回退 `HOST_VISIBLE | HOST_CACHED` 配合显式 Flush/Invalidate）；
     - 同一算子内所有互不重叠的 `Tile` 共享同一套 `VkDescriptorSet` 与 `VkPipeline` 绑定，仅在跨算子/跨 Pass 边界插入一次 `SHADER_WRITE -> SHADER_READ | SHADER_WRITE` 屏障。
   - **实测效果**：1920x1280 预览 D2H 从 `181 ms` 降至 `8.3 ms`（约 **21.8x**），1920x1280 GPU 驻留全量算力达到 `3.13 ms`（增量末节点 `1.17 ms`）。


---

## Stage P2 决策（2026-12-07）

1. **轻量纯 C++ CNN 人脸检测选型（`ShiqiYu/libfacedetection` vs 完整 OpenCV）**
   - **背景**：P2 阶段需提供真实可运行的人脸关键点检测（`FaceAnalysisNode`），同时工程必须保持对好友环境友好、无需预装庞大系统级 SDK。
   - **决策**：通过 CMake `FetchContent` 自动拉取并静态编译纯 C++17 零外部依赖的 `ShiqiYu/libfacedetection`（`master`，启用 AVX2 SIMD 加速，以 `SOURCE_SUBDIR cmake_disabled` 绕过其旧版 `cmake_minimum_required(2.8.12)` 与 CMake 4.0 兼容性冲突并自动生成 `facedetection_export.h`），内置预训练 CNN 权重直接输出人脸框与 5 个面部特征点（双眼、鼻尖、左右嘴角），再由引擎几何拟合扩展出下颌线轮廓、面部椭圆蒙版、苹果肌红润蒙版与肤色选区蒙版；同时保留显式 `landmarks` / `mask` 输入端口与合成关键点生成器。
   - **权衡说明**：未强行拉取体积庞大且需额外权重文件管理的完整 OpenCV；若未来宿主软件有更细粒度（如 68/106 点或头发分割网络），可直接经 `"landmarks"` / `"skin_mask"` / `"cheek_mask"` 端口无缝替换，无需改动下游几何/色彩算子。

2. **静态 `LibRaw` 集成与 RAW/DNG 测试路径**
   - **背景**：需要真实 RAW 显影能力且不依赖系统预装 DLL 或本机私有路径。
   - **决策**：通过 `FetchContent` 拉取 `LibRaw 0.22.3` 静态构建（过滤 Upstream 未编入 `Makefile.am` 的占位文件 `postprocessing_ph.cpp` 与 `preprocessing_ph.cpp` 并启用 `_USE_MATH_DEFINES` 兼容严格 C++17 MinGW UCRT），配合 `libtiff 4.7.1` 与单头 `stb_image`/`stb_image_write` 统一接入 `load_image_file` / `save_image_file`；并提供 `write_synthetic_bayer_dng` 写出合规 16-bit RGGB Bayer DNG 用于端到端 CI 验证。

3. **通用控制点位移场 + Catmull-Rom 双三次几何形变内核**
   - **决策**：`FaceSlim`、`FacialFeature`（大眼/瘦鼻/微笑）、`BodySlim` 共用一套基于 Wendland C2 紧支径向基反推采样 + 16 邻域 Catmull-Rom 双三次插值的 GPU/CPU 统一形变内核，控制点通过 64x1 RGBA32F `"landmarks"` 纹理端口在图内传递以保持 `Node`/`ComputeGraph` 无特例统一缓存语义。

4. **色彩蒙版严格选区语义与算子融合默认策略**
   - **决策**：
     - 当色彩算子绑定了显式 `"mask"` 端口时，选区外（`mask == 0`）严格保持零修改，内部由 `skin_protect` 调节对非肤色区域的保护；auto preset 下 `Brightening` 默认不绑定 `skin_mask` 以保留全画幅阴影提亮能力，同时保留 `"mask"` 端口供外部区域精调；
     - `ExecuteOptions::enable_fusion` 默认保持 `false` 以保留交互滑块级细粒度增量缓存命中（逐节点精确失效），在批量/多效果非交互场景可通过 `enable_fusion = true` 自动将连续无蒙版频率算子（含可选 `FrequencyMerge`）和连续色彩算子分别融合为单 Kernel Dispatch。

---

## Stage P3 决策（2026-12-07）

1. **静态 `Little-CMS (lcms2 2.20)` 色彩管理 + PNG/JPEG/TIFF 原生 ICC 嵌入选型**
   - **决策**：通过 CMake `FetchContent` 拉取 `mm2/Little-CMS`（`lcms2.20`）并链接静态目标 `lcms2_static`（不依赖动态 `liblcms2.dll`），所有图内运算严格保持在 `LinearSRGB` 浮点空间；编码端利用 `stb_image_write` 内置的 `stbi_zlib_compress`（PNG `iCCP` 块）及标准 JPEG `APP2 ICC_PROFILE` 分段、TIFF `TIFFTAG_ICCPROFILE` 完成真实 ICC 读写。
   - **原因**：保证朋友拉取仓库后无需额外安装 `libpng`/`libjpeg`/`liblcms2` 系统包即可获得完整端到端 Display P3 / sRGB ICC 工作流。

2. **纯内部 `nlohmann/json` 会话持久化边界**
   - **决策**：仅在 `src/session/session_io.cpp` 私有包含 `<nlohmann/json.hpp>`，公共头文件 `include/portraitflow/session_io.hpp` 仅暴露纯 C++17 类型，保存全部节点参数、开关、色彩空间与显式关键点。

3. **`HostBufferPool::ensure_host_backing` 消除 P0 33MP 裸分配开销**
   - **背景**：P0/P2 数据表明，GPU 路径下最终输出缓冲默认 `DeviceOnly`，在 `ensure_host()` 时才调用 `_aligned_malloc`（33MP ~500 MB），引发 `~17–28 ms` 的 OS 页分配与缺页清零 `Overhead`。
   - **决策**：新增 `ImageBuffer::attach_host_memory` 与 `HostBufferPool::ensure_host_backing`，在图执行读回前优先从 `host_pool` 挂载预提交主机缓冲块；实测 33MP 稳态 `graph_overhead_ms` 在 OpenCL 上降至 `1.60 ms`、Vulkan 上降至 `0.122 ms`。

4. **L1/L2/L3 多级缓存（Spec 4.3 依赖版本化）与优先级抢占调度器**
   - **决策**：上游曝光（`Brightening`）与几何形变通过 `invalidate_upstream_dependency` 递增 `upstream_revision` 并清空对应 L2 分析缓存，同时 L3 slot 记录最新修订号主动拒绝过期读写（`l3_stale_rejects`），而下游美颜调整（磨皮/质感/水润/肤色/美白/红润）完整保留 L1 与 L2；`AsyncTaskScheduler` 对 `InteractivePreview > Thumbnail > BatchExport` 实施严格优先级队列 + `supersede_key` 拖拽覆盖取消。

---

## Stage P4 决策（2026-12-07）

1. **Halide 22.1.0 评估结论：明确不接入 Halide 运行时或 AOT 后端**
   - **实测依据**：选用重型空间邻域算子 `SkinSmoothing`（`5x5` 双边滤波 + 高频瑕疵抑制）在会话临时目录进行同口径 AOT 对比：
     - CPU 上 Halide AVX-512（`11.38 ms` @ 1920x1280 / `93.71 ms` @ 33MP）虽比标量 C++ CPU 快 `8.2x–10.8x`；
     - 但在引擎实际主用的 GPU 后端上，**PortraitFlow 原生 Vulkan (`0.588 ms` / `9.10 ms`) 与原生 OpenCL (`0.893 ms` / `14.57 ms`) 全部快于 Halide OpenCL (`1.080 ms` / `19.58 ms`) 与 Halide Vulkan (`2.345 ms` / `8577.6 ms`)**，且 Halide Vulkan 出现严重的 33MP 与 D2H（`1956 ms` / `12921 ms`）性能悬崖。
   - **决策理由**：遵循 `ENGINE-SPEC.md` P4「按需评估、不强制更换后端」准则，保留原生 CPU / OpenCL / Vulkan 三后端统一架构，不引入 Halide 二进制与 LLVM/CRT ABI 依赖，仅在 [p4-halide-evaluation.md](p4-halide-evaluation.md) 记录 CPU 块内平面化 SIMD 优化思路供未来纯 CPU 场景按需参考。

2. **全独立洁净构建验收边界**
   - **决策**：在最终交接前对仓库执行全源码私人路径审计，并在完全隔离的全新克隆目录从零运行 `FetchContent` 拉取、构建、`28` 项 CTest、`portraitflow_demo`、`portraitflow_batch` 与 PE DLL 导入检查（完整记录于 [clean-build-verification.md](clean-build-verification.md)）；将缺乏外部工程源码与真实照片样片的两项（「宿主应用集成」与「实拍样片画质对比验收」）在 README 诚实列为「待外部条件」。
