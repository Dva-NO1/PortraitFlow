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

