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
