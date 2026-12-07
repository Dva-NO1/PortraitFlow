# PortraitFlow P0 关键路径分段计时与瓶颈分析报告

> 对应文档：`ENGINE-SPEC.md` 第 4.4 节与第 6 章（P0 性能工程与瓶颈分析）  
> 数据来源：[benchmark-results.md](benchmark-results.md) Table 1–5（基于程序生成的合成人像图，非真实照片画质验收）  
> 实测平台：32 逻辑线程 CPU；`NVIDIA GeForce RTX 5060 Laptop GPU`（26 CUs，8150 MB VRAM，OpenCL 3.0 CUDA）

---

## 1. 分段计时口径说明

`ComputeGraph::execute()` 对每次图求值记录 6 个互斥时间分量，并与 `ExecutionStats::total_ms` 对齐（已在单测 `graph/p0_segmented_timing_accounting` 验证）：

- **H2D (`h2d_ms`)**：`ensure_device` 将主机缓冲区首次上传至设备显存的耗时。
- **Compute (`compute_ms`)**：非合成节点的算子调度/计算纯耗时（已扣除非合成节点内触发的 H2D/D2H/Sync 传输耗时）。
- **Composite (`composite_ms`)**：`FrequencyMergeNode` 等合成节点的纯计算/派发耗时。
- **Sync Wait (`sync_wait_ms`)**：节点图完成后在回读之前调用 `backend.synchronize()`（OpenCL `clFinish`）等待异步队列排空的时间。
- **D2H (`d2h_ms`)**：`ensure_host` / `ensure_host_region` 将最终输出从显存回读到主机内存的 PCIe 传输耗时（含局部 ROI `clEnqueueReadBufferRect`）。
- **Overhead (`graph_overhead_ms`)**：拓扑裁剪、ROI/Halo 反推、缓存命中检查及输出缓冲宿主侧按需分配开销。
- **GPU Kernel HW (`gpu_kernel_ms`)**：基于 `CL_QUEUE_PROFILING_ENABLE` + `clGetEventProfilingInfo` 采集的设备端硬件核函数执行总时长。

---

## 2. 本机关键路径拆分与瓶颈定位（基于 Table 5 实测数据）

### 2.1 OpenCL GPU 路径：PCIe D2H 回读与未池化宿主按需分配是首要端到端瓶颈

1. **交互预览（1920x1280，3 项效果）**：
   - 稳态全量计算 `10.21 ms` 中，纯计算（Compute `3.82 ms` + Composite `0.706 ms`，GPU 硬件 Kernel `3.82 ms`）仅占 **44.3%**，而 `D2H = 5.22 ms`（37.5 MB RGBA32F 回读）占 **51.1%**。
   - 仅调末节点增量重算时（`6.43 ms`），GPU 计算与合成仅需 `0.755 + 0.649 = 1.40 ms`（GPU-Only `1.32 ms`），但 **`D2H = 4.98 ms` 占总耗时的 77.4%**。
   - **结论**：GPU 核心算力已远超实时门槛（1.3–4.1 ms），若上层画布支持 GPU 纹理直显（P3），预览滑块可进一步从 ~6.4–10.2 ms 降至 ~1.3–4.1 ms。

2. **33MP 全尺寸导出（7008x4672，499.6 MB RGBA32F）**：
   - 稳态全量耗时 `136.29 ms`：GPU 计算 + 合成合计 `67.77 ms`（硬件 Kernel `51.43 ms`），**`D2H = 61.47 ms` 占 45.1%**；
   - 同时发现 **`Overhead = 16.95 ms`**（对比 `Steady GPU-Only` 仅 `1.15 ms`）。根因：`ensure_host` 对 `device_only` 最终输出调用 `ImageBuffer::allocate_host_memory()` 触发约 500 MB 的操作系统大块内存分配/缺页清零，并在下一轮缓存失效时释放。该发现将在后续 P3 资源管理优化中改为最终输出缓冲走 `HostBufferPool` 复用，或在传输路径使用 pinned/pooled host buffer。

3. **100% 原像素 ROI（1280x720 on 7008x4672）**：
   - **稳态已实现真局部加速**：借助 `clEnqueueReadBufferRect` 仅回读 `14.1 MB`（对比全图 `499.6 MB`），稳态耗时从 `136.29 ms` 降至 **`7.44 ms`**（GPU-Only `1.93 ms`，增量 GPU-Only `0.581 ms`）。
   - **冷缓存异常瓶颈定位**：ROI 冷缓存首次耗时高达 `147.76 ms`（其中 `H2D = 49.85 ms`，`Sync Wait = 78.86 ms`）。原因有两个：
     1. 首次 `ensure_device(*src)` 仍将整张 `499.6 MB` 原图上传显存（`~50 ms`），即使当前仅查看 `1280x720` ROI；
     2. 首次分配多张 `499.6 MB` 级全尺寸设备缓冲区（`low`/`high`/`tmp`），在 NVIDIA WDDM 驱动下触发显存物理驻留提交延迟（`Sync Wait = 78.86 ms`）。后续换片进入热源图或稳态后该开销归零。

4. **多效果扩展性与未融合 Kernel 读写放大**：
   - 在 15 项扩展性模拟中，OpenCL（`1920x1280`）从 `1` 项 `10.01 ms` 增至 `15` 项 `26.57 ms`（边际耗时约 `~1.18 ms/eff`）；在 P0 中每个算子仍为独立 `clEnqueueNDRangeKernel` 派发并对 `low`/`high` 缓冲区做完整显存读写。若在 P1.5 后续引入像素级算子融合，可进一步压缩多次中间显存往返带宽。

### 2.2 CPU 路径：33MP 全尺寸与双边滤波算力瓶颈

1. **预览（1920x1280）**：稳态 `59.21 ms`（Compute `55.35 ms` + Composite `3.81 ms`），调度开销仅 `0.044 ms`。主要耗时集中在 `SkinSmoothing`（每像素 $5\times 5$ 双边滤波，单次全图 `~43 ms`）与高斯可分离分频；纯增量调节末节点 `Hydration` 仅需 `8.72 ms`。
2. **33MP 导出（7008x4672）**：稳态 `832.64 ms`（Compute `637.71 ms` + Composite `194.88 ms`），超过 800 ms 线；切到 OpenCL GPU 后（含 500 MB D2H）降至 `136.29 ms`（**6.11x 提速**）。

---

## 3. 基于 P0 数据的后续阶段优先级指导

1. **P1**：补齐 Vulkan Compute 后端，接入同一套 `PhaseTimingStats` 分段计时（含 Vulkan Timestamp Query 或队列同步分段），与 CPU / OpenCL 做同口径三端基准与误差对齐。
2. **P1.5–P2**：落地像素级算子融合（降低多效果链中间显存带宽与 Kernel 派发数），补齐色彩组 4 算子、网格形变引擎 + 3 几何算子、真实图像/RAW 解码与人脸检测。
3. **P3**：解决 P0 定位到的两个传输/内存瓶颈——最终输出宿主内存池化（消除 500 MB 导出 ~17 ms 分配/缺页抖动）与 GPU-Resident/异步调度架构（避免预览路径频繁全帧 D2H 阻塞互动）。
