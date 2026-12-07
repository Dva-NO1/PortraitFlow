# PortraitFlow P4 阶段 Halide 深度计算优化评估报告

> **评估依据**：`ENGINE-SPEC.md` 第 6 章（P4：按需引入 Halide 等技术，突破剩余瓶颈，不强制更换后端）  
> **评估方法**：选取最重且兼具二维空间邻域归约（`5x5` 双边滤波）与逐像素高频非线性抑制的代表性算子 `SkinSmoothing`（`radius = 2`, `range_sigma = 0.08`, `strength = 0.60`, `detail_preserve = 0.65`, `skin_protect = 0.70`），在**完全隔离的会话临时环境**中用 **Halide 22.1.0** 实现并静态 AOT 编译（CPU Zen4 AVX-512、OpenCL、Vulkan 三个目标），并与现有 `PortraitFlow` 原生三后端在同一台机器、同一合成测试图与同一调度/内存 layout 下进行同口径实测对比（仅对比单算子，不篡改主仓库构建）。

---

## 1. 评估环境与 Halide 调度设计

- **硬件平台**：32 逻辑线程 AMD Zen4 架构 CPU（支持 AVX2 / AVX-512 / FMA）；`NVIDIA GeForce RTX 5060 Laptop GPU`（OpenCL 3.0 CUDA / Vulkan 1.4.329）。
- **测试规模**：
  - 预览档：`1920x1280`（2.46 MP，RGBA32F interleaved `37.5 MB/帧`，1 次预热 + 5 轮中位数）
  - 原尺寸档：`7008x4672`（32.74 MP，RGBA32F interleaved `499.6 MB/帧`，1 次预热 + 3 轮中位数）
- **Halide 22.1.0 实现细节**（`Target: x86-64-windows-tune_znver4-...-avx512_zen4-fma-no_asserts`）：
  - **CPU AOT**：`128x16` 输出块并发（`.tile().fuse().parallel()`），块内做交织到平面缓存在 L1（`low_planar.compute_at(out_low, tx).unroll(c).vectorize(x, 16)`），`5x5` 双边归约 `bilat.update(0).vectorize(x, 16)` 触发 16 路 AVX-512 SIMD 向量 `exp()` 运算，零拷贝直接读写 `PortraitFlow::ImageBuffer` 交织 RGBA32F 缓冲区。
  - **GPU AOT**：分别生成 `DeviceAPI::OpenCL` 与 `DeviceAPI::Vulkan` AOT 目标（`gpu_tile(16, 16)` + `reorder(c, xi, yi, xo, yo).unroll(c)`），通过 `halide_copy_to_device` 预上传输入并按 `GPU-Only`（含 `halide_device_sync`）与 `w/ D2H`（含 `halide_copy_to_host`）分别统计。

---

## 2. 真实同口径对比数据

### 2.1 CPU 路径：标量 C++ vs Halide Zen4 AVX-512 AOT

| 分辨率 | PortraitFlow CPU (`32` 线程标量 C++) | Halide 22.1.0 CPU AOT (`AVX-512`) | 速度比 (PF / Halide) | 数值误差（对比 PF CPU） |
| --- | ---: | ---: | ---: | --- |
| 预览档 `1920x1280` | `93.477 ms` | **`11.376 ms`** | **8.22x（Halide 更快）** | `max_abs = 0.000`（3 位小数，即 `< 5e-4`） |
| 原尺寸 `7008x4672` | `1014.766 ms` | **`93.713 ms`** | **10.83x（Halide 更快）** | `max_abs = 0.000`（3 位小数，即 `< 5e-4`） |

### 2.2 GPU 路径（NVIDIA RTX 5060）：原生 OpenCL / Vulkan vs Halide OpenCL / Vulkan AOT

| 分辨率 | 后端与实现 | GPU-Only (ms) | w/ D2H (ms) | 数值误差（`low` / `high` `max_abs`） | 结论对比 |
| --- | --- | ---: | ---: | --- | --- |
| **预览 `1920x1280`** | **PortraitFlow 原生 OpenCL** | **`0.893`** | **`6.691`** | `2.384e-07` / `4.470e-08` | **优于 Halide OpenCL（1.21x）与 Halide CPU（12.7x）** |
| 预览 `1920x1280` | Halide 22.1.0 OpenCL AOT | `1.080` | `6.944` | `2.384e-07` / `7.451e-08` | 慢于 PortraitFlow OpenCL |
| **预览 `1920x1280`** | **PortraitFlow 原生 Vulkan** | **`0.588`** | `10.087` | `2.384e-07` / `5.960e-08` | **全场最优 GPU 算力（比 Halide Vulkan 快 3.99x，比 Halide CPU 快 19.3x）** |
| 预览 `1920x1280` | Halide 22.1.0 Vulkan AOT | `2.345` | `1956.570` | `2.384e-07` / `7.451e-08` | 读回存在未缓存暂存/同步悬崖（慢 ~194x） |
| **原尺寸 `7008x4672`** | **PortraitFlow 原生 OpenCL** | **`14.572`** | **`92.150`** | `2.384e-07` / `4.470e-08` | **优于 Halide OpenCL（1.34x GPU-Only）** |
| 原尺寸 `7008x4672` | Halide 22.1.0 OpenCL AOT | `19.578` | `96.232` | `2.384e-07` / `5.960e-08` | 慢于 PortraitFlow OpenCL |
| **原尺寸 `7008x4672`** | **PortraitFlow 原生 Vulkan** | **`9.101`** | `174.374` | `2.384e-07` / `4.470e-08` | **全场最优 GPU 算力（比 Halide CPU 快 10.3x）** |
| 原尺寸 `7008x4672` | Halide 22.1.0 Vulkan AOT | `8577.618` | `12921.495` | `2.384e-07` / `5.960e-08` | Halide Vulkan 33MP 大图出现严重调度/同步退化 |

---

## 3. 架构评估与最终决策：**明确不接入 Halide 运行时 / AOT 后端**

依据 `ENGINE-SPEC.md`「**只有实测更快、收益明确且不牺牲工程可控性时才引入，否则明确不接入**」的口径，给出如下工程决策：

1. **主加速链路（OpenCL / Vulkan GPU）无需 Halide，原生实现更快更可控**：
   - PortraitFlow 的默认交互与导出主路径运行在 Vulkan / OpenCL GPU 上：在预览档 `SkinSmoothing` 上，原生 Vulkan 仅需 **`0.588 ms`**、原生 OpenCL 仅需 **`0.893 ms`**，**全部实测快于 Halide OpenCL（`1.080 ms`）与 Halide Vulkan（`2.345 ms`）**；在 33MP 全图上，原生 Vulkan **`9.101 ms`** / OpenCL **`14.572 ms`** 同样全面领先 Halide GPU，且避开了 Halide Vulkan 在 33MP 与 D2H 上的性能悬崖。
   - 原生 GPU 后端已具备与 `ComputeGraph` 深度耦合的细粒度特性（按阶段单次 `VkPipelineBarrier`、显存池复用、零中间读回、`HOST_CACHED` 分块暂存回读、`clEnqueueReadBufferRect` / `vkCmdCopyBuffer` 局部 ROI、`VkQueryPool` 硬件时间戳、`enable_fusion` 多节点自动 Kernel 融合），引入 Halide 独立 GPU 运行时反而会破坏显存统一池化与单条命令队列流水线。
2. **构建便携性与好友拉取可复现性考量**：
   - Halide AOT 生成期依赖 `67+ MB` 含全套 LLVM 的二进制发行包及外部代码生成器管线，且其 Windows 预编译目标包含 MSVC CRT 符号依赖（`__chkstk` / `_fltused`），与本工程「纯标准 C++17 + CMake `FetchContent` 一键拉取即可编译、不绑定特定编译器 ABI 或庞大外部 SDK」的目标冲突。
3. **CPU 评估副产品收获（仅保留算法优化启示，不引入 Halide 依赖）**：
   - Halide CPU 实测之所以达到 `10.83x`（`93.71 ms` vs `1014.77 ms`），原因在于两点：**分块内先将交织 RGBA 转为局部 L1 平面布局**，以及 **16 路 SIMD 向量化 `exp()`**，与调度 DSL 框架本身无关。
   - 若未来面向无可用独立 GPU 的纯 CPU 老旧设备需要进一步压低 `SkinSmoothing` 耗时，可在现有 `cpu_backend.cpp` 内直接用标准 C++17 块内平面化缓存行（SoA tile）实现同等思路，无需把 Halide 运行时强绑进工程。
