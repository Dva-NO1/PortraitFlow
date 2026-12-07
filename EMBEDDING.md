# PortraitFlow（映盒布丁）宿主集成指南（v1.1.1）

本文档面向需要将 **PortraitFlow** 非破坏性人像图像处理引擎嵌入到现有桌面/服务端/插件宿主软件中的 C/C++ 开发者，涵盖构建安装、CMake / `pkg-config` 接入、C11 ABI 与 C++17 RAII 用法、零接管像素视图、宿主回调注入、线程安全契约及二进制兼容规范。

---

## 1. 嵌入式架构与隔离边界

自 `v1.0.1` 起（在 `v1.1.x` 中保持 ABI v1 完全向后兼容），PortraitFlow 提供两层稳定公共接入面：

1. **纯 C11 稳定 ABI**（[`include/portraitflow/export.h`](include/portraitflow/export.h) + [`include/portraitflow/c_api.h`](include/portraitflow/c_api.h)）：
   - 仅依赖 `<stddef.h>` 与 `<stdint.h>`，无 C++ 标准库 ABI 暴露，跨编译器（MSVC / Clang / GCC / MinGW）及 FFI（Rust / C# / Python ctypes / Swift 等）二进制安全。
   - 共享库默认开启隐藏符号可见性（`-fvisibility=hidden` + `VISIBILITY_INLINES_HIDDEN` / Windows `__declspec(dllexport)`），**仅导出 30 个 `PF_API` 函数符号**。
2. **纯头文件 C++17 RAII 封装**（[`include/portraitflow/embed.hpp`](include/portraitflow/embed.hpp)）：
   - 严格仅包含 `"portraitflow/c_api.h"` 与 C++17 STL 头文件，**不引入任何内部引擎头文件**，不泄露 `ComputeGraph`、`ImageBuffer`、`nlohmann::json` 或第三方库类型。
   - 宿主工程只需配置公开头文件路径 `include/`，严禁依赖或包含仓库 `src/` 目录。

> 完整外部宿主可编译工程参见基础示例 [`examples/minimal-host/`](examples/minimal-host/) 与三模式混合调度示例 [`examples/hybrid-host/`](examples/hybrid-host/)。

---

## 2. 构建与安装引擎

### 2.1 Shared + Static 双产物机制

`CMakeLists.txt` 默认开启 `PORTRAITFLOW_BUILD_SHARED=ON`，一次构建同时产出：

| CMake Target | 别名 / 导入目标 | 输出产物（Windows MSVC / MinGW） | 输出产物（Linux） | 用途 |
| --- | --- | --- | --- | --- |
| `portraitflow` | `PortraitFlow::portraitflow` | `PortraitFlow.dll` + `PortraitFlow.lib` / `libPortraitFlow.dll` + `libPortraitFlow.dll.a` | `libPortraitFlow.so.1.1.1`（`SONAME` `1`） | **推荐**宿主动态集成（隔离内部依赖与符号） |
| `portraitflow_static` | `PortraitFlow::portraitflow_static`（内部别名 `PortraitFlow::PortraitFlow`） | `PortraitFlowStatic.lib` / `libPortraitFlowStatic.a` | `libPortraitFlowStatic.a` | 内部 CLI/测试或需要静态链接的场景 |

若显式传入 `-DPORTRAITFLOW_BUILD_SHARED=OFF`，则仅生成静态库目标 `PortraitFlow::portraitflow`（输出名为 `PortraitFlow`），且 `PF_API` 自动展开为空（无 `dllimport` 修饰）。

第三方源码依赖（`Vulkan-Headers`、`stb`、`libtiff`、`LibRaw`、`libfacedetection`、`lcms2`、`nlohmann/json`）均通过 CMake `FetchContent` 自动拉取并**静态编译合入** PortraitFlow，运行时无额外第三方 DLL 依赖，`cmake --install` 安装前缀内**零第三方头文件/静态库/`.pc` 文件泄露**（GPU 驱动 `OpenCL.dll` / `vulkan-1.dll` 仍按需动态加载，环境缺失时自动回退 CPU 后端）。

### 2.2 构建与安装命令

#### Windows（Clang / MinGW-w64 + Ninja）

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
cmake --build build -j
cmake --install build --prefix C:\opt\PortraitFlow
```

#### Windows（Visual Studio 2022 MSVC）

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
cmake --install build --config Release --prefix C:\opt\PortraitFlow
```

#### Linux（GCC / Clang + Ninja）

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix /opt/portraitflow
```

> 可按需追加 `-DPORTRAITFLOW_BUILD_TESTS=OFF -DPORTRAITFLOW_BUILD_BENCH=OFF -DPORTRAITFLOW_BUILD_EXAMPLES=OFF` 仅构建与安装库产物。

### 2.3 安装目录结构

执行 `cmake --install build --prefix <PREFIX>` 后，安装树结构如下：

```text
<PREFIX>/
├── bin/                                    # Windows 下动态库 DLL（如 libPortraitFlow.dll / PortraitFlow.dll）
├── include/
│   └── portraitflow/
│       ├── export.h                        # 版本宏、ABI 版本号、PF_API 导出宏
│       ├── c_api.h                         # 纯 C11 稳定嵌入接口（30 个 PF_API 函数）
│       ├── embed.hpp                       # C++17 Header-only RAII 封装
│       └── ...                             # 核心 C++ 头文件
└── lib/                                    # 部分 Linux 发行版可能为 lib64/
    ├── libPortraitFlow.so* / PortraitFlow.lib / libPortraitFlow.dll.a
    ├── libPortraitFlowStatic.a / PortraitFlowStatic.lib
    ├── cmake/PortraitFlow/
    │   ├── PortraitFlowConfig.cmake
    │   ├── PortraitFlowConfigVersion.cmake # SameMajorVersion 兼容策略
    │   └── PortraitFlowTargets.cmake       # 导出 PortraitFlow::portraitflow / portraitflow_static
    └── pkgconfig/
        └── portraitflow.pc                 # pkg-config 描述文件
```

> **Windows 运行时 DLL 提示**：宿主程序动态链接 `PortraitFlow::portraitflow` 时，请确保 `<PREFIX>/bin/` 下的 `PortraitFlow` DLL（以及在使用 MinGW 构建时对应的工具链运行时 DLL，如 `libc++.dll` / `libunwind.dll`）位于宿主可执行文件同目录或系统 `PATH` 中。

---

## 3. 下游工程接入方式

### 3.1 方式一：CMake `find_package(PortraitFlow 1.0)` / `find_package(PortraitFlow 1.1)`（推荐）

由于 CMake 包版本校验采用 `SameMajorVersion` 策略：
- **现有宿主兼容**：使用 `find_package(PortraitFlow 1.0 CONFIG REQUIRED)` 可继续无缝匹配 `v1.1.x` 安装包，无需改动已有工程脚本。
- **要求 v1.1.0 特性**：若宿主使用三模式调度或混合统计接口（`pf_execution_mode_t`、`pf_hybrid_stats_t`、`embed::ExecutionMode`、`embed::HybridStats`），推荐声明 `find_package(PortraitFlow 1.1 CONFIG REQUIRED)` 以确保不会链接到低于 `1.1.0` 的安装版本（示例工程见 [`examples/hybrid-host/`](examples/hybrid-host/)）。

在宿主项目的 `CMakeLists.txt` 中：

```cmake
cmake_minimum_required(VERSION 3.16)
project(my_photo_editor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PortraitFlow 1.1 CONFIG REQUIRED)

add_executable(my_photo_editor main.cpp)
target_link_libraries(my_photo_editor PRIVATE PortraitFlow::portraitflow)
```

配置宿主项目时通过 `CMAKE_PREFIX_PATH` 指定 PortraitFlow 安装路径：

```powershell
cmake -S examples/minimal-host -B build-host -G Ninja -DCMAKE_PREFIX_PATH="C:/opt/PortraitFlow"
cmake --build build-host -j

# 或构建并运行 v1.1.0 三模式 / HYBRID 外部宿主示例：
cmake -S examples/hybrid-host -B build-hybrid-host -G Ninja -DCMAKE_PREFIX_PATH="C:/opt/PortraitFlow"
cmake --build build-hybrid-host -j
```

> 若宿主希望动态库自动使用 `PORTRAITFLOW_SHARED` 导入宏，无需手动定义任何宏——`PortraitFlow::portraitflow` 的 `INTERFACE_COMPILE_DEFINITIONS` 已自动携带 `PORTRAITFLOW_SHARED`。

### 3.2 方式二：`pkg-config portraitflow`

适用于 Makefile、Meson、Autotools、自定义构建脚本或直接命令行编译（Linux / macOS / MSYS2-MinGW）：

```bash
export PKG_CONFIG_PATH="/opt/portraitflow/lib/pkgconfig:$PKG_CONFIG_PATH"

# 查看编译与链接参数（PORTRAITFLOW_BUILD_SHARED=ON 时自动包含 -DPORTRAITFLOW_SHARED）
pkg-config --cflags --libs portraitflow

# 直接编译 C11 宿主程序
cc -std=c11 host.c $(pkg-config --cflags --libs portraitflow) -o host_c

# 直接编译 C++17 宿主程序
c++ -std=c++17 host.cpp $(pkg-config --cflags --libs portraitflow) -o host_cpp
```

> 注：以 `PORTRAITFLOW_BUILD_SHARED=ON` 安装时，`portraitflow.pc` 对应链接动态库 `-lPortraitFlow` 并注入 `-DPORTRAITFLOW_SHARED`。若需要纯静态构建以便通过 `pkg-config` 静态链接，请在编译 PortraitFlow 时使用 `-DPORTRAITFLOW_BUILD_SHARED=OFF` 安装。

---

## 4. 最小宿主集成示例

### 4.1 完整 C++17 RAII 示例（`portraitflow/embed.hpp`）

以下示例完整演示了版本查询、宿主日志与取消进度注入、加载 `P2Portrait` 预设、调节参数、处理图像并获取耗时统计（完整可执行示例工程见 [`examples/minimal-host/main.cpp`](examples/minimal-host/main.cpp)）：

```cpp
#include <portraitflow/embed.hpp>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    namespace pf = portraitflow::embed;

    std::cout << "PortraitFlow v" << pf::version_string()
              << " (ABI v" << pf::abi_version() << ")\n";

    try {
        pf::ContextOptions opts;
        opts.backend = pf::BackendKind::Auto;  // Vulkan -> OpenCL -> CPU 自动选择
        opts.tile_size = 256;
        opts.enable_fusion = false;
        opts.log_callback = [](pf::LogLevel level, const char* msg) {
            if (level >= pf::LogLevel::Warn) {
                std::cerr << "[PortraitFlow] " << (msg ? msg : "") << "\n";
            }
        };
        opts.progress_callback = [](float progress, const char* stage) -> bool {
            (void)progress;
            (void)stage;
            return false;  // C++ 封装约定：false = 继续，true = 取消
        };

        pf::Context ctx(opts);
        std::cout << "Active backend: " << ctx.backend_info() << "\n";

        // 加载 P2 预设人像管线（5 个效果，开启共享频率基与 CNN 人脸分析）
        ctx.load_preset_graph(pf::PresetKind::P2Portrait, 5, true, true);
        ctx.set_param("SkinSmoothing", "strength", 0.65f);

        constexpr int32_t W = 320;
        constexpr int32_t H = 240;
        std::vector<uint8_t> src_rgba(static_cast<size_t>(W) * H * 4u, 180u);
        std::vector<uint8_t> dst_rgba(static_cast<size_t>(W) * H * 4u, 0u);

        pf::ImageView input;
        input.data = src_rgba.data();
        input.width = W;
        input.height = H;
        input.stride_bytes = 0;  // 0 表示紧凑排列 (W * 4)
        input.format = pf::PixelFormat::Rgba8Unorm;
        input.color_space = pf::ColorSpace::Srgb;

        pf::ImageMutView output;
        output.data = dst_rgba.data();
        output.width = W;
        output.height = H;
        output.stride_bytes = 0;
        output.format = pf::PixelFormat::Rgba8Unorm;
        output.color_space = pf::ColorSpace::Srgb;

        pf::ProcessOptions proc_opts;
        proc_opts.preview_mode = false;

        ctx.process(input, output, proc_opts);

        const pf::ProcessStats stats = ctx.last_stats();
        std::cout << "Done in " << stats.total_ms << " ms ("
                  << stats.nodes_executed << "/" << stats.nodes_total << " nodes)\n";
    } catch (const pf::Error& e) {
        std::cerr << "PortraitFlow error [" << pf::status_name(e.status())
                  << "]: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```

### 4.2 完整纯 C11 最小宿主示例（`portraitflow/c_api.h`）

```c
#include <portraitflow/c_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void host_log(void* user_data, pf_log_level_t level, const char* msg) {
    (void)user_data;
    if (level >= PF_LOG_WARN) {
        fprintf(stderr, "[PF:%d] %s\n", (int)level, msg ? msg : "");
    }
}

static int host_progress(void* user_data, float progress_0_1, const char* stage) {
    (void)user_data;
    (void)progress_0_1;
    (void)stage;
    return 0; /* C ABI 约定：0 = 继续，非 0 = 取消 (PF_STATUS_CANCELLED) */
}

int main(void) {
    int maj = 0, min = 0, pat = 0;
    pf_version_numbers(&maj, &min, &pat);
    printf("PortraitFlow %s (%d.%d.%d), ABI=%u\n",
           pf_version_string(), maj, min, pat, pf_abi_version());

    if (pf_abi_version() != PORTRAITFLOW_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch!\n");
        return 1;
    }

    pf_context_options_t opts;
    pf_context_options_init(&opts);
    opts.backend = PF_BACKEND_AUTO;
    opts.tile_size = 256;
    opts.log_fn = host_log;
    opts.progress_fn = host_progress;

    pf_context_t* ctx = NULL;
    pf_status_t st = pf_context_create(&opts, &ctx);
    if (st != PF_STATUS_OK || !ctx) {
        fprintf(stderr, "Create context failed: %s\n", pf_status_name(st));
        return 1;
    }

    printf("Backend: %s\n", pf_context_backend_info(ctx));

    st = pf_context_load_preset_graph(ctx, PF_PRESET_P2_PORTRAIT, 5, 1, 1);
    if (st != PF_STATUS_OK) {
        fprintf(stderr, "Load preset failed: %s\n", pf_context_last_error(ctx));
        pf_context_destroy(ctx);
        return 1;
    }

    st = pf_context_set_param_float(ctx, "SkinSmoothing", 0, "strength", 0.65f);
    if (st != PF_STATUS_OK) {
        fprintf(stderr, "Set param failed: %s\n", pf_context_last_error(ctx));
        pf_context_destroy(ctx);
        return 1;
    }

    const int32_t w = 320, h = 240;
    const size_t stride = (size_t)w * 4u + 32u; /* 演示带 32 字节行对齐填充的缓冲区 */
    uint8_t* in_buf = (uint8_t*)calloc((size_t)h, stride);
    uint8_t* out_buf = (uint8_t*)calloc((size_t)h, stride);
    if (!in_buf || !out_buf) {
        free(in_buf);
        free(out_buf);
        pf_context_destroy(ctx);
        return 1;
    }

    /* 填充示例输入像素 */
    for (int32_t y = 0; y < h; ++y) {
        uint8_t* row = in_buf + (size_t)y * stride;
        for (int32_t x = 0; x < w; ++x) {
            row[x * 4 + 0] = 200;
            row[x * 4 + 1] = 160;
            row[x * 4 + 2] = 140;
            row[x * 4 + 3] = 255;
        }
    }

    pf_image_view_t in_view;
    memset(&in_view, 0, sizeof(in_view));
    in_view.data = in_buf;
    in_view.width = w;
    in_view.height = h;
    in_view.stride_bytes = stride;
    in_view.format = PF_PIXEL_FORMAT_RGBA8_UNORM;
    in_view.color_space = PF_COLOR_SPACE_SRGB;

    pf_image_mut_view_t out_view;
    memset(&out_view, 0, sizeof(out_view));
    out_view.data = out_buf;
    out_view.width = w;
    out_view.height = h;
    out_view.stride_bytes = stride;
    out_view.format = PF_PIXEL_FORMAT_RGBA8_UNORM;
    out_view.color_space = PF_COLOR_SPACE_SRGB;

    pf_process_options_t proc_opts;
    pf_process_options_init(&proc_opts);

    st = pf_context_process(ctx, &in_view, &out_view, &proc_opts);
    if (st != PF_STATUS_OK) {
        fprintf(stderr, "Process failed (%s): %s\n",
                pf_status_name(st), pf_context_last_error(ctx));
    } else {
        pf_process_stats_t stats;
        if (pf_context_last_stats(ctx, &stats) == PF_STATUS_OK) {
            printf("Processed in %.2f ms (executed=%u, cached=%u)\n",
                   stats.total_ms, stats.nodes_executed, stats.nodes_cached);
        }
    }

    free(in_buf);
    free(out_buf);
    pf_context_destroy(ctx);
    return (st == PF_STATUS_OK) ? 0 : 1;
}
```

---

## 5. 像素格式、色彩空间与 `stride_bytes` 规范

### 5.1 宿主自有内存与零接管视图语义

`pf_image_view_t`（只读输入）与 `pf_image_mut_view_t`（可写输出）仅描述宿主**自行分配并持有**的像素缓冲区：
- 引擎在 `pf_context_process` 调用期间读取输入并写回输出，**绝不接管或释放** `input->data` / `output->data`。
- 输入缓冲数据无需维持到 `pf_context_process` 返回之后；引擎内部会基于图像内容与元数据计算轻量指纹（`width` / `height` / `format` / `color_space` / 像素哈希），若连续多次 `process` 输入像素未变（如用户拖动磨皮或肤色滑块），引擎会自动保留工作空间缓存与 DAG 中间缓存，实现纯增量重算。

### 5.2 支持的像素格式

| C 枚举 (`pf_pixel_format_t`) | C++ 枚举 (`embed::PixelFormat`) | 每像素字节数 | 通道排布与数值说明 |
| --- | --- | ---: | --- |
| `PF_PIXEL_FORMAT_RGBA8_UNORM` (`0`) | `PixelFormat::Rgba8Unorm` | 4 | R, G, B, A (`uint8_t`, `[0, 255]` ↔ `[0.0, 1.0]`) |
| `PF_PIXEL_FORMAT_RGB8_UNORM` (`1`) | `PixelFormat::Rgb8Unorm` | 3 | R, G, B (`uint8_t`, 输入隐含 Alpha=`1.0f`，输出仅写 RGB) |
| `PF_PIXEL_FORMAT_BGRA8_UNORM` (`2`) | `PixelFormat::Bgra8Unorm` | 4 | B, G, R, A (`uint8_t`, 适配 Windows DIB/D3D/Qt QImage) |
| `PF_PIXEL_FORMAT_RGBA32F` (`3`) | `PixelFormat::Rgba32F` | 16 | R, G, B, A (IEEE-754 `float`, 直接读写不经 8-bit 量化) |

### 5.3 支持的色彩空间

| C 枚举 (`pf_color_space_t`) | C++ 枚举 (`embed::ColorSpace`) | 说明 |
| --- | --- | --- |
| `PF_COLOR_SPACE_LINEAR_SRGB` (`0`) | `ColorSpace::LinearSrgb` | 引擎内部 DAG 唯一线性工作空间 |
| `PF_COLOR_SPACE_SRGB` (`1`) | `ColorSpace::Srgb` | 标准非线性 sRGB（常用显示与 PNG/JPEG 宿主纹理） |
| `PF_COLOR_SPACE_DISPLAY_P3` (`2`) | `ColorSpace::DisplayP3` | Display P3 广色域（sRGB 传递函数 + P3 基色） |

> **注意默认值差异**：在 C++17 `embed::ImageView` / `embed::ImageMutView` 中默认值为 `ColorSpace::Srgb`；而在纯 C 结构体中若仅用 `{0}` 清零初始化，`0` 对应 `PF_COLOR_SPACE_LINEAR_SRGB`。请 C 语言调用方始终显式赋值 `.format` 与 `.color_space`。

### 5.4 `stride_bytes`（行跨度）规则

- `stride_bytes == 0`：视为**紧凑排列**，等价于 `width * bytes_per_pixel`。
- `stride_bytes > 0`：必须满足 `stride_bytes >= width * bytes_per_pixel`，否则返回 `PF_STATUS_INVALID_ARGUMENT`。
- **行尾填充字节保护**：从 `width * bytes_per_pixel` 到 `stride_bytes` 之间的对齐填充字节，引擎**绝不读取（`input`）且绝不修改（`output`）**，可直接安全接入带对齐步长的 Qt `QImage`、OpenGL/Direct3D 映射纹理或视频帧步长缓冲。

### 5.5 三种渲染模式与输出尺寸校验（`pf_process_options_t`）

| 模式 | `preview_mode` | `roi` (`x, y, width, height`) | `output` 尺寸要求 | 行为说明 |
| --- | --- | --- | --- | --- |
| 全图模式 | `0` (`false`) | 空（`width <= 0 \|\| height <= 0`） | 必须等于 `(input.width, input.height)` | 全画幅全分辨率渲染与导出 |
| 100% 原像素 ROI 模式 | `0` (`false`) | 非空且完全落入 `[0, input.width) × [0, input.height)` | `(roi.width, roi.height)` **或** `(input.width, input.height)` | 输出为 ROI 尺寸时写入局部裁剪结果；输出为原图尺寸时**仅更新 `roi` 矩形内像素** |
| 实时预览模式 | 非 `0` (`true`) | 必须为空（不可与 `roi` 组合） | 任意正整数宽高 `(w > 0, h > 0)` | 缩放到预览分辨率并用同一套 DAG + `resolution_scale` 实时渲染 |

---

## 6. 三模式执行与 CPU+GPU 混合调度（v1.1.0）

`v1.1.0` 在保留 `v1.0.1` 默认单设备行为不变的前提下，为纯 C11 ABI、C++17 RAII 与核心引擎引入了统一的三模式执行控制（`CPU` / `GPU` / `HYBRID`，默认 `AUTO`）与成本感知的动态分块异构调度器。

### 6.1 执行模式枚举与默认兼容语义

| C 枚举 (`pf_execution_mode_t`) | C++ 枚举 (`embed::ExecutionMode`) | 值 | 行为与兼容说明 |
| --- | --- | ---: | --- |
| `PF_EXECUTION_MODE_AUTO` | `ExecutionMode::Auto` | `0` | **默认值**：在 `ContextOptions` 上完全延续 `v1.0.1` 行为（`backend=Auto` 时优先 GPU，无 GPU 回退 CPU）；在 `ProcessOptions` 上表示**继承当前上下文的默认模式** |
| `PF_EXECUTION_MODE_CPU` | `ExecutionMode::Cpu` | `1` | 强制本次或本上下文仅使用多线程 CPU 后端 |
| `PF_EXECUTION_MODE_GPU` | `ExecutionMode::Gpu` | `2` | 强制使用 GPU（Vulkan / OpenCL）；若当前上下文受 `backend=CPU` 限制或本机无可用 GPU，在 `pf_context_create` 或 `pf_context_process` 时显式返回 `PF_STATUS_BACKEND_UNAVAILABLE` |
| `PF_EXECUTION_MODE_HYBRID` | `ExecutionMode::Hybrid` | `3` | 启用成本感知的 CPU+GPU 动态分块并行；若评估收益不足阈值、块数 `< 2`、无可用 GPU 或存在不允许拆分的条件，自动安全回退至最优单设备并记录回退原因 |

- **单上下文按次覆盖**：宿主可创建默认 `Auto` 上下文，再通过 `pf_process_options_t::execution_mode` / `ProcessOptions::execution_mode` 为单次渲染（例如预览走 `Gpu`、大图导出走 `Hybrid` 或 `Cpu`）按需切换模式。若创建上下文时为 `PF_BACKEND_AUTO` + `PF_EXECUTION_MODE_CPU` 而单次调用传入 `GPU`/`HYBRID`，引擎会自动执行惰性 GPU 探测（若系统无 GPU 仍返回 `PF_STATUS_BACKEND_UNAVAILABLE` 或在 `HYBRID` 下回退 CPU）。

### 6.2 成本模型、动态队列与阈值决策规则

1. **动态原子块队列 + Straggler Tail-Guard（无固定比例切分）**：
   - `HybridExecutor` 在 `TileScheduler` 粒度维护统一原子工作队列，**不使用静态百分比切分**。
   - **GPU 端**按行自适应拉取同行连续块批次（随剩余任务减少自动收缩至 `1`），最大限度复用显存驻留并合并为更少次连续 `D2H` 回读。
   - **CPU 端**由独立工作线程并发从队列窃取单块（内部经 `CpuBackend` + 32 px 子块并行执行），并在拉取下一块前执行 **Straggler Tail-Guard** 检查：若预测单块 CPU 耗时大于 GPU 剩余队列预估耗时，CPU 主动停拉，防止慢速 CPU 尾块拖慢整帧完成时间。
2. **成本模型（实测算子画像先验 + 运行时 EMA 校准）**：
   - 每个 `ComputeGraph` 实例独占一个 `HybridCostModel`（零全局可变状态），初始参数由实测算子 `ms/MP`、内核启动开销与 H2D/D2H 带宽先验播种（保证首帧冷启动即具备准确门槛判断），并在运行期通过指数移动平均（`observe_execution` / `observe_tile_rate`）随实际硬件性能自动校准。
3. **`hybrid_min_benefit_ms` 阈值语义（`0.0f` / `< 0.0f` / `> 0.0f`）**：
   - `HybridCostModel` 分别预测 `T_cpu`、`T_gpu`、`T_single = min(T_cpu, T_gpu)` 与并发总耗时 `T_hybrid_est`，计算净收益 `predicted_benefit_ms = T_single - T_hybrid_est`。
   - **`0.0f`（默认）**：上下文级使用内置 **`1.5 ms`** 默认净收益门槛（`ExecuteOptions::kDefaultHybridMinBenefitMs`）；调用级 `ProcessOptions::hybrid_min_benefit_ms == 0.0f` 时继承上下文门槛。仅当 `predicted_benefit_ms >= 1.5 ms` 时才并发拆分，否则自动回退至最优单设备（`used_fallback = true`）。
   - **`< 0.0f`（例如 `-1.0f`）**：**强制 `0.0 ms` 门槛**（绕过净收益门槛检查，只要 GPU 可用、`ensure_host_output == true`、图块数 `>= 2` 且链路无不支持的自定义节点，即强行激活并发 CPU+GPU 拆分，适合压测或确定需要 CPU+GPU 共担的场合）。
   - **`> 0.0f`（例如 `5.0f`）**：显式指定自定义净收益门槛（单位 ms）；调用级非零值覆盖上下文默认值。
4. **零拷贝直显路径 `ensure_host_output = false` 单 GPU 规则**：
   - 核心 C++ 接口（`ExecuteOptions::ensure_host_output = false` 或 `PortraitSession::render_*_with_mode(..., ensure_host=false)`）请求输出保持在 GPU 显存时，若让 CPU 参与计算则必须将 CPU 块经 PCIe 上传回显存，得不偿失。因此 `HybridCostModel` 会强制将其路由至单 GPU（`used_fallback = true`，`fallback_reason = "ensure_host_output=false (device-resident GPU path preferred)"`）。
   - 注意：C11/C++17 嵌入入口 `pf_context_process` 需向宿主 `pf_image_mut_view_t` 写回主机内存（内部恒定 `ensure_host = true`），因此满足大画幅净收益或 `< 0.0f` 时均可直接触发并发拆分。

### 6.3 何时使用 `HYBRID` vs 单设备（基于实测边界）

根据本机真实基准（[docs/v1.1.0-hybrid-benchmark.md](docs/v1.1.0-hybrid-benchmark.md)，`AMD Ryzen 9 7945HX` 32 线程 + `RTX 5060 Laptop GPU`，`tile_size = 256`）：

- **适合使用 `HYBRID` 的场景**：
  - **高分辨率主机回读导出（4K `3840x2160` / 33MP `7008x4672`）**：当计算开销与回读传输达到一定量级、特别是 **OpenCL 后端或色彩链路**中 CPU 并发能分担 GPU 队列时，混合调度可带来可观收益。例如实测中：OpenCL 33MP 3 项纹理链 `HYBRID (default)` 为 `101.55 ms`（强制 `100.39 ms`）vs 单 OpenCL GPU `109.15 ms`；OpenCL 33MP 未融合 10 项全算子 `HYBRID (forced)` 为 `959.51 ms` vs 单 GPU `1024.54 ms` / 单 CPU `1603.94 ms`；OpenCL 4K 3 项纹理链 `HYBRID (forced)` `23.40 ms` vs 单 GPU `33.94 ms`；Vulkan 4K 4 项色彩链 `HYBRID (forced)` `20.36 ms` vs 单 GPU `21.25 ms`。
- **不适合强行拆分（应保留 `AUTO` 或使用默认 `1.5 ms` 门槛自动回退）的场景**：
  - **小画幅（`<= 1080p`，如 `512x512`、`1920x1280`）或极轻量算子**：例如 `512x512` 3 项纹理链单 Vulkan GPU 仅 `1.11 ms`、4 项色彩链仅 `0.690 ms`；`1920x1280` 3 项纹理链单 GPU 仅 `8.45 ms`。强行拆分（`-1.0f`）会引入线程/同步开销使耗时退化（`512x512` 纹理链 `2.70 ms`），而**默认 `1.5 ms` 门槛会自动识别负收益并回退单 GPU（`0.870 ms`）**。
  - **单块模式（`tile_size == 0`）或少于 2 个图块**：无法拆分，自动回退单设备。
  - **零拷贝直显预览路径（C++ 核心接口 `ensure_host_output = false`）**：直接单 GPU 执行，避免 CPU->VRAM 回传。

### 6.4 C11 与 C++17 三模式调用及 `HybridStats` 查询示例

#### C++17 RAII 示例（`portraitflow::embed`）

```cpp
#include <portraitflow/embed.hpp>
#include <iostream>
#include <vector>

namespace pf = portraitflow::embed;

void run_hybrid_example(const pf::ImageView& in, const pf::ImageMutView& out) {
    pf::ContextOptions ctx_opts;
    ctx_opts.backend = pf::BackendKind::Auto;
    ctx_opts.tile_size = 256;
    ctx_opts.execution_mode = pf::ExecutionMode::Hybrid;
    ctx_opts.hybrid_min_benefit_ms = 0.0f;  // 0.0f = 默认 1.5 ms 净收益门槛

    pf::Context ctx(ctx_opts);
    ctx.load_preset_graph(pf::PresetKind::P2Portrait, 6, true, true);

    pf::ProcessOptions proc_opts;
    proc_opts.execution_mode = pf::ExecutionMode::Hybrid;
    proc_opts.hybrid_min_benefit_ms = -1.0f;  // < 0.0f 强制跳过净收益门槛（测试/压测用）

    ctx.process(in, out, proc_opts);

    const pf::HybridStats hs = ctx.last_hybrid_stats();
    std::cout << "Mode requested=" << pf::execution_mode_name(hs.requested_mode)
              << ", effective=" << pf::execution_mode_name(hs.effective_mode)
              << ", fallback=" << (hs.used_fallback ? hs.fallback_reason : "none")
              << ", tiles(cpu/gpu/total)=" << hs.cpu_tiles << "/"
              << hs.gpu_tiles << "/" << hs.total_tiles
              << ", benefit=" << hs.predicted_benefit_ms << " ms\n";
}
```

#### 纯 C11 ABI 示例（`portraitflow/c_api.h`）

```c
#include <portraitflow/c_api.h>
#include <stdio.h>

void run_hybrid_c11(pf_context_t* ctx,
                    const pf_image_view_t* in_view,
                    const pf_image_mut_view_t* out_view) {
    pf_process_options_t proc_opts;
    pf_process_options_init(&proc_opts);
    proc_opts.tile_size = 256;
    proc_opts.execution_mode = PF_EXECUTION_MODE_HYBRID;
    proc_opts.hybrid_min_benefit_ms = 0.0f; /* 0.0f = 默认 1.5 ms 门槛 */

    if (pf_context_process(ctx, in_view, out_view, &proc_opts) == PF_STATUS_OK) {
        pf_hybrid_stats_t hs;
        pf_hybrid_stats_init(&hs);
        if (pf_context_last_hybrid_stats(ctx, &hs) == PF_STATUS_OK) {
            printf("exec=%s fallback=%d (%s) tiles=%u/%u/%u benefit=%.2fms\n",
                   pf_execution_mode_name(hs.effective_mode),
                   hs.used_fallback,
                   hs.fallback_reason,
                   hs.cpu_tiles, hs.gpu_tiles, hs.total_tiles,
                   hs.predicted_benefit_ms);
        }
    }
}
```

### 6.5 `v1.0.1` 尾部追加 ABI 兼容规则（`struct_size`）

- `v1.1.0` 仅在 `pf_context_options_t` 与 `pf_process_options_t` **结构体末尾**追加了 `execution_mode` 与 `hybrid_min_benefit_ms` 两个字段，`pf_process_stats_t`（32 字节）完全未改动，`PORTRAITFLOW_ABI_VERSION` 保持 `1U`、共享库 `SOVERSION` 保持 `1`。
- `pf_context_create` 与 `pf_context_process` 接受区间 `[offsetof(T, execution_mode), sizeof(T)]` 内的 `struct_size`：使用 `v1.0.1` 头文件编译的旧版宿主传入较小的 `struct_size` 时，引擎不会读取尾部越界内存，而是自动对未传入字段填入安全默认值（`execution_mode = PF_EXECUTION_MODE_AUTO`、`hybrid_min_benefit_ms = 0.0f`），实现**旧宿主二进制零重编无缝升级**；传入小于 `v1.0.1` 大小或大于当前 `sizeof(T)` 的非法 `struct_size` 仍会被拒绝（`PF_STATUS_INVALID_ARGUMENT`）。
- `pf_context_last_hybrid_stats(ctx, &hs)` 接受 `hs.struct_size == 0` 或 `sizeof(pf_hybrid_stats_t)`（推荐先调用 `pf_hybrid_stats_init(&hs)`）。

---

## 7. 宿主注入钩子（Allocator / Logger / Progress）

所有回调均通过 `pf_context_options_t`（或 C++ `embed::ContextOptions`）在**每个上下文独立注入**，不存在全局回调变量。

### 7.1 自定义对齐内存分配器（`pf_allocator_t`）

```c
typedef void* (*pf_alloc_fn)(void* user_data, size_t size, size_t alignment);
typedef void  (*pf_free_fn)(void* user_data, void* ptr, size_t size, size_t alignment);
```

- 引擎内部 `HostBufferPool`、`ImageBuffer` 及 C API 宿主侧暂存缓冲（统一采用 `64` 字节对齐）均通过该分配器向宿主申请与归还内存。
- `alloc` 与 `free` 必须**成对提供**或**同时为 `NULL`**（单边提供会在 `pf_context_create` 时返回 `PF_STATUS_INVALID_ARGUMENT`）。
- 引擎保证对每次非空 `alloc(user_data, size, alignment)` 返回的指针，释放时传入**完全一致的 `size` 与 `alignment`**。
- 若 `alloc` 返回 `NULL`，引擎将其干净捕获并返回 `PF_STATUS_OUT_OF_MEMORY`，不会崩溃或泄漏。
- 宿主必须确保 `allocator` 函数指针及其 `user_data` 在 `pf_context_destroy(ctx)` 返回前保持有效。

### 7.2 日志回调（`pf_log_fn`）

- 签名：`void (*pf_log_fn)(void* user_data, pf_log_level_t level, const char* message);`
- 日志级别：`PF_LOG_TRACE (0)`、`PF_LOG_DEBUG (1)`、`PF_LOG_INFO (2)`、`PF_LOG_WARN (3)`、`PF_LOG_ERROR (4)`。
- `message` 为 UTF-8 编码以 `\0` 结尾的字符串，仅在回调函数返回前有效；如需异步落盘请在回调内拷贝。
- 若在 `pf_context_create` 阶段即发生错误（如请求了不可用的 Vulkan 后端），只要传入了 `opts->log_fn`，引擎仍会通过该日志回调输出诊断信息。

### 7.3 进度回调与任务取消（`pf_progress_fn`）

- 在处理关键阶段依次回调（`start` -> `prepare_input` -> `convert_output` -> `complete`，进度单调递增 `0.0f` 到 `1.0f`）。
- **C API 返回值约定**：返回 `0` 表示继续，返回非 `0` 表示立即取消，使 `pf_context_process` 中止并返回 `PF_STATUS_CANCELLED`。
- **C++17 RAII 返回值约定**：`ContextOptions::progress_callback` / `Context::set_progress_callback` 的返回类型为 `bool`，**`false` = 继续，`true` = 取消**（回调内部抛出异常也会被安全捕获并视为取消）。
- 支持在复用同一上下文期间调用 `pf_context_set_progress_callback` / `Context::set_progress_callback` 动态替换或清除回调（传 `NULL` / 空 `std::function`）。

---

## 8. 内存所有权与并发线程安全契约

1. **零全局可变单例状态**：
   - 引擎内不维护任何全局共享的图形上下文、全局缓存或全局错误状态。
   - 每个 `pf_context_t`（以及 C++ `embed::Context`）独立拥有各自的 `ComputeBackend`、设备池、`HostBufferPool`、`PortraitSession`、输入指纹缓存与 `last_error` / `last_status` / `last_stats`。
2. **多上下文并发安全**：
   - 全局只读与初始化接口（`pf_version_string`、`pf_version_numbers`、`pf_abi_version`、`pf_status_name`、`pf_context_options_init`、`pf_process_options_init`）完全可重入，任意线程可随时并发调用。
   - **不同 `pf_context_t` / `embed::Context` 实例可以在多个线程中无锁并发创建、加载会话、调参、执行渲染和销毁**，彼此绝不串扰（如：前端预览线程持有 `preview_ctx`，后台导出线程持有独立的 `export_ctx`）。
3. **单上下文严禁并发**：
   - **同一 `pf_context_t*`（或同一个 `embed::Context`）句柄在无外部互斥锁保护下，严禁从多个线程同时调用**（包括在一个线程执行 `pf_context_process` 的同时在另一线程修改参数或销毁上下文）。
4. **C 字符串生命周期规则**：
   - `pf_context_last_error`、`pf_context_backend_info`、`pf_context_effect_name` 返回的 `const char*` 指针指向上下文内部存储，仅在下一次对该同一上下文执行变更调用或 `pf_context_destroy(ctx)` 前有效。
   - `pf_version_string()` 与 `pf_status_name()` 返回进程生命周期内永久有效的静态字面量。

---

## 9. SemVer 与 ABI 兼容及升级规范

PortraitFlow 对公共嵌入接口严格遵循 [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html)：

1. **主版本号与 ABI 握手**：
   - `PORTRAITFLOW_ABI_VERSION`（当前 `1U`）与主版本号 `1` 绑定。宿主加载动态库后建议执行运行期校验：
     ```c
     if (pf_abi_version() != PORTRAITFLOW_ABI_VERSION) { /* 不兼容的主版本 ABI */ }
     ```
2. **Patch（`1.0.x`）与 Minor（`1.y.z`）二进制兼容保证**：
   - 在 `1.x` 主版本周期内，不会删除或修改已有 `PF_API` 函数签名、已有枚举数值与结构体已有字段偏移；仅允许向后新增 `PF_API` 函数、枚举末尾追加项或在选项结构体尾部追加字段。
   - `v1.1.0` 严格遵循此契约：`SOVERSION` 保持 `1`，`pf_process_stats_t` 布局不变，新增 3 个 `PF_API` 入口（`pf_execution_mode_name`、`pf_hybrid_stats_init`、`pf_context_last_hybrid_stats`）及尾追加选项字段；CMake `PortraitFlowConfigVersion.cmake` 采用 `SameMajorVersion` 兼容策略，宿主使用 `find_package(PortraitFlow 1.0 CONFIG REQUIRED)` 可无缝兼容所有 `1.x.y` 补丁与次版本更新（旧版宿主动态库直接替换无需重编；使用新特性时建议指定 `1.1`）。
3. **`struct_size` 初始化与跨版本兼容规则**：
   - 宿主填充 `pf_context_options_t` 与 `pf_process_options_t` 时，**必须**调用 `pf_context_options_init(&opts)` / `pf_process_options_init(&opts)`（自动清零并写入 `opts.struct_size = sizeof(*opts)`）。
   - `v1.1.0` 校验 `struct_size` 必须位于 `[offsetof(..., execution_mode), sizeof(...)]` 区间内：既可拦截未初始化的栈内存结构体，又能依据 `struct_size` 自动识别 `v1.0.1` 旧版二进制宿主并对新增的 `execution_mode` / `hybrid_min_benefit_ms` 使用安全默认值（`PF_EXECUTION_MODE_AUTO` 与 `0.0f`）。
   - 查询混合统计结构体 `pf_hybrid_stats_t` 时应调用 `pf_hybrid_stats_init(&hs)`（接受 `struct_size == 0` 或 `sizeof(pf_hybrid_stats_t)`）。

---

## 10. 预设管线与常用参数速查

### 10.1 预设枚举（`pf_preset_kind_t` / `embed::PresetKind`）

- `PF_PRESET_P15_TEXTURE`（`PresetKind::P15Texture`）：纹理基线预设，按顺序循环创建 `SkinSmoothing`、`TextureEnhance`、`Hydration`（`effect_count > 3` 时自动带 `_2`、`_3` 后缀）。
- `PF_PRESET_P2_PORTRAIT`（`PresetKind::P2Portrait`）：P2 全功能人像预设，`effect_count = 1..10` 时依次包含 10 个不同算子（`> 10` 时追加 `_2` 实例）：

| 索引 | 效果名 (`effect_name`) | 类别 | 常用参数键与类型 |
| ---: | --- | --- | --- |
| `0` | `SkinSmoothing` | 纹理 | `strength` (float), `detail_preserve` (float), `skin_protect` (float), `radius` (int32) |
| `1` | `SkinTone` | 色彩 | `hue_shift` (float), `warmth` (float), `saturation` (float), `evenness` (float), `skin_protect` (float) |
| `2` | `FaceSlim` | 几何 | `strength` (float), `jaw_contour` (float), `chin_taper` (float) |
| `3` | `TextureEnhance` | 纹理 | `strength` (float), `micro_contrast` (float), `halo_limit` (float) |
| `4` | `Whitening` | 色彩 | `strength` (float), `deyellow` (float), `skin_protect` (float) |
| `5` | `Hydration` | 纹理 | `strength` (float), `glow` (float), `warmth` (float) |
| `6` | `Brightening` | 色彩 | `strength` (float), `shadow_lift` (float), `highlight_protect` (float), `skin_protect` (float) |
| `7` | `FacialFeature` | 几何 | `eye_enlarge` (float), `nose_slim` (float), `mouth_smile` (float) |
| `8` | `Rosiness` | 色彩 | `strength` (float), `cheek_focus` (float), `skin_protect` (float) |
| `9` | `BodySlim` | 几何 | `waist_slim` (float), `shoulder_narrow` (float), `hip_curve` (float) |

### 10.2 会话 JSON 加载、查询与保存

- 通过 `pf_context_effect_count(ctx)` 与 `pf_context_effect_name(ctx, idx)` 遍历已加载效果。
- 通过 `pf_context_set_effect_enabled(ctx, name_or_null, idx, enabled)` 进行零拷贝旁路开关。
- 通过 `pf_context_load_session_json` / `pf_context_load_session_file` 载入已有 `.json` 修图工程（可在输入图像尚未到达前先加载会话），并通过 `pf_context_serialize_session_json` / `pf_context_save_session_json` 无损持久化。
  - 在 C API 中使用 `pf_context_serialize_session_json(ctx, NULL, 0, &required_bytes)` 可先查询所需缓冲区容量（含 `\0` 结尾符），再分配对应长度写入。
