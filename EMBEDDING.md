# PortraitFlow（映盒布丁）宿主集成指南（v1.0.1）

本文档面向需要将 **PortraitFlow** 非破坏性人像图像处理引擎嵌入到现有桌面/服务端/插件宿主软件中的 C/C++ 开发者，涵盖构建安装、CMake / `pkg-config` 接入、C11 ABI 与 C++17 RAII 用法、零接管像素视图、宿主回调注入、线程安全契约及二进制兼容规范。

---

## 1. 嵌入式架构与隔离边界

从 `v1.0.1` 起，PortraitFlow 提供两层稳定公共接入面：

1. **纯 C11 稳定 ABI**（[`include/portraitflow/export.h`](include/portraitflow/export.h) + [`include/portraitflow/c_api.h`](include/portraitflow/c_api.h)）：
   - 仅依赖 `<stddef.h>` 与 `<stdint.h>`，无 C++ 标准库 ABI 暴露，跨编译器（MSVC / Clang / GCC / MinGW）及 FFI（Rust / C# / Python ctypes / Swift 等）二进制安全。
   - 共享库默认开启隐藏符号可见性（`-fvisibility=hidden` + `VISIBILITY_INLINES_HIDDEN` / Windows `__declspec(dllexport)`），**仅导出 27 个 `PF_API` 函数符号**。
2. **纯头文件 C++17 RAII 封装**（[`include/portraitflow/embed.hpp`](include/portraitflow/embed.hpp)）：
   - 严格仅包含 `"portraitflow/c_api.h"` 与 C++17 STL 头文件，**不引入任何内部引擎头文件**，不泄露 `ComputeGraph`、`ImageBuffer`、`nlohmann::json` 或第三方库类型。
   - 宿主工程只需配置公开头文件路径 `include/`，严禁依赖或包含仓库 `src/` 目录。

> 完整外部宿主可编译工程参见 [`examples/minimal-host/`](examples/minimal-host/)。

---

## 2. 构建与安装引擎

### 2.1 Shared + Static 双产物机制

`CMakeLists.txt` 默认开启 `PORTRAITFLOW_BUILD_SHARED=ON`，一次构建同时产出：

| CMake Target | 别名 / 导入目标 | 输出产物（Windows MSVC / MinGW） | 输出产物（Linux） | 用途 |
| --- | --- | --- | --- | --- |
| `portraitflow` | `PortraitFlow::portraitflow` | `PortraitFlow.dll` + `PortraitFlow.lib` / `libPortraitFlow.dll` + `libPortraitFlow.dll.a` | `libPortraitFlow.so.1.0.1`（`SONAME` `1`） | **推荐**宿主动态集成（隔离内部依赖与符号） |
| `portraitflow_static` | `PortraitFlow::portraitflow_static`（内部别名 `PortraitFlow::PortraitFlow`） | `PortraitFlowStatic.lib` / `libPortraitFlowStatic.a` | `libPortraitFlowStatic.a` | 内部 CLI/测试或需要静态链接的场景 |

若显式传入 `-DPORTRAITFLOW_BUILD_SHARED=OFF`，则仅生成静态库目标 `PortraitFlow::portraitflow`（输出名为 `PortraitFlow`），且 `PF_API` 自动展开为空（无 `dllimport` 修饰）。

第三方源码依赖（`Vulkan-Headers`、`stb`、`libtiff`、`LibRaw`、`libfacedetection`、`lcms2`、`nlohmann/json`）均通过 CMake `FetchContent` 自动拉取并**静态编译合入** PortraitFlow，运行时无额外第三方 DLL 依赖（GPU 驱动 `OpenCL.dll` / `vulkan-1.dll` 仍按需动态加载，环境缺失时自动回退 CPU 后端）。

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
│       ├── c_api.h                         # 纯 C11 稳定嵌入接口（27 个 PF_API 函数）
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

### 3.1 方式一：CMake `find_package(PortraitFlow 1.0)`（推荐）

在宿主项目的 `CMakeLists.txt` 中：

```cmake
cmake_minimum_required(VERSION 3.16)
project(my_photo_editor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PortraitFlow 1.0 CONFIG REQUIRED)

add_executable(my_photo_editor main.cpp)
target_link_libraries(my_photo_editor PRIVATE PortraitFlow::portraitflow)
```

配置宿主项目时通过 `CMAKE_PREFIX_PATH` 指定 PortraitFlow 安装路径：

```powershell
cmake -S examples/minimal-host -B build-host -G Ninja -DCMAKE_PREFIX_PATH="C:/opt/PortraitFlow"
cmake --build build-host -j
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

## 6. 宿主注入钩子（Allocator / Logger / Progress）

所有回调均通过 `pf_context_options_t`（或 C++ `embed::ContextOptions`）在**每个上下文独立注入**，不存在全局回调变量。

### 6.1 自定义对齐内存分配器（`pf_allocator_t`）

```c
typedef void* (*pf_alloc_fn)(void* user_data, size_t size, size_t alignment);
typedef void  (*pf_free_fn)(void* user_data, void* ptr, size_t size, size_t alignment);
```

- 引擎内部 `HostBufferPool`、`ImageBuffer` 及 C API 宿主侧暂存缓冲（统一采用 `64` 字节对齐）均通过该分配器向宿主申请与归还内存。
- `alloc` 与 `free` 必须**成对提供**或**同时为 `NULL`**（单边提供会在 `pf_context_create` 时返回 `PF_STATUS_INVALID_ARGUMENT`）。
- 引擎保证对每次非空 `alloc(user_data, size, alignment)` 返回的指针，释放时传入**完全一致的 `size` 与 `alignment`**。
- 若 `alloc` 返回 `NULL`，引擎将其干净捕获并返回 `PF_STATUS_OUT_OF_MEMORY`，不会崩溃或泄漏。
- 宿主必须确保 `allocator` 函数指针及其 `user_data` 在 `pf_context_destroy(ctx)` 返回前保持有效。

### 6.2 日志回调（`pf_log_fn`）

- 签名：`void (*pf_log_fn)(void* user_data, pf_log_level_t level, const char* message);`
- 日志级别：`PF_LOG_TRACE (0)`、`PF_LOG_DEBUG (1)`、`PF_LOG_INFO (2)`、`PF_LOG_WARN (3)`、`PF_LOG_ERROR (4)`。
- `message` 为 UTF-8 编码以 `\0` 结尾的字符串，仅在回调函数返回前有效；如需异步落盘请在回调内拷贝。
- 若在 `pf_context_create` 阶段即发生错误（如请求了不可用的 Vulkan 后端），只要传入了 `opts->log_fn`，引擎仍会通过该日志回调输出诊断信息。

### 6.3 进度回调与任务取消（`pf_progress_fn`）

- 在处理关键阶段依次回调（`start` -> `prepare_input` -> `convert_output` -> `complete`，进度单调递增 `0.0f` 到 `1.0f`）。
- **C API 返回值约定**：返回 `0` 表示继续，返回非 `0` 表示立即取消，使 `pf_context_process` 中止并返回 `PF_STATUS_CANCELLED`。
- **C++17 RAII 返回值约定**：`ContextOptions::progress_callback` / `Context::set_progress_callback` 的返回类型为 `bool`，**`false` = 继续，`true` = 取消**（回调内部抛出异常也会被安全捕获并视为取消）。
- 支持在复用同一上下文期间调用 `pf_context_set_progress_callback` / `Context::set_progress_callback` 动态替换或清除回调（传 `NULL` / 空 `std::function`）。

---

## 7. 内存所有权与并发线程安全契约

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

## 8. SemVer 与 ABI 兼容及升级规范

PortraitFlow 对公共嵌入接口严格遵循 [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html)：

1. **主版本号与 ABI 握手**：
   - `PORTRAITFLOW_ABI_VERSION`（当前 `1U`）与主版本号 `1` 绑定。宿主加载动态库后建议执行运行期校验：
     ```c
     if (pf_abi_version() != PORTRAITFLOW_ABI_VERSION) { /* 不兼容的主版本 ABI */ }
     ```
2. **Patch（`1.0.x`）与 Minor（`1.y.z`）二进制兼容保证**：
   - 在 `1.x` 主版本周期内，不会删除或修改已有 `PF_API` 函数签名、已有枚举数值与结构体已有字段偏移；仅允许向后新增 `PF_API` 函数、枚举末尾追加项或在选项结构体尾部追加字段。
   - CMake `PortraitFlowConfigVersion.cmake` 采用 `SameMajorVersion` 兼容策略，宿主使用 `find_package(PortraitFlow 1.0 CONFIG REQUIRED)` 可无缝兼容所有 `1.x.y` 补丁与次版本更新（动态库替换无需重编宿主，除非使用新版本新增 API）。
3. **`struct_size` 初始化与前向兼容规则**：
   - 宿主填充 `pf_context_options_t` 与 `pf_process_options_t` 时，**必须**调用 `pf_context_options_init(&opts)` / `pf_process_options_init(&opts)`（自动清零并写入 `opts.struct_size = sizeof(*opts)`）。
   - 当前 `v1.0.1` 会校验 `struct_size == sizeof(...)` 以拦截未初始化的栈内存结构体；后续 Minor 版本若在结构体末尾扩展字段，将依据 `struct_size` 自动识别旧版本二进制宿主并对新增字段使用安全默认值。

---

## 9. 预设管线与常用参数速查

### 9.1 预设枚举（`pf_preset_kind_t` / `embed::PresetKind`）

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

### 9.2 会话 JSON 加载、查询与保存

- 通过 `pf_context_effect_count(ctx)` 与 `pf_context_effect_name(ctx, idx)` 遍历已加载效果。
- 通过 `pf_context_set_effect_enabled(ctx, name_or_null, idx, enabled)` 进行零拷贝旁路开关。
- 通过 `pf_context_load_session_json` / `pf_context_load_session_file` 载入已有 `.json` 修图工程（可在输入图像尚未到达前先加载会话），并通过 `pf_context_serialize_session_json` / `pf_context_save_session_json` 无损持久化。
  - 在 C API 中使用 `pf_context_serialize_session_json(ctx, NULL, 0, &required_bytes)` 可先查询所需缓冲区容量（含 `\0` 结尾符），再分配对应长度写入。
