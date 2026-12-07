# PortraitFlow P4 洁净克隆可复现构建验证记录

> **验证目的**：确保朋友或协作者在独立目录拉取仓库后，按 `README.md` 步骤从空 `build/` 目录无需任何本机私有路径或预装 SDK 即可一键配置、编译、通过全部单元测试与 CLI 演示。

---

## 1. 洁净环境验证流程

1. **仓库源码扫描**：全量扫描 `CMakeLists.txt`、`include/`、`src/`、`tests/`、`bench/`、`examples/`，确认无任何 `scratch` / `.gemini` / 本地私有编译器路径硬编码。
2. **全新克隆**：执行 `git clone` 至隔离空目录（测试基准提交：`7f3f360`；其后 P4 阶段仅补充评估与文档，未改动构建脚本或 C++ 源码）：
   ```powershell
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
   cmake --build build -j
   ctest --test-dir build --output-on-failure -V
   ```
3. **自动 `FetchContent` 拉取**：从零自动拉取并静态编译全部 7 项外部源码依赖：
   - `KhronosGroup/Vulkan-Headers` (`vulkan-sdk-1.4.341.0`)
   - `nothings/stb` (`master`)
   - `libsdl-org/libtiff` (`v4.7.1`)
   - `LibRaw/LibRaw` (`0.22.3`)
   - `ShiqiYu/libfacedetection` (`master`)
   - `mm2/Little-CMS` (`lcms2.20` 静态库 `lcms2_static`)
   - `nlohmann/json` (`v3.12.0`)

---

## 2. 实测验证结果

| 验证项目 | 实测结果 |
| --- | --- |
| CMake 配置与依赖拉取耗时（从空目录） | **`55.68 s`**（0 错误） |
| 全量并行编译耗时（库 / 测试 / 基准 / 演示 / 批量 CLI） | **`12.59 s`**（0 错误） |
| 全量单元测试 (`ctest --test-dir build --output-on-failure -V`) | **`28 passed, 0 failed, 28 total`（`2.72 sec`）** |
| 非破坏性演示 CLI (`portraitflow_demo.exe`) | 运行通过（Vulkan Active；源图只读 hash 不变；GPU 缓冲池 10 命中） |
| 批量队列 + 预加载 + 并发抢占 CLI (`portraitflow_batch.exe --count 4 --backend vulkan --prefetch 2 --inject-previews 2`) | 运行通过（`4 / 0 / 4`，`358.77 ms` / `11.15 img/s`，L1=4 / L2=4 预加载全命中，2/2 次交互抢占） |
| 可执行文件 DLL 导入表核查 (`llvm-objdump -p portraitflow_tests.exe`) | 仅依赖 Windows 系统库（`KERNEL32.dll`、`WS2_32.dll`、UCRT）与编译期 C++ 运行时（`libc++.dll` / `libunwind.dll`）；无任何 `liblcms2.dll` / `libtiff.dll` / `libraw.dll` / `Halide.dll` 外部 DLL 依赖；`OpenCL.dll` 与 `vulkan-1.dll` 均通过 `LoadLibraryA` 运行时动态加载 |
