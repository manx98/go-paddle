# paddle-ocr-c++ (MNN)

基于 [MNN](https://github.com/alibaba/MNN) 推理引擎，C++ 重新实现 PaddleOCR-json 的 det + rec 流水线。
前/后处理（DB 检测的 Clipper unclip、minAreaRect、CRNN 的 CTC 解码、旋转裁剪等）**全部 1:1 移植自 PaddleOCR-json**，
推理后端用 MNN 替代 paddle_inference，识别效果与 PaddleOCR-json 等价。

参考工程：
- 前/后处理来源：[`PaddleOCR-json/cpp`](./PaddleOCR-json/cpp)
- MNN 加载/会话写法参考：[`rust-paddle-ocr/cpp`](./rust-paddle-ocr/cpp)（其 Rust 实现使用了简化的 axis-aligned bbox + 近似 expand，准确率较差，本工程不沿用其后处理）
- 模型文件直接复用：[`rust-paddle-ocr/models/PP-OCRv5_mobile_*.mnn`](./rust-paddle-ocr/models) + `ppocr_keys_v5.txt`

## 目录结构

```
.
├── CMakeLists.txt
├── main.cpp                       # demo CLI
├── include/paddle_ocr/            # 公共头：mnn_engine / preprocess / postprocess / det / rec / utility / paddleocr
├── src/                           # 对应实现
├── third_party/clipper/           # Clipper (从 PaddleOCR-json 内联，用于 DB unclip)
├── models/                        # PP-OCRv5_mobile_det.mnn / PP-OCRv5_mobile_rec.mnn / ppocr_keys_v5.txt
├── MNN/                           # 通过 add_subdirectory 编译的 MNN 源码
└── PaddleOCR-json/, rust-paddle-ocr/  # 仅作参考，不参与构建
```

## 依赖

- CMake ≥ 3.16
- C++14 编译器（GCC 13 / Clang 任一即可）
- OpenCV ≥ 4（apt: `libopencv-dev`）
- MNN：由本仓库 `MNN/` 子目录直接编译，无需预装

可选：Vulkan / OpenCL GPU 后端运行时依赖（见下文）。

## 构建

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j$(nproc)
```

首次构建会顺带把 MNN 编出来，约 3–5 分钟。产物：
- `build/MNN/libMNN.so`
- `build/libpaddle_ocr_mnn_core.a`
- `build/paddle_ocr_demo`

## 运行

```bash
# 默认 CPU 后端，使用 models/ 下默认模型
./build/paddle_ocr_demo <image_path>

# 指定后端
./build/paddle_ocr_demo --backend cpu     <image_path>
./build/paddle_ocr_demo --backend vulkan  <image_path>
./build/paddle_ocr_demo --backend opencl  <image_path>

# 调整 DB 检测的 limit_side_len
./build/paddle_ocr_demo --backend vulkan --max-side 640 <image_path>

# 自定义模型路径
./build/paddle_ocr_demo --backend cpu <image_path> det.mnn rec.mnn keys.txt
```

输出每行 `[i] score=<conf> text=<recognized> box=<4 points>`，框已按从上到下、从左到右排序。

## GPU 后端运行时配置

CMake 默认开了 `MNN_VULKAN=ON` / `MNN_OPENCL=ON`，但 MNN 在 Linux 下 dlopen 的库名是 `libvulkan.so` / `libOpenCL.so`，Ubuntu 只装了带版本号的 `.so.1`。需要在 `build/` 下手工建软链：

```bash
ln -sf /lib/x86_64-linux-gnu/libvulkan.so.1 build/libvulkan.so
ln -sf /lib/x86_64-linux-gnu/libOpenCL.so.1 build/libOpenCL.so

# 跑时把 build/ 加入 LD_LIBRARY_PATH
LD_LIBRARY_PATH=$PWD/build:$LD_LIBRARY_PATH \
  ./build/paddle_ocr_demo --backend vulkan <image_path>
```

### OpenCL 注意：旧 iGPU (Gen8/Gen9) 需要旧版 NEO

NEO compute-runtime 24+（PPA `kobuk-team/intel-graphics` 上的 26.x）**默认编译不含 Gen8/Gen9 支持**。
对 Intel UHD 620（Kaby Lake R / Gen 9.5）等老 iGPU，需要：

```bash
sudo mv /etc/apt/sources.list.d/kobuk-team-ubuntu-intel-graphics-noble.sources{,.disabled}
sudo apt update
sudo apt remove --purge intel-opencl-icd libigc2 libigdfcl2 libigdgmm12
sudo apt install intel-opencl-icd        # 自动装回 noble universe 的 23.43，仍内置 Gen9
sudo apt-mark hold intel-opencl-icd libigc1 libigdfcl1 libigdgmm12
sudo usermod -aG render,video $USER      # 注销重登后生效
clinfo -l                                # 应看到 Intel(R) UHD Graphics
```

## 后端实测对比 (Intel UHD 620 + Mesa 25.2 + NEO 23.43)

测试用例：`rust-paddle-ocr/res/1.png`（英文论文段落，缩到 ≤960）。

| 后端 | limit_side_len | 检测正确性 | 稳态 Run 时间 |
|------|---:|:---:|---:|
| **CPU** | 960 | **15/15** ✅ | **0.27 – 4.9 s** |
| OpenCL | 960 | 15/15 ✅ | 4.2 – 4.4 s（首跑含 kernel JIT 约 84 s） |
| Vulkan | 480 | 15/15 ✅ | ~20 s |
| Vulkan | 640 | 15/15 ✅ | ~20 s |
| Vulkan | 960 | **6/15** ❌ | ~22 s |

文字内容在所有后端均与 CPU 完全一致；置信度浮动在小数点后 2–3 位。

### 结论

1. **生产用 CPU**。UHD 620 这一档 iGPU 算力 ~440 GFLOPS FP32，与 i7-8550U + AVX2 同一档；
   OCR 是 op 启动开销 > 计算量的小模型，GPU 后端在所有正确性配置下都比 CPU 慢 4–15×。
2. **OpenCL 在所有 spatial 尺寸下正确，首跑慢是 kernel 在线编译**。若以后想压冷启时间，可用
   `MNN::Interpreter::setCacheFile()` 把 OpenCL kernel 二进制 cache 落盘。
3. **Vulkan 后端有已知 bug**：见下节。

## 已知问题

### MNN Vulkan backend 在大 spatial 张量上丢框

复现：`PP-OCRv5_mobile_det.mnn` 输入 `limit_side_len=960`（实际 ~960×480 NCHW）时，Vulkan 后端返回的 DB
heatmap 下半部分概率被压成 0，导致**下半部分文本框全部漏检**（被检出的框文本/坐标/置信度与 CPU 完全一致，**只丢不错**）。
将 `limit_side_len` 调至 ≤ 640 即恢复正确。

判定依据：
- 同硬件、同驱动下 480/640 全跑对，960 才出错 → 不是 Mesa/ANV 驱动问题；
- OpenCL 在 960 下能 15/15 → 不是 MNN 通用 op 实现问题；
- 漏检框沿 H 方向从下往上对齐 → 典型 `dispatch_x = (N+255)/256` 这类 workgroup 切分溢出。

很可能位于 `MNN/source/backend/vulkan/image/execution/` 下某个 op（conv / upsample / element-wise）。
工程上的临时规避：用 Vulkan 时把 `DetOptions::limit_side_len` 显式设为 640。

## 代码导览

| 文件 | 作用 |
|---|---|
| `src/mnn_engine.cpp` | MNN 推理薄封装：load → resize → copyInput → run → copyOutput；支持动态输入 shape |
| `src/preprocess_op.cpp` | `Normalize` / `Permute` / `ResizeImgType0`（DB 检测的 32 对齐 resize）/ `CrnnResizeImg` |
| `src/postprocess_op.cpp` | DB 后处理：`findContours` → `minAreaRect` → Clipper unclip → `minAreaRect`，按 ratio_h/ratio_w 还原到原图 |
| `src/utility.cpp` | `ReadDict` / `GetRotateCropImage`（透视变换 + 自动横置）/ `sorted_boxes` |
| `src/ocr_det.cpp` | DB 检测器；走 ImageNet mean/scale，输出 N×4×2 box 列表 |
| `src/ocr_rec.cpp` | CRNN 识别器；按宽高比分桶 → padding 到批内最大宽 → CTC 解码 |
| `src/paddleocr.cpp` | 高层 PPOCR pipeline：det → sorted_boxes → GetRotateCropImage → rec |
| `main.cpp` | CLI demo，含 `--backend` / `--max-side` 参数 |

## 鸣谢

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) / [PaddleOCR-json](https://github.com/hiroi-sora/PaddleOCR-json) — 前/后处理参考实现
- [MNN](https://github.com/alibaba/MNN) — 推理引擎
- [rust-paddle-ocr](https://github.com/zibo-chen/rust-paddle-ocr) — MNN 模型文件来源、加载流程参考