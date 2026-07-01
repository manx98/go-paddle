#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include <opencv2/imgcodecs.hpp>

#include "paddle_ocr/paddleocr.h"

namespace {

const char *kUsage =
    "Usage: paddle_ocr_demo [--backend cpu|vulkan|opencl] [--max-side N]\n"
    "                       <image_path> [det_model] [rec_model] [labels.txt]\n";

int ParseBackend(const std::string &name) {
    // MNNForwardType: 0=CPU, 3=OpenCL, 7=Vulkan
    if (name == "vulkan") return 7;
    if (name == "opencl") return 3;
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    std::string backend_name = "cpu";
    int max_side = 0;  // 0 = use default in DetOptions
    int positional_start = 1;
    while (positional_start + 1 < argc) {
        if (std::strcmp(argv[positional_start], "--backend") == 0) {
            backend_name = argv[positional_start + 1];
            positional_start += 2;
        } else if (std::strcmp(argv[positional_start], "--max-side") == 0) {
            max_side = std::atoi(argv[positional_start + 1]);
            positional_start += 2;
        } else {
            break;
        }
    }
    if (argc < positional_start + 1) {
        std::cerr << kUsage;
        return 1;
    }
    const std::string image_path = argv[positional_start];
    const std::string det_model =
        argc > positional_start + 1 ? argv[positional_start + 1]
                                    : "models/PP-OCRv5_mobile_det.mnn";
    const std::string rec_model =
        argc > positional_start + 2 ? argv[positional_start + 2]
                                    : "models/PP-OCRv5_mobile_rec.mnn";
    const std::string label_path =
        argc > positional_start + 3 ? argv[positional_start + 3]
                                    : "models/ppocr_keys_v5.txt";

    cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Failed to read image: " << image_path << std::endl;
        return 1;
    }

    const int forward_type = ParseBackend(backend_name);
    std::cout << "Backend: " << backend_name
              << " (forward_type=" << forward_type << ")" << std::endl;

    paddle_ocr_mnn::DetOptions det_opts;
    paddle_ocr_mnn::RecOptions rec_opts;
    det_opts.forward_type = forward_type;
    rec_opts.forward_type = forward_type;
    if (max_side > 0) {
        det_opts.limit_side_len = max_side;
        std::cout << "limit_side_len=" << max_side << std::endl;
    }

    auto load_start = std::chrono::steady_clock::now();
    paddle_ocr_mnn::PPOCR ocr(det_model, rec_model, label_path, det_opts, rec_opts);
    auto load_end = std::chrono::steady_clock::now();

    auto run_start = std::chrono::steady_clock::now();
    const auto results = ocr.Run(img);
    auto run_end = std::chrono::steady_clock::now();

    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::cout << "Load:  " << ms(load_start, load_end) << " ms" << std::endl;
    std::cout << "Run:   " << ms(run_start, run_end) << " ms" << std::endl;
    std::cout << "Detected " << results.size() << " text region(s):" << std::endl;
    for (size_t i = 0; i < results.size(); ++i) {
        const auto &r = results[i];
        std::cout << "[" << i << "] score=" << r.score << " text=" << r.text
                  << " box=";
        for (const auto &p : r.box) std::cout << "(" << p[0] << "," << p[1] << ")";
        std::cout << std::endl;
    }
    return EXIT_SUCCESS;
}