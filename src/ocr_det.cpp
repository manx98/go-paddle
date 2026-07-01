#include "paddle_ocr/ocr_det.h"

#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "paddle_ocr/preprocess_op.h"

namespace paddle_ocr_mnn {

DBDetector::DBDetector(const std::string &model_path, const DetOptions &opts)
    : opts_(opts), engine_(std::make_unique<MnnEngine>()) {
    EngineConfig cfg;
    cfg.thread_count = opts_.cpu_threads;
    cfg.forward_type = opts_.forward_type;
    if (!engine_->LoadFromFile(model_path, cfg)) {
        throw std::runtime_error("DBDetector: failed to load model " + model_path);
    }
}

std::vector<std::vector<std::vector<int>>> DBDetector::Run(const cv::Mat &img) {
    float ratio_h = 1.f, ratio_w = 1.f;

    cv::Mat resized;
    ResizeImgType0::Run(img, resized, opts_.limit_type, opts_.limit_side_len,
                        ratio_h, ratio_w);

    cv::Mat normalized = resized.clone();
    Normalize::Run(&normalized, {0.485f, 0.456f, 0.406f},
                   {1.f / 0.229f, 1.f / 0.224f, 1.f / 0.225f}, true);

    std::vector<float> input(1 * 3 * normalized.rows * normalized.cols, 0.f);
    Permute::Run(&normalized, input.data());

    engine_->Reshape({1, 3, normalized.rows, normalized.cols});
    engine_->CopyInput(input.data(), input.size());
    if (!engine_->Run()) {
        throw std::runtime_error("DBDetector: inference failed");
    }

    std::vector<float> out_data;
    engine_->CopyOutput(out_data);
    auto out_shape = engine_->OutputShape();  // [1, 1, H, W]
    if (out_shape.size() < 4) {
        throw std::runtime_error("DBDetector: unexpected output rank");
    }
    const int H = out_shape[out_shape.size() - 2];
    const int W = out_shape[out_shape.size() - 1];

    cv::Mat pred(H, W, CV_32F);
    std::memcpy(pred.data, out_data.data(), out_data.size() * sizeof(float));

    cv::Mat cbuf(H, W, CV_8UC1);
    for (int i = 0; i < H * W; ++i) {
        cbuf.data[i] = static_cast<unsigned char>(out_data[i] * 255.f);
    }

    cv::Mat bit_map;
    cv::threshold(cbuf, bit_map, opts_.det_db_thresh * 255.0, 255,
                  cv::THRESH_BINARY);
    if (opts_.use_dilation) {
        cv::Mat ele = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));
        cv::dilate(bit_map, bit_map, ele);
    }

    auto boxes = postprocessor_.BoxesFromBitmap(pred, bit_map,
                                                opts_.det_db_box_thresh,
                                                opts_.det_db_unclip_ratio,
                                                opts_.score_mode);
    boxes = postprocessor_.FilterTagDetRes(boxes, ratio_h, ratio_w, img);
    return boxes;
}

}  // namespace paddle_ocr_mnn