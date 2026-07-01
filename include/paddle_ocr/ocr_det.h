#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "paddle_ocr/mnn_engine.h"
#include "paddle_ocr/postprocess_op.h"

namespace paddle_ocr_mnn {

struct DetOptions {
    int   cpu_threads      = 4;
    // MNNForwardType: 0=CPU, 3=OpenCL, 7=Vulkan
    int   forward_type     = 0;
    std::string limit_type = "max";
    int   limit_side_len   = 960;
    float det_db_thresh    = 0.3f;     // probability binarization
    float det_db_box_thresh = 0.6f;    // per-box mean score filter
    float det_db_unclip_ratio = 1.5f;  // 1.5 works well for PP-OCRv5
    std::string score_mode = "fast";   // "slow" or "fast"
    bool  use_dilation     = false;
};

class DBDetector {
public:
    DBDetector(const std::string &model_path, const DetOptions &opts = {});

    // Returns boxes for `img` (BGR cv::Mat). Each box is 4 points clockwise from top-left.
    std::vector<std::vector<std::vector<int>>> Run(const cv::Mat &img);

private:
    DetOptions opts_;
    std::unique_ptr<MnnEngine> engine_;
    DBPostProcessor postprocessor_;
    std::vector<float> mean_  = {0.485f, 0.456f, 0.406f};
    std::vector<float> scale_ = {1.f / 0.229f, 1.f / 0.224f, 1.f / 0.225f};
};

}  // namespace paddle_ocr_mnn