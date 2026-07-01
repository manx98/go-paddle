#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "paddle_ocr/mnn_engine.h"

namespace paddle_ocr_mnn {

struct RecOptions {
    int cpu_threads   = 4;
    // MNNForwardType: 0=CPU, 3=OpenCL, 7=Vulkan
    int forward_type  = 0;
    int rec_batch_num = 6;
    int rec_img_h     = 48;
    int rec_img_w     = 320;
};

class CRNNRecognizer {
public:
    CRNNRecognizer(const std::string &model_path, const std::string &label_path,
                   const RecOptions &opts = {});

    // Recognize a batch of text-line crops. For each input, writes the decoded
    // text into rec_texts and CTC mean confidence into rec_text_scores.
    void Run(const std::vector<cv::Mat> &img_list,
             std::vector<std::string> &rec_texts,
             std::vector<float> &rec_text_scores);

private:
    RecOptions opts_;
    std::unique_ptr<MnnEngine> engine_;
    std::vector<std::string> label_list_;
    std::vector<float> mean_  = {0.5f, 0.5f, 0.5f};
    std::vector<float> scale_ = {1.f / 0.5f, 1.f / 0.5f, 1.f / 0.5f};
};

}  // namespace paddle_ocr_mnn