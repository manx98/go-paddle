#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace paddle_ocr_mnn {

struct OCRPredictResult {
    std::vector<std::vector<int>> box;  // 4 points, clockwise from top-left
    std::string text;
    float score = -1.0f;
};

class Utility {
public:
    static std::vector<std::string> ReadDict(const std::string &path);

    // Crop the rotated text region defined by `box` from `srcimage`,
    // rotating tall boxes 90° so the result reads horizontally.
    static cv::Mat GetRotateCropImage(const cv::Mat &srcimage,
                                       const std::vector<std::vector<int>> &box);

    static std::vector<int> argsort(const std::vector<float> &array);

    static void sorted_boxes(std::vector<OCRPredictResult> &ocr_result);
};

}  // namespace paddle_ocr_mnn