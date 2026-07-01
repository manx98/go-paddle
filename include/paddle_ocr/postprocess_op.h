#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace paddle_ocr_mnn {

class DBPostProcessor {
public:
    // Extract boxes from the binarized score map produced by the DB detector.
    // - pred:    H x W CV_32F probability map.
    // - bitmap:  H x W CV_8U  binarized map (already thresholded).
    // - box_thresh: drop boxes whose mean score is below this.
    // - unclip_ratio: Clipper offset distance = area * ratio / perimeter.
    // - score_mode: "slow" (polygon mean) or "fast" (axis-aligned bbox mean).
    std::vector<std::vector<std::vector<int>>>
    BoxesFromBitmap(const cv::Mat &pred, const cv::Mat &bitmap,
                    float box_thresh, float unclip_ratio,
                    const std::string &score_mode);

    // Scale boxes back to the original image coordinates and drop tiny ones.
    std::vector<std::vector<std::vector<int>>>
    FilterTagDetRes(std::vector<std::vector<std::vector<int>>> boxes,
                    float ratio_h, float ratio_w, const cv::Mat &srcimg);

private:
    cv::RotatedRect UnClip(const std::vector<std::vector<float>> &box,
                           float unclip_ratio);
    void GetContourArea(const std::vector<std::vector<float>> &box,
                        float unclip_ratio, float &distance);
    std::vector<std::vector<float>> GetMiniBoxes(const cv::RotatedRect &box,
                                                  float &ssid);
    float BoxScoreFast(const std::vector<std::vector<float>> &box_array,
                       const cv::Mat &pred);
    float PolygonScoreAcc(const std::vector<cv::Point> &contour,
                           const cv::Mat &pred);
    std::vector<std::vector<int>>
    OrderPointsClockwise(std::vector<std::vector<int>> pts);
};

}  // namespace paddle_ocr_mnn