#include "paddle_ocr/utility.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

#include <opencv2/imgproc.hpp>

namespace paddle_ocr_mnn {

std::vector<std::string> Utility::ReadDict(const std::string &path) {
    std::ifstream in(path);
    std::vector<std::string> lines;
    if (!in) {
        std::cerr << "Utility::ReadDict: cannot open " << path << std::endl;
        return lines;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
    }
    return lines;
}

cv::Mat Utility::GetRotateCropImage(const cv::Mat &srcimage,
                                     const std::vector<std::vector<int>> &box) {
    cv::Mat image;
    srcimage.copyTo(image);
    auto points = box;

    int x_collect[4] = {box[0][0], box[1][0], box[2][0], box[3][0]};
    int y_collect[4] = {box[0][1], box[1][1], box[2][1], box[3][1]};
    int left   = *std::min_element(x_collect, x_collect + 4);
    int right  = *std::max_element(x_collect, x_collect + 4);
    int top    = *std::min_element(y_collect, y_collect + 4);
    int bottom = *std::max_element(y_collect, y_collect + 4);

    left   = std::max(0, left);
    top    = std::max(0, top);
    right  = std::min(image.cols, right);
    bottom = std::min(image.rows, bottom);

    cv::Mat img_crop;
    image(cv::Rect(left, top, right - left, bottom - top)).copyTo(img_crop);

    for (auto &p : points) {
        p[0] -= left;
        p[1] -= top;
    }

    int img_crop_width  = static_cast<int>(std::sqrt(std::pow(points[0][0] - points[1][0], 2) +
                                                     std::pow(points[0][1] - points[1][1], 2)));
    int img_crop_height = static_cast<int>(std::sqrt(std::pow(points[0][0] - points[3][0], 2) +
                                                     std::pow(points[0][1] - points[3][1], 2)));

    cv::Point2f pts_std[4] = {
        {0.f, 0.f},
        {static_cast<float>(img_crop_width), 0.f},
        {static_cast<float>(img_crop_width), static_cast<float>(img_crop_height)},
        {0.f, static_cast<float>(img_crop_height)},
    };
    cv::Point2f pointsf[4] = {
        {static_cast<float>(points[0][0]), static_cast<float>(points[0][1])},
        {static_cast<float>(points[1][0]), static_cast<float>(points[1][1])},
        {static_cast<float>(points[2][0]), static_cast<float>(points[2][1])},
        {static_cast<float>(points[3][0]), static_cast<float>(points[3][1])},
    };

    cv::Mat M = cv::getPerspectiveTransform(pointsf, pts_std);

    cv::Mat dst_img;
    cv::warpPerspective(img_crop, dst_img, M,
                        cv::Size(img_crop_width, img_crop_height),
                        cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    if (static_cast<float>(dst_img.rows) >= static_cast<float>(dst_img.cols) * 1.5f) {
        cv::Mat rotated;
        cv::transpose(dst_img, rotated);
        cv::flip(rotated, rotated, 0);
        return rotated;
    }
    return dst_img;
}

std::vector<int> Utility::argsort(const std::vector<float> &array) {
    std::vector<int> idx(array.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
    std::sort(idx.begin(), idx.end(),
              [&array](int a, int b) { return array[a] < array[b]; });
    return idx;
}

namespace {
bool box_less(const OCRPredictResult &a, const OCRPredictResult &b) {
    if (a.box[0][1] != b.box[0][1]) return a.box[0][1] < b.box[0][1];
    return a.box[0][0] < b.box[0][0];
}
}  // namespace

void Utility::sorted_boxes(std::vector<OCRPredictResult> &ocr_result) {
    std::sort(ocr_result.begin(), ocr_result.end(), box_less);
    if (ocr_result.empty()) return;
    for (size_t i = 0; i + 1 < ocr_result.size(); ++i) {
        for (int j = static_cast<int>(i); j >= 0; --j) {
            if (std::abs(ocr_result[j + 1].box[0][1] - ocr_result[j].box[0][1]) < 10 &&
                ocr_result[j + 1].box[0][0] < ocr_result[j].box[0][0]) {
                std::swap(ocr_result[j], ocr_result[j + 1]);
            }
        }
    }
}

}  // namespace paddle_ocr_mnn