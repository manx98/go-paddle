#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace paddle_ocr_mnn {

class Normalize {
public:
    // Normalize image to (im - mean) * scale. is_scale=true first divides by 255.
    static void Run(cv::Mat *im, const std::vector<float> &mean,
                    const std::vector<float> &scale, bool is_scale = true);
};

// Convert HWC float Mat into a CHW float buffer.
class Permute {
public:
    static void Run(const cv::Mat *im, float *data);
};

class PermuteBatch {
public:
    static void Run(const std::vector<cv::Mat> &imgs, float *data);
};

// Resize for the DB detection model. Scales so that the longer (or shorter)
// side hits limit_side_len, then snaps to a multiple of 32.
class ResizeImgType0 {
public:
    static void Run(const cv::Mat &img, cv::Mat &resize_img,
                    const std::string &limit_type, int limit_side_len,
                    float &ratio_h, float &ratio_w);
};

// Resize for the CRNN recognition model. Keeps the height fixed and pads width.
class CrnnResizeImg {
public:
    static void Run(const cv::Mat &img, cv::Mat &resize_img, float wh_ratio,
                    const std::vector<int> &rec_image_shape = {3, 48, 320});
};

}  // namespace paddle_ocr_mnn