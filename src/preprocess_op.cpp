#include "paddle_ocr/preprocess_op.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace paddle_ocr_mnn {

void Normalize::Run(cv::Mat *im, const std::vector<float> &mean,
                    const std::vector<float> &scale, bool is_scale) {
    double e = 1.0;
    if (is_scale) {
        e /= 255.0;
    }
    im->convertTo(*im, CV_32FC3, e);
    std::vector<cv::Mat> channels(3);
    cv::split(*im, channels);
    for (size_t i = 0; i < channels.size(); ++i) {
        channels[i].convertTo(channels[i], CV_32FC1, scale[i],
                              (0.0 - mean[i]) * scale[i]);
    }
    cv::merge(channels, *im);
}

void Permute::Run(const cv::Mat *im, float *data) {
    const int rh = im->rows;
    const int rw = im->cols;
    const int rc = im->channels();
    for (int i = 0; i < rc; ++i) {
        cv::extractChannel(*im, cv::Mat(rh, rw, CV_32FC1, data + i * rh * rw), i);
    }
}

void PermuteBatch::Run(const std::vector<cv::Mat> &imgs, float *data) {
    for (size_t j = 0; j < imgs.size(); ++j) {
        const int rh = imgs[j].rows;
        const int rw = imgs[j].cols;
        const int rc = imgs[j].channels();
        for (int i = 0; i < rc; ++i) {
            cv::extractChannel(imgs[j],
                               cv::Mat(rh, rw, CV_32FC1,
                                       data + (j * rc + i) * rh * rw), i);
        }
    }
}

void ResizeImgType0::Run(const cv::Mat &img, cv::Mat &resize_img,
                         const std::string &limit_type, int limit_side_len,
                         float &ratio_h, float &ratio_w) {
    int w = img.cols;
    int h = img.rows;
    float ratio = 1.f;
    if (limit_type == "min") {
        int min_wh = std::min(h, w);
        if (min_wh < limit_side_len) {
            ratio = (h < w) ? static_cast<float>(limit_side_len) / h
                            : static_cast<float>(limit_side_len) / w;
        }
    } else {
        int max_wh = std::max(h, w);
        if (max_wh > limit_side_len) {
            ratio = (h > w) ? static_cast<float>(limit_side_len) / h
                            : static_cast<float>(limit_side_len) / w;
        }
    }

    int resize_h = static_cast<int>(h * ratio);
    int resize_w = static_cast<int>(w * ratio);

    resize_h = std::max(static_cast<int>(std::round(resize_h / 32.0f) * 32), 32);
    resize_w = std::max(static_cast<int>(std::round(resize_w / 32.0f) * 32), 32);

    cv::resize(img, resize_img, cv::Size(resize_w, resize_h));
    ratio_h = static_cast<float>(resize_h) / h;
    ratio_w = static_cast<float>(resize_w) / w;
}

void CrnnResizeImg::Run(const cv::Mat &img, cv::Mat &resize_img, float wh_ratio,
                        const std::vector<int> &rec_image_shape) {
    int imgH = rec_image_shape[1];
    int imgW = rec_image_shape[2];

    imgW = static_cast<int>(imgH * wh_ratio);

    const float ratio = static_cast<float>(img.cols) / img.rows;
    int resize_w;
    if (std::ceil(imgH * ratio) > imgW) {
        resize_w = imgW;
    } else {
        resize_w = static_cast<int>(std::ceil(imgH * ratio));
    }

    cv::resize(img, resize_img, cv::Size(resize_w, imgH), 0.f, 0.f,
               cv::INTER_LINEAR);
    cv::copyMakeBorder(resize_img, resize_img, 0, 0, 0,
                       imgW - resize_img.cols, cv::BORDER_CONSTANT,
                       cv::Scalar(0, 0, 0));
}

}  // namespace paddle_ocr_mnn