#include "paddle_ocr/ocr_rec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "paddle_ocr/preprocess_op.h"
#include "paddle_ocr/utility.h"

namespace paddle_ocr_mnn {

CRNNRecognizer::CRNNRecognizer(const std::string &model_path,
                                const std::string &label_path,
                                const RecOptions &opts)
    : opts_(opts), engine_(std::make_unique<MnnEngine>()) {
    EngineConfig cfg;
    cfg.thread_count = opts_.cpu_threads;
    cfg.forward_type = opts_.forward_type;
    if (!engine_->LoadFromFile(model_path, cfg)) {
        throw std::runtime_error("CRNNRecognizer: failed to load model " + model_path);
    }
    label_list_ = Utility::ReadDict(label_path);
    // PaddleOCR CTC convention: index 0 is the blank token, last is a space.
    label_list_.insert(label_list_.begin(), "#");
    label_list_.push_back(" ");
}

void CRNNRecognizer::Run(const std::vector<cv::Mat> &img_list,
                         std::vector<std::string> &rec_texts,
                         std::vector<float> &rec_text_scores) {
    const int img_num = static_cast<int>(img_list.size());
    rec_texts.assign(img_num, "");
    rec_text_scores.assign(img_num, 0.f);
    if (img_num == 0) return;

    // Sort by aspect ratio so each batch shares a similar padded width.
    std::vector<float> width_list;
    width_list.reserve(img_num);
    for (const auto &im : img_list) {
        width_list.push_back(static_cast<float>(im.cols) / im.rows);
    }
    std::vector<int> indices = Utility::argsort(width_list);

    const int imgH = opts_.rec_img_h;
    const int imgW = opts_.rec_img_w;

    for (int beg = 0; beg < img_num; beg += opts_.rec_batch_num) {
        const int end = std::min(img_num, beg + opts_.rec_batch_num);
        const int batch_num = end - beg;

        float max_wh_ratio = static_cast<float>(imgW) / imgH;
        for (int i = beg; i < end; ++i) {
            const auto &im = img_list[indices[i]];
            max_wh_ratio = std::max(max_wh_ratio, static_cast<float>(im.cols) / im.rows);
        }

        int batch_width = imgW;
        std::vector<cv::Mat> norm_batch;
        norm_batch.reserve(batch_num);
        for (int i = beg; i < end; ++i) {
            cv::Mat resized;
            CrnnResizeImg::Run(img_list[indices[i]], resized, max_wh_ratio,
                               {3, imgH, imgW});
            Normalize::Run(&resized, mean_, scale_, true);
            batch_width = std::max(batch_width, resized.cols);
            norm_batch.push_back(std::move(resized));
        }

        std::vector<float> input(static_cast<size_t>(batch_num) * 3 * imgH * batch_width, 0.f);
        PermuteBatch::Run(norm_batch, input.data());

        engine_->Reshape({batch_num, 3, imgH, batch_width});
        engine_->CopyInput(input.data(), input.size());
        if (!engine_->Run()) {
            throw std::runtime_error("CRNNRecognizer: inference failed");
        }

        std::vector<float> predict;
        engine_->CopyOutput(predict);
        auto shape = engine_->OutputShape();  // [N, T, C]
        if (shape.size() != 3) {
            throw std::runtime_error("CRNNRecognizer: unexpected output rank");
        }
        const int seq_len    = shape[1];
        const int num_classes = shape[2];

        for (int m = 0; m < shape[0]; ++m) {
            std::string str_res;
            int   last_index = 0;
            float score      = 0.f;
            int   count      = 0;
            for (int n = 0; n < seq_len; ++n) {
                const float *probs = &predict[(m * seq_len + n) * num_classes];
                int argmax_idx = static_cast<int>(
                    std::distance(probs, std::max_element(probs, probs + num_classes)));
                float max_val = probs[argmax_idx];
                if (argmax_idx > 0 && !(n > 0 && argmax_idx == last_index)) {
                    score += max_val;
                    count += 1;
                    if (argmax_idx < static_cast<int>(label_list_.size())) {
                        str_res += label_list_[argmax_idx];
                    }
                }
                last_index = argmax_idx;
            }
            if (count > 0) {
                score /= count;
            }
            if (std::isnan(score)) continue;
            rec_texts[indices[beg + m]]       = str_res;
            rec_text_scores[indices[beg + m]] = score;
        }
    }
}

}  // namespace paddle_ocr_mnn