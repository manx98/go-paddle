#include "paddle_ocr/paddleocr.h"

namespace paddle_ocr_mnn {

PPOCR::PPOCR(const std::string &det_model_path,
             const std::string &rec_model_path,
             const std::string &label_path,
             const DetOptions &det_opts,
             const RecOptions &rec_opts)
    : detector_(std::make_unique<DBDetector>(det_model_path, det_opts)),
      recognizer_(std::make_unique<CRNNRecognizer>(rec_model_path, label_path, rec_opts)) {}

std::vector<OCRPredictResult> PPOCR::Run(const cv::Mat &img) {
    auto boxes = detector_->Run(img);

    std::vector<OCRPredictResult> results;
    results.reserve(boxes.size());
    for (auto &b : boxes) {
        OCRPredictResult r;
        r.box = std::move(b);
        results.push_back(std::move(r));
    }
    Utility::sorted_boxes(results);

    std::vector<cv::Mat> crops;
    crops.reserve(results.size());
    for (const auto &r : results) {
        crops.push_back(Utility::GetRotateCropImage(img, r.box));
    }

    std::vector<std::string> rec_texts;
    std::vector<float>       rec_scores;
    recognizer_->Run(crops, rec_texts, rec_scores);

    for (size_t i = 0; i < results.size(); ++i) {
        results[i].text  = rec_texts[i];
        results[i].score = rec_scores[i];
    }
    return results;
}

}  // namespace paddle_ocr_mnn