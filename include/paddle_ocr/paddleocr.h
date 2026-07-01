#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "paddle_ocr/ocr_det.h"
#include "paddle_ocr/ocr_rec.h"
#include "paddle_ocr/utility.h"

namespace paddle_ocr_mnn {

class PPOCR {
public:
    PPOCR(const std::string &det_model_path,
          const std::string &rec_model_path,
          const std::string &label_path,
          const DetOptions &det_opts = {},
          const RecOptions &rec_opts = {});

    // det+rec on a single image. Returns sorted results (top-to-bottom, then left-to-right).
    std::vector<OCRPredictResult> Run(const cv::Mat &img);

private:
    std::unique_ptr<DBDetector>      detector_;
    std::unique_ptr<CRNNRecognizer>  recognizer_;
};

}  // namespace paddle_ocr_mnn