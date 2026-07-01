// Lightweight MNN inference wrapper used by the PaddleOCR-MNN pipeline.
// Supports loading a model from file, dynamic input reshape, and a single-input/
// single-output blocking inference call.

#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>

namespace paddle_ocr_mnn {

struct EngineConfig {
    int thread_count = 4;
    // 0 = Normal, 1 = Low (faster), 2 = High (more accurate)
    int precision_mode = 0;
    // MNNForwardType: 0 = CPU
    int forward_type = 0;
};

class MnnEngine {
public:
    MnnEngine();
    ~MnnEngine();

    MnnEngine(const MnnEngine &) = delete;
    MnnEngine &operator=(const MnnEngine &) = delete;

    // Load a model from a .mnn file.
    bool LoadFromFile(const std::string &model_path, const EngineConfig &cfg);

    // Reshape the (single) input tensor and rebuild the session if needed.
    // shape uses NCHW convention. Must be called before every inference whose
    // shape differs from the last one.
    void Reshape(const std::vector<int> &shape);

    // Copy `data` (NCHW float, length = product(shape)) into the input tensor.
    void CopyInput(const float *data, size_t size);

    // Run the session.
    bool Run();

    // Output handling.
    std::vector<int> OutputShape() const;
    // Copy output to dst. dst.size() must equal product(OutputShape()).
    void CopyOutput(std::vector<float> &dst) const;

private:
    void RefreshTensors();

    std::shared_ptr<MNN::Interpreter> interpreter_;
    MNN::Session *session_{nullptr};
    MNN::Tensor *input_tensor_{nullptr};
    MNN::Tensor *output_tensor_{nullptr};
    MNN::ScheduleConfig schedule_;
    MNN::BackendConfig backend_;
    mutable std::mutex mutex_;
};

}  // namespace paddle_ocr_mnn