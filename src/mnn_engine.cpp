#include "paddle_ocr/mnn_engine.h"

#include <cstring>
#include <stdexcept>

namespace paddle_ocr_mnn {

MnnEngine::MnnEngine() = default;

MnnEngine::~MnnEngine() {
    if (interpreter_ && session_) {
        interpreter_->releaseSession(session_);
        session_ = nullptr;
    }
}

bool MnnEngine::LoadFromFile(const std::string &model_path, const EngineConfig &cfg) {
    interpreter_.reset(MNN::Interpreter::createFromFile(model_path.c_str()),
                       [](MNN::Interpreter *p) { MNN::Interpreter::destroy(p); });
    if (!interpreter_) {
        return false;
    }

    schedule_.type = static_cast<MNNForwardType>(cfg.forward_type);
    schedule_.numThread = cfg.thread_count > 0 ? cfg.thread_count : 1;

    switch (cfg.precision_mode) {
        case 1: backend_.precision = MNN::BackendConfig::Precision_Low;    break;
        case 2: backend_.precision = MNN::BackendConfig::Precision_High;   break;
        default: backend_.precision = MNN::BackendConfig::Precision_Normal; break;
    }
    schedule_.backendConfig = &backend_;

    session_ = interpreter_->createSession(schedule_);
    if (!session_) {
        return false;
    }
    RefreshTensors();
    return true;
}

void MnnEngine::RefreshTensors() {
    auto inputs = interpreter_->getSessionInputAll(session_);
    if (inputs.empty()) {
        throw std::runtime_error("MnnEngine: model has no input tensor");
    }
    input_tensor_ = inputs.begin()->second;

    auto outputs = interpreter_->getSessionOutputAll(session_);
    if (outputs.empty()) {
        throw std::runtime_error("MnnEngine: model has no output tensor");
    }
    output_tensor_ = outputs.begin()->second;
}

void MnnEngine::Reshape(const std::vector<int> &shape) {
    interpreter_->resizeTensor(input_tensor_, shape);
    interpreter_->resizeSession(session_);
    // Resize can invalidate tensor pointers.
    RefreshTensors();
}

void MnnEngine::CopyInput(const float *data, size_t size) {
    MNN::Tensor host(input_tensor_, MNN::Tensor::CAFFE);
    if (host.elementSize() != static_cast<int>(size)) {
        throw std::runtime_error("MnnEngine::CopyInput size mismatch: tensor=" +
                                 std::to_string(host.elementSize()) +
                                 " given=" + std::to_string(size));
    }
    std::memcpy(host.host<float>(), data, size * sizeof(float));
    input_tensor_->copyFromHostTensor(&host);
}

bool MnnEngine::Run() {
    std::lock_guard<std::mutex> lk(mutex_);
    return interpreter_->runSession(session_) == MNN::NO_ERROR;
}

std::vector<int> MnnEngine::OutputShape() const {
    auto s = output_tensor_->shape();
    return {s.begin(), s.end()};
}

void MnnEngine::CopyOutput(std::vector<float> &dst) const {
    MNN::Tensor host(output_tensor_, MNN::Tensor::CAFFE);
    output_tensor_->copyToHostTensor(&host);
    const auto n = static_cast<size_t>(host.elementSize());
    dst.resize(n);
    std::memcpy(dst.data(), host.host<float>(), n * sizeof(float));
}

}  // namespace paddle_ocr_mnn