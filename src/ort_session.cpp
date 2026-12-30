#include "qort/ort_session.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "qort/sha256.hpp"

namespace qort {
namespace {

std::string elem_type_name(ONNXTensorElementDataType t) {
  switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "uint8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return "int8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return "uint16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: return "int16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "int32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return "bool";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "float16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "float64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return "bfloat16";
    default: return "unknown(" + std::to_string(static_cast<int>(t)) + ")";
  }
}

GraphOptimizationLevel parse_graph_opt(const std::string& level) {
  if (level == "disable") return GraphOptimizationLevel::ORT_DISABLE_ALL;
  if (level == "basic") return GraphOptimizationLevel::ORT_ENABLE_BASIC;
  if (level == "extended") return GraphOptimizationLevel::ORT_ENABLE_EXTENDED;
  if (level == "all") return GraphOptimizationLevel::ORT_ENABLE_ALL;
  throw std::invalid_argument("Invalid graph optimization level: " + level);
}

}  // namespace

struct OrtSessionRunner::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "quant-regress-ort"};
  Ort::SessionOptions opts;
  Ort::Session session{nullptr};
  Ort::MemoryInfo cpu_mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<std::string> output_names;
  std::vector<const char*> output_name_ptrs;
};

OrtSessionRunner::OrtSessionRunner(const std::string& model_path, const SessionConfig& cfg)
    : model_path_(model_path), cfg_(cfg), impl_(new Impl()) {
  if (!std::filesystem::exists(model_path_)) {
    delete impl_;
    throw std::runtime_error("Model file does not exist: " + model_path_);
  }

  impl_->opts.SetIntraOpNumThreads(cfg_.intra_threads);
  impl_->opts.SetInterOpNumThreads(cfg_.inter_threads);
  impl_->opts.SetGraphOptimizationLevel(parse_graph_opt(cfg_.graph_opt));

  if (cfg_.provider == "cuda") {
    const auto providers = Ort::GetAvailableProviders();
    if (std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") == providers.end()) {
      delete impl_;
      throw std::runtime_error(
          "CUDAExecutionProvider requested but unavailable in this ONNX Runtime build");
    }
    const OrtApi& api = Ort::GetApi();
    OrtCUDAProviderOptionsV2* cuda_opts = nullptr;
    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cuda_opts));
    std::string dev_id = std::to_string(cfg_.device_id);
    const char* keys[] = {"device_id"};
    const char* values[] = {dev_id.c_str()};
    try {
      Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda_opts, keys, values, 1));
      Ort::ThrowOnError(api.SessionOptionsAppendExecutionProvider_CUDA_V2(impl_->opts, cuda_opts));
      api.ReleaseCUDAProviderOptions(cuda_opts);
    } catch (...) {
      api.ReleaseCUDAProviderOptions(cuda_opts);
      delete impl_;
      throw;
    }
  } else if (cfg_.provider != "cpu") {
    delete impl_;
    throw std::invalid_argument("Unsupported provider '" + cfg_.provider + "' (expected cpu or cuda)");
  }

  try {
    impl_->session = Ort::Session(impl_->env, model_path_.c_str(), impl_->opts);
    Ort::AllocatorWithDefaultOptions alloc;
    size_t n_out = impl_->session.GetOutputCount();
    impl_->output_names.reserve(n_out);
    for (size_t i = 0; i < n_out; ++i) {
      auto name = impl_->session.GetOutputNameAllocated(i, alloc);
      impl_->output_names.emplace_back(name.get());
    }
    for (const auto& s : impl_->output_names) {
      impl_->output_name_ptrs.push_back(s.c_str());
    }
  } catch (...) {
    delete impl_;
    throw;
  }
}

OrtSessionRunner::~OrtSessionRunner() { delete impl_; }

RunOutput OrtSessionRunner::run(const std::vector<TensorData>& inputs) {
  std::vector<const char*> in_names;
  std::vector<Ort::Value> in_tensors;
  in_names.reserve(inputs.size());
  in_tensors.reserve(inputs.size());

  for (const auto& td : inputs) {
    in_names.push_back(td.name.c_str());
    if (td.dtype == TensorDType::Float32) {
      const float* ptr = reinterpret_cast<const float*>(td.bytes.data());
      size_t count = td.bytes.size() / sizeof(float);
      in_tensors.push_back(Ort::Value::CreateTensor<float>(
          impl_->cpu_mem, const_cast<float*>(ptr), count, td.shape.data(), td.shape.size()));
    } else if (td.dtype == TensorDType::Int64) {
      const int64_t* ptr = reinterpret_cast<const int64_t*>(td.bytes.data());
      size_t count = td.bytes.size() / sizeof(int64_t);
      in_tensors.push_back(Ort::Value::CreateTensor<int64_t>(
          impl_->cpu_mem, const_cast<int64_t*>(ptr), count, td.shape.data(), td.shape.size()));
    } else if (td.dtype == TensorDType::Uint8) {
      const uint8_t* ptr = td.bytes.data();
      size_t count = td.bytes.size();
      in_tensors.push_back(Ort::Value::CreateTensor<uint8_t>(
          impl_->cpu_mem, const_cast<uint8_t*>(ptr), count, td.shape.data(), td.shape.size()));
    } else {
      throw std::invalid_argument("Unsupported input tensor dtype");
    }
  }

  auto t0 = std::chrono::steady_clock::now();
  auto outputs = impl_->session.Run(
      Ort::RunOptions{nullptr},
      in_names.data(),
      in_tensors.data(),
      in_tensors.size(),
      impl_->output_name_ptrs.data(),
      impl_->output_name_ptrs.size());
  auto t1 = std::chrono::steady_clock::now();
  double latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  if (outputs.empty() || !outputs[0].IsTensor()) {
    throw std::runtime_error("Model returned no tensor output");
  }
  auto info = outputs[0].GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  size_t count = info.GetElementCount();
  auto etype = info.GetElementType();

  std::vector<float> vals(count, 0.0f);
  if (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    const float* data = outputs[0].GetTensorData<float>();
    std::memcpy(vals.data(), data, count * sizeof(float));
  } else if (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) {
    const double* data = outputs[0].GetTensorData<double>();
    for (size_t i = 0; i < count; ++i) vals[i] = static_cast<float>(data[i]);
  } else {
    throw std::runtime_error("Unsupported primary output type: " + elem_type_name(etype));
  }

  return RunOutput{std::move(vals), std::move(shape), latency_ms};
}

ModelInspection OrtSessionRunner::inspect() const {
  ModelInspection info;
  info.model_path = model_path_;
  info.model_sha256 = Sha256::digest_file_hex(model_path_);
  info.file_size_bytes = std::filesystem::file_size(model_path_);
  info.ort_version = OrtGetApiBase()->GetVersionString();
  info.available_providers = Ort::GetAvailableProviders();

  Ort::AllocatorWithDefaultOptions alloc;
  for (size_t i = 0; i < impl_->session.GetInputCount(); ++i) {
    auto name = impl_->session.GetInputNameAllocated(i, alloc);
    auto ti = impl_->session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
    info.inputs.push_back(TensorInfo{name.get(), elem_type_name(ti.GetElementType()), ti.GetShape()});
  }
  for (size_t i = 0; i < impl_->session.GetOutputCount(); ++i) {
    auto name = impl_->session.GetOutputNameAllocated(i, alloc);
    auto ti = impl_->session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
    info.outputs.push_back(TensorInfo{name.get(), elem_type_name(ti.GetElementType()), ti.GetShape()});
  }
  return info;
}

double read_peak_rss_mb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      double kb = 0.0;
      if (iss >> kb) return kb / 1024.0;
    }
  }
  return 0.0;
}

}  // namespace qort
