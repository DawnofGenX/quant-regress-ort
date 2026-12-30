#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "qort/dataset.hpp"

namespace qort {

struct TensorInfo {
  std::string name;
  std::string elem_type;
  std::vector<int64_t> shape;
};

struct ModelInspection {
  std::string model_path;
  std::string model_sha256;
  uint64_t file_size_bytes{0};
  std::string ort_version;
  std::vector<std::string> available_providers;
  std::vector<TensorInfo> inputs;
  std::vector<TensorInfo> outputs;
};

struct SessionConfig {
  std::string provider{"cpu"};  // "cpu" or "cuda"
  int device_id{0};
  std::string graph_opt{"all"};  // "disable" | "basic" | "extended" | "all"
  int intra_threads{4};
  int inter_threads{1};
};

struct RunOutput {
  std::vector<float> values;  // flattened primary output tensor (cast to float32 if needed)
  std::vector<int64_t> shape;
  double latency_ms{0.0};
};

class OrtSessionRunner {
 public:
  OrtSessionRunner(const std::string& model_path, const SessionConfig& cfg);
  ~OrtSessionRunner();

  OrtSessionRunner(const OrtSessionRunner&) = delete;
  OrtSessionRunner& operator=(const OrtSessionRunner&) = delete;

  RunOutput run(const std::vector<TensorData>& inputs);
  ModelInspection inspect() const;
  const SessionConfig& config() const { return cfg_; }
  const std::string& model_path() const { return model_path_; }

 private:
  struct Impl;
  std::string model_path_;
  SessionConfig cfg_;
  Impl* impl_;
};

// Reads process peak RSS (VmHWM) in megabytes from /proc/self/status.
double read_peak_rss_mb();

}  // namespace qort
