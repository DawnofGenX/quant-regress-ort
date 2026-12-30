#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace qort {

enum class TensorDType { Float32, Int64, Uint8 };

struct TensorData {
  std::string name;
  TensorDType dtype{TensorDType::Float32};
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

struct DatasetSample {
  std::string id;
  std::string task;
  std::vector<TensorData> inputs;
  std::optional<int64_t> label;
  std::optional<std::vector<float>> target;
  std::string doc_hash;
  std::string target_hash;
};

// Reads a little-endian raw .bin or NumPy .npy tensor file.
TensorData load_tensor_file(const std::string& name,
                            const std::string& path,
                            TensorDType dtype,
                            const std::vector<int64_t>& shape);

// Loads a dataset manifest JSONL where relative paths resolve against the manifest directory.
std::vector<DatasetSample> load_dataset_manifest(const std::string& manifest_path);

}  // namespace qort
