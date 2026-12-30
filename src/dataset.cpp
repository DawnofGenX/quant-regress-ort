#include "qort/dataset.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "qort/json.hpp"
#include "qort/sha256.hpp"

namespace qort {
namespace {

size_t dtype_size(TensorDType dt) {
  switch (dt) {
    case TensorDType::Float32: return 4;
    case TensorDType::Int64: return 8;
    case TensorDType::Uint8: return 1;
  }
  throw std::invalid_argument("Unsupported dtype");
}

TensorDType parse_dtype(const std::string& s) {
  if (s == "float32" || s == "f32" || s == "float") return TensorDType::Float32;
  if (s == "int64" || s == "i64") return TensorDType::Int64;
  if (s == "uint8" || s == "u8") return TensorDType::Uint8;
  throw std::invalid_argument("Unsupported tensor dtype: " + s);
}

size_t num_elements(const std::vector<int64_t>& shape) {
  size_t total = 1;
  for (int64_t d : shape) {
    if (d <= 0) throw std::invalid_argument("Tensor shape dimension must be positive");
    total *= static_cast<size_t>(d);
  }
  return total;
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("Cannot open tensor file: " + path);
  std::streamsize sz = in.tellg();
  if (sz < 0) throw std::runtime_error("Failed to stat tensor file: " + path);
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> data(static_cast<size_t>(sz));
  if (sz > 0) {
    in.read(reinterpret_cast<char*>(data.data()), sz);
    if (!in) throw std::runtime_error("Failed reading tensor file: " + path);
  }
  return data;
}

std::vector<uint8_t> strip_npy_header(const std::vector<uint8_t>& raw, const std::string& path) {
  // NumPy .npy magic: \x93NUMPY
  if (raw.size() < 10 || raw[0] != 0x93 || raw[1] != 'N' || raw[2] != 'U' || raw[3] != 'M' ||
      raw[4] != 'P' || raw[5] != 'Y') {
    throw std::runtime_error("Invalid .npy magic in: " + path);
  }
  uint8_t major = raw[6];
  size_t header_len = 0;
  size_t data_offset = 0;
  if (major == 1) {
    header_len = static_cast<size_t>(raw[8]) | (static_cast<size_t>(raw[9]) << 8);
    data_offset = 10 + header_len;
  } else if (major == 2 || major == 3) {
    if (raw.size() < 12) throw std::runtime_error("Truncated .npy header in: " + path);
    header_len = static_cast<size_t>(raw[8]) | (static_cast<size_t>(raw[9]) << 8) |
                 (static_cast<size_t>(raw[10]) << 16) | (static_cast<size_t>(raw[11]) << 24);
    data_offset = 12 + header_len;
  } else {
    throw std::runtime_error("Unsupported .npy format version in: " + path);
  }
  if (data_offset > raw.size()) throw std::runtime_error("Corrupt .npy header length in: " + path);
  return std::vector<uint8_t>(raw.begin() + static_cast<std::ptrdiff_t>(data_offset), raw.end());
}

}  // namespace

TensorData load_tensor_file(const std::string& name,
                            const std::string& path,
                            TensorDType dtype,
                            const std::vector<int64_t>& shape) {
  auto raw = read_file_bytes(path);
  bool is_npy = std::filesystem::path(path).extension() == ".npy";
  std::vector<uint8_t> payload = is_npy ? strip_npy_header(raw, path) : std::move(raw);
  size_t expected = num_elements(shape) * dtype_size(dtype);
  if (payload.size() != expected) {
    throw std::runtime_error("Tensor size mismatch for '" + name + "' (" + path + "): expected " +
                             std::to_string(expected) + " bytes, got " + std::to_string(payload.size()));
  }
  return TensorData{name, dtype, shape, std::move(payload)};
}

std::vector<DatasetSample> load_dataset_manifest(const std::string& manifest_path) {
  std::ifstream in(manifest_path);
  if (!in) throw std::runtime_error("Cannot open dataset manifest: " + manifest_path);
  std::filesystem::path base_dir = std::filesystem::path(manifest_path).parent_path();

  std::vector<DatasetSample> samples;
  std::string line;
  size_t lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) continue;
    JsonValue row = parse_json(line);
    if (!row.is_object()) {
      throw std::runtime_error(manifest_path + ":" + std::to_string(lineno) + ": expected JSON object");
    }
    const auto* id_v = row.find("id");
    const auto* inputs_v = row.find("inputs");
    if (!id_v || !id_v->is_string() || !inputs_v || !inputs_v->is_array()) {
      throw std::runtime_error(manifest_path + ":" + std::to_string(lineno) +
                               ": missing required string 'id' or array 'inputs'");
    }

    DatasetSample s;
    s.id = id_v->as_string();
    const auto* task_v = row.find("task");
    s.task = (task_v && task_v->is_string()) ? task_v->as_string() : "default";

    Sha256 doc_h;
    const uint8_t sep = 0;
    doc_h.update(s.id);
    doc_h.update(&sep, 1);
    doc_h.update(s.task);

    for (const auto& inp : inputs_v->as_array()) {
      const auto* name_v = inp.find("name");
      const auto* dtype_v = inp.find("dtype");
      const auto* shape_v = inp.find("shape");
      const auto* file_v = inp.find("file");
      if (!name_v || !dtype_v || !shape_v || !file_v || !shape_v->is_array()) {
        throw std::runtime_error(manifest_path + ":" + std::to_string(lineno) +
                                 ": input spec must have name, dtype, shape, file");
      }
      std::vector<int64_t> shape;
      for (const auto& d : shape_v->as_array()) {
        shape.push_back(d.as_int64());
      }
      std::filesystem::path fpath = file_v->as_string();
      if (fpath.is_relative()) {
        fpath = base_dir / fpath;
      }
      TensorData td = load_tensor_file(name_v->as_string(), fpath.string(),
                                       parse_dtype(dtype_v->as_string()), shape);
      doc_h.update(&sep, 1);
      doc_h.update(td.name);
      doc_h.update(td.bytes.data(), td.bytes.size());
      s.inputs.push_back(std::move(td));
    }
    s.doc_hash = doc_h.finalize_hex();

    Sha256 tgt_h;
    const auto* label_v = row.find("label");
    const auto* target_v = row.find("target");
    if (label_v && label_v->is_number()) {
      int64_t lbl = label_v->as_int64();
      s.label = lbl;
      std::string lbl_s = "label:" + std::to_string(lbl);
      tgt_h.update(lbl_s);
      s.target_hash = tgt_h.finalize_hex();
    } else if (target_v && target_v->is_array()) {
      std::vector<float> tgt;
      tgt.reserve(target_v->as_array().size());
      for (const auto& x : target_v->as_array()) {
        tgt.push_back(static_cast<float>(x.as_number()));
      }
      tgt_h.update("target:");
      tgt_h.update(reinterpret_cast<const uint8_t*>(tgt.data()), tgt.size() * sizeof(float));
      s.target = std::move(tgt);
      s.target_hash = tgt_h.finalize_hex();
    } else {
      tgt_h.update("none");
      s.target_hash = tgt_h.finalize_hex();
    }
    samples.push_back(std::move(s));
  }

  if (samples.empty()) {
    throw std::runtime_error("Dataset manifest is empty: " + manifest_path);
  }
  return samples;
}

}  // namespace qort
