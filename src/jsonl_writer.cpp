#include "qort/jsonl_writer.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "qort/json.hpp"

namespace qort {

void write_generic_jsonl(const std::string& path, const std::vector<GenericRecord>& records) {
  auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open output JSONL: " + path);
  }
  for (const auto& r : records) {
    out << "{\"id\":" << json_escape(r.id)
        << ",\"task\":" << json_escape(r.task)
        << ",\"filter\":" << json_escape(r.filter)
        << ",\"metric\":" << json_escape(r.metric);
    if (r.is_bool) {
      out << ",\"correct\":" << (r.bool_val ? "true" : "false");
    } else {
      out << ",\"score\":" << format_finite_double(r.score_val, 10);
    }
    if (!r.doc_hash.empty()) {
      out << ",\"doc_hash\":" << json_escape(r.doc_hash);
    }
    if (!r.target_hash.empty()) {
      out << ",\"target_hash\":" << json_escape(r.target_hash);
    }
    out << "}\n";
  }
  if (!out) {
    throw std::runtime_error("Write failed for JSONL: " + path);
  }
}

}  // namespace qort
