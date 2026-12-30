#pragma once

#include <string>
#include <vector>

namespace qort {

struct GenericRecord {
  std::string id;
  std::string task;
  std::string filter{"none"};
  std::string metric;
  bool is_bool{false};
  bool bool_val{false};
  double score_val{0.0};
  std::string doc_hash;
  std::string target_hash;
};

void write_generic_jsonl(const std::string& path, const std::vector<GenericRecord>& records);

}  // namespace qort
