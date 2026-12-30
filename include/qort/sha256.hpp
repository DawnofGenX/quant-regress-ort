#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace qort {

// Pure C++20 FIPS 180-4 SHA-256 returning lowercase 64-char hex digest.
class Sha256 {
 public:
  Sha256();
  void update(const uint8_t* data, size_t len);
  void update(std::string_view sv);
  std::string finalize_hex();

  static std::string digest_hex(const uint8_t* data, size_t len);
  static std::string digest_hex(std::string_view sv);
  static std::string digest_file_hex(const std::string& path);

 private:
  void transform(const uint8_t block[64]);

  uint32_t state_[8];
  uint64_t bit_len_;
  uint8_t buffer_[64];
  size_t buffer_len_;
  bool finalized_;
};

}  // namespace qort
