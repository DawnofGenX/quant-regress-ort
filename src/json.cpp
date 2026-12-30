#include "qort/json.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace qort {
namespace {

class Parser {
 public:
  explicit Parser(std::string_view s) : s_(s), i_(0) {}

  JsonValue parse() {
    skip_ws();
    JsonValue v = parse_value();
    skip_ws();
    if (i_ != s_.size()) {
      throw std::runtime_error("JSON: trailing characters at position " + std::to_string(i_));
    }
    return v;
  }

 private:
  void skip_ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) {
      ++i_;
    }
  }

  JsonValue parse_value() {
    if (i_ >= s_.size()) throw std::runtime_error("JSON: unexpected end of input");
    char c = s_[i_];
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') return JsonValue{parse_string()};
    if (c == 't') return parse_literal("true", JsonValue{true});
    if (c == 'f') return parse_literal("false", JsonValue{false});
    if (c == 'n') return parse_literal("null", JsonValue{nullptr});
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
    throw std::runtime_error(std::string("JSON: unexpected char '") + c + "' at " + std::to_string(i_));
  }

  JsonValue parse_literal(std::string_view lit, JsonValue val) {
    if (s_.substr(i_, lit.size()) != lit) {
      throw std::runtime_error("JSON: expected literal " + std::string(lit));
    }
    i_ += lit.size();
    return val;
  }

  void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  uint32_t parse_hex4() {
    if (i_ + 4 > s_.size()) throw std::runtime_error("JSON: truncated \\u escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      char c = s_[i_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else throw std::runtime_error("JSON: invalid hex digit in \\u escape");
    }
    return v;
  }

  std::string parse_string() {
    if (s_[i_] != '"') throw std::runtime_error("JSON: expected '\"'");
    ++i_;
    std::string out;
    while (i_ < s_.size()) {
      char c = s_[i_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (i_ >= s_.size()) throw std::runtime_error("JSON: truncated escape");
        char e = s_[i_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = parse_hex4();
            if (cp >= 0xD800u && cp <= 0xDBFFu && i_ + 2 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
              i_ += 2;
              uint32_t low = parse_hex4();
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
            }
            append_utf8(out, cp);
            break;
          }
          default: throw std::runtime_error("JSON: invalid escape sequence");
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("JSON: unterminated string");
  }

  JsonValue parse_number() {
    size_t start = i_;
    if (s_[i_] == '-') ++i_;
    if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_]))) {
      throw std::runtime_error("JSON: invalid number");
    }
    while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
    if (i_ < s_.size() && s_[i_] == '.') {
      ++i_;
      if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_]))) {
        throw std::runtime_error("JSON: invalid fraction");
      }
      while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
      ++i_;
      if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
      if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_]))) {
        throw std::runtime_error("JSON: invalid exponent");
      }
      while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    std::string tmp(s_.substr(start, i_ - start));
    char* endp = nullptr;
    double val = std::strtod(tmp.c_str(), &endp);
    if (endp != tmp.c_str() + tmp.size() || !std::isfinite(val)) {
      throw std::runtime_error("JSON: invalid or non-finite number: " + tmp);
    }
    return JsonValue{val};
  }

  JsonValue parse_array() {
    ++i_;  // '['
    JsonValue::Array arr;
    skip_ws();
    if (i_ < s_.size() && s_[i_] == ']') {
      ++i_;
      return JsonValue{std::move(arr)};
    }
    while (true) {
      skip_ws();
      arr.push_back(parse_value());
      skip_ws();
      if (i_ >= s_.size()) throw std::runtime_error("JSON: unterminated array");
      if (s_[i_] == ']') {
        ++i_;
        return JsonValue{std::move(arr)};
      }
      if (s_[i_] != ',') throw std::runtime_error("JSON: expected ',' or ']'");
      ++i_;
    }
  }

  JsonValue parse_object() {
    ++i_;  // '{'
    JsonValue::Object obj;
    skip_ws();
    if (i_ < s_.size() && s_[i_] == '}') {
      ++i_;
      return JsonValue{std::move(obj)};
    }
    while (true) {
      skip_ws();
      if (i_ >= s_.size() || s_[i_] != '"') throw std::runtime_error("JSON: expected object key string");
      std::string key = parse_string();
      skip_ws();
      if (i_ >= s_.size() || s_[i_] != ':') throw std::runtime_error("JSON: expected ':'");
      ++i_;
      skip_ws();
      obj[std::move(key)] = parse_value();
      skip_ws();
      if (i_ >= s_.size()) throw std::runtime_error("JSON: unterminated object");
      if (s_[i_] == '}') {
        ++i_;
        return JsonValue{std::move(obj)};
      }
      if (s_[i_] != ',') throw std::runtime_error("JSON: expected ',' or '}'");
      ++i_;
    }
  }

  std::string_view s_;
  size_t i_;
};

}  // namespace

JsonValue parse_json(std::string_view input) {
  Parser p(input);
  return p.parse();
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

std::string format_finite_double(double v, int precision) {
  if (!std::isfinite(v)) {
    throw std::invalid_argument("JSON: refusing to serialize non-finite float");
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*g", precision, v);
  return std::string(buf);
}

}  // namespace qort
