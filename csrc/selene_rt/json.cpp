#include "csrc/selene_rt/json.h"

#include <cstdlib>
#include <limits>
#include <utility>

namespace selene_rt {
namespace {

// The length of the UTF-8 sequence at s[i], or 0 if it is not one.
size_t utf8_sequence(std::string_view s, size_t i) {
  auto byte = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
  auto in = [&](size_t k, unsigned lo, unsigned hi) {
    return k < s.size() && byte(k) >= lo && byte(k) <= hi;
  };
  unsigned c = byte(i);
  if (c < 0x80) return 1;
  if (c >= 0xC2 && c <= 0xDF) return in(i + 1, 0x80, 0xBF) ? 2 : 0;
  if (c == 0xE0) return in(i + 1, 0xA0, 0xBF) && in(i + 2, 0x80, 0xBF) ? 3 : 0;
  if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF)
    return in(i + 1, 0x80, 0xBF) && in(i + 2, 0x80, 0xBF) ? 3 : 0;
  if (c == 0xED) return in(i + 1, 0x80, 0x9F) && in(i + 2, 0x80, 0xBF) ? 3 : 0;
  if (c == 0xF0)
    return in(i + 1, 0x90, 0xBF) && in(i + 2, 0x80, 0xBF) && in(i + 3, 0x80, 0xBF) ? 4 : 0;
  if (c >= 0xF1 && c <= 0xF3)
    return in(i + 1, 0x80, 0xBF) && in(i + 2, 0x80, 0xBF) && in(i + 3, 0x80, 0xBF) ? 4 : 0;
  if (c == 0xF4)
    return in(i + 1, 0x80, 0x8F) && in(i + 2, 0x80, 0xBF) && in(i + 3, 0x80, 0xBF) ? 4 : 0;
  return 0;
}

void append_utf8(std::string& out, uint32_t code) {
  if (code < 0x80) {
    out += static_cast<char>(code);
  } else if (code < 0x800) {
    out += static_cast<char>(0xC0 | (code >> 6));
    out += static_cast<char>(0x80 | (code & 0x3F));
  } else if (code < 0x10000) {
    out += static_cast<char>(0xE0 | (code >> 12));
    out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (code & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (code >> 18));
    out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (code & 0x3F));
  }
}

class Parser {
 public:
  Parser(std::string_view text, std::string* error) : text_(text), error_(error) {}

  std::optional<Json> document() {
    Json value;
    space();
    if (!value_at(value, 0)) return std::nullopt;
    space();
    if (pos_ != text_.size()) {
      fail("text after the value");
      return std::nullopt;
    }
    return value;
  }

 private:
  bool fail(const char* what) {
    if (error_) *error_ = std::string(what) + " at byte " + std::to_string(pos_);
    return false;
  }

  void space() {
    while (pos_ < text_.size() &&
           (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' ||
            text_[pos_] == '\r'))
      pos_++;
  }

  bool word(std::string_view w) {
    if (text_.substr(pos_, w.size()) != w) return false;
    pos_ += w.size();
    return true;
  }

  // `depth` counts the arrays and objects around the value.
  bool value_at(Json& v, int depth) {
    if (pos_ >= text_.size()) return fail("no value");
    v.begin = pos_;
    bool ok;
    char c = text_[pos_];
    if ((c == '{' || c == '[') && depth >= kMaxDepth) return fail("values nested too deep");
    if (c == '{') {
      ok = object(v, depth);
    } else if (c == '[') {
      ok = array(v, depth);
    } else if (c == '"') {
      v.type = Json::Type::kString;
      ok = string(v.string);
    } else if (word("true")) {
      v.type = Json::Type::kBool;
      v.boolean = ok = true;
    } else if (word("false")) {
      v.type = Json::Type::kBool;
      ok = true;
    } else if (word("null")) {
      ok = true;
    } else if (word("NaN")) {
      v.type = Json::Type::kNumber;
      v.number = std::numeric_limits<double>::quiet_NaN();
      ok = true;
    } else if (word("Infinity")) {
      v.type = Json::Type::kNumber;
      v.number = std::numeric_limits<double>::infinity();
      ok = true;
    } else if (word("-Infinity")) {
      v.type = Json::Type::kNumber;
      v.number = -std::numeric_limits<double>::infinity();
      ok = true;
    } else {
      ok = number(v);
    }
    v.end = pos_;
    return ok;
  }

  bool object(Json& v, int depth) {
    v.type = Json::Type::kObject;
    pos_++;
    space();
    if (pos_ < text_.size() && text_[pos_] == '}') {
      pos_++;
      return true;
    }
    while (true) {
      space();
      if (pos_ >= text_.size() || text_[pos_] != '"') return fail("no member name");
      std::string name;
      if (!string(name)) return false;
      if (v.find(name)) return fail("a member named twice");
      space();
      if (pos_ >= text_.size() || text_[pos_] != ':') return fail("no ':' after a member name");
      pos_++;
      space();
      Json member;
      if (!value_at(member, depth + 1)) return false;
      v.members.push_back({std::move(name), std::move(member)});
      space();
      if (pos_ < text_.size() && text_[pos_] == ',') {
        pos_++;
        continue;
      }
      if (pos_ < text_.size() && text_[pos_] == '}') {
        pos_++;
        return true;
      }
      return fail("no ',' or '}' in an object");
    }
  }

  bool array(Json& v, int depth) {
    v.type = Json::Type::kArray;
    pos_++;
    space();
    if (pos_ < text_.size() && text_[pos_] == ']') {
      pos_++;
      return true;
    }
    while (true) {
      space();
      Json item;
      if (!value_at(item, depth + 1)) return false;
      v.items.push_back(std::move(item));
      space();
      if (pos_ < text_.size() && text_[pos_] == ',') {
        pos_++;
        continue;
      }
      if (pos_ < text_.size() && text_[pos_] == ']') {
        pos_++;
        return true;
      }
      return fail("no ',' or ']' in an array");
    }
  }

  bool hex4(uint32_t& code) {
    if (pos_ + 4 > text_.size()) return fail("a short \\u escape");
    code = 0;
    for (int i = 0; i < 4; i++) {
      char c = text_[pos_++];
      code <<= 4;
      if (c >= '0' && c <= '9') {
        code |= c - '0';
      } else if (c >= 'a' && c <= 'f') {
        code |= c - 'a' + 10;
      } else if (c >= 'A' && c <= 'F') {
        code |= c - 'A' + 10;
      } else {
        return fail("a bad \\u escape");
      }
    }
    return true;
  }

  bool string(std::string& out) {
    pos_++;
    while (true) {
      if (pos_ >= text_.size()) return fail("an unterminated string");
      unsigned char c = static_cast<unsigned char>(text_[pos_]);
      if (c == '"') {
        pos_++;
        return true;
      }
      if (c < 0x20) return fail("a control character in a string");
      if (c != '\\') {
        size_t n = utf8_sequence(text_, pos_);
        if (n == 0) return fail("a string that is not UTF-8");
        out.append(text_.substr(pos_, n));
        pos_ += n;
        continue;
      }
      pos_++;
      if (pos_ >= text_.size()) return fail("an unterminated escape");
      char e = text_[pos_++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          uint32_t code = 0;
          if (!hex4(code)) return false;
          if (code >= 0xD800 && code <= 0xDBFF && text_.substr(pos_, 2) == "\\u") {
            size_t mark = pos_;
            pos_ += 2;
            uint32_t low = 0;
            if (!hex4(low)) return false;
            if (low >= 0xDC00 && low <= 0xDFFF) {
              code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
            } else {
              pos_ = mark;
            }
          }
          // Python writes a lone surrogate as an escape; it carries no text here.
          append_utf8(out, code >= 0xD800 && code <= 0xDFFF ? 0xFFFD : code);
          break;
        }
        default:
          return fail("a bad escape");
      }
    }
  }

  bool digits() {
    size_t start = pos_;
    while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') pos_++;
    return pos_ > start;
  }

  bool number(Json& v) {
    size_t start = pos_;
    if (text_[pos_] == '-') pos_++;
    if (pos_ >= text_.size()) return fail("no value");
    if (text_[pos_] == '0') {
      pos_++;
    } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
      digits();
    } else {
      return fail("no value");
    }
    bool integral = true;
    if (pos_ < text_.size() && text_[pos_] == '.') {
      pos_++;
      integral = false;
      if (!digits()) return fail("no digits after '.'");
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      pos_++;
      integral = false;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) pos_++;
      if (!digits()) return fail("no digits in an exponent");
    }
    std::string literal(text_.substr(start, pos_ - start));
    v.type = Json::Type::kNumber;
    v.number = std::strtod(literal.c_str(), nullptr);
    if (integral) {
      // Accumulates negatively, so that int64's minimum fits.
      bool negative = literal[0] == '-';
      int64_t value = 0;
      bool fits = true;
      for (size_t i = negative ? 1 : 0; i < literal.size(); i++) {
        int d = literal[i] - '0';
        if (value < (std::numeric_limits<int64_t>::min() + d) / 10) {
          fits = false;
          break;
        }
        value = value * 10 - d;
      }
      if (fits && !negative && value == std::numeric_limits<int64_t>::min()) fits = false;
      if (fits) {
        v.integral = true;
        v.integer = negative ? value : -value;
      }
    }
    return true;
  }

  std::string_view text_;
  std::string* error_;
  size_t pos_ = 0;
};

}  // namespace

const Json* Json::find(std::string_view name) const {
  for (const JsonMember& member : members) {
    if (member.name == name) return &member.value;
  }
  return nullptr;
}

std::optional<Json> parse_json(std::string_view text, std::string* error) {
  return Parser(text, error).document();
}

void append_json_string(std::string& out, std::string_view s) {
  static const char kHex[] = "0123456789abcdef";
  out += '"';
  for (size_t i = 0; i < s.size();) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == '"' || c == '\\') {
      out += '\\';
      out += static_cast<char>(c);
      i++;
    } else if (c >= 0x20 && c < 0x7F) {
      out += static_cast<char>(c);
      i++;
    } else {
      // Control characters, and anything past ASCII as \u escapes of its code
      // points; a byte that is not UTF-8 becomes U+FFFD.
      uint32_t code = 0xFFFD;
      size_t n = utf8_sequence(s, i);
      if (n == 1) {
        code = c;
      } else if (n == 2) {
        code = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F);
      } else if (n == 3) {
        code = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
      } else if (n == 4) {
        code = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) |
               (s[i + 3] & 0x3F);
      }
      i += n ? n : 1;
      auto escape = [&](uint32_t unit) {
        out += "\\u";
        for (int shift = 12; shift >= 0; shift -= 4) out += kHex[(unit >> shift) & 0xF];
      };
      if (code >= 0x10000) {
        code -= 0x10000;
        escape(0xD800 + (code >> 10));
        escape(0xDC00 + (code & 0x3FF));
      } else {
        escape(code);
      }
    }
  }
  out += '"';
}

}  // namespace selene_rt
