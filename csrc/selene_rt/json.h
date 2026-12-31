// A strict JSON reader for the records of jax_titan.runtime.events, and the
// string escaping of the records the agent writes.
//
// The grammar is RFC 8259's with the three words Python's json module writes
// for non-finite floats (NaN, Infinity, -Infinity), which a trainer sends for
// a non-finite loss. One value, with at most kMaxDepth arrays and objects
// nested; strings of valid UTF-8; no duplicate member names.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace selene_rt {

constexpr int kMaxDepth = 32;

struct JsonMember;

struct Json {
  enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };

  Type type = Type::kNull;
  bool boolean = false;
  // A number written without a fraction or an exponent, within int64's range.
  bool integral = false;
  int64_t integer = 0;
  double number = 0;
  std::string string;
  std::vector<Json> items;
  std::vector<JsonMember> members;
  // Where the value's text lies in the document.
  size_t begin = 0;
  size_t end = 0;

  // The member named `name` of an object, or nullptr.
  const Json* find(std::string_view name) const;
};

struct JsonMember {
  std::string name;
  Json value;
};

// The value of `text`, or nullopt with `*error` set.
std::optional<Json> parse_json(std::string_view text, std::string* error);

// Appends `s` to `out` as a quoted JSON string, ASCII only.
void append_json_string(std::string& out, std::string_view s);

}  // namespace selene_rt
