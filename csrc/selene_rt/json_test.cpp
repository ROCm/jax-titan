#include "csrc/selene_rt/json.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "csrc/selene_rt/test.h"

using selene_rt::Json;
using selene_rt::parse_json;

namespace {

bool refused(const std::string& text) {
  std::string error;
  return !parse_json(text, &error) && !error.empty();
}

}  // namespace

TEST(json_reads_the_values_of_a_record) {
  std::string error;
  auto v = parse_json(R"( {"a":[1,-2,3.5,true,false,null],"b":{"c":"d"},"e":""} )", &error);
  CHECK(v && v->type == Json::Type::kObject && v->members.size() == 3);
  const Json* a = v->find("a");
  CHECK(a && a->items.size() == 6);
  CHECK(a->items[0].integral && a->items[0].integer == 1);
  CHECK(a->items[1].integral && a->items[1].integer == -2);
  CHECK(!a->items[2].integral && a->items[2].number == 3.5);
  CHECK(a->items[3].type == Json::Type::kBool && a->items[3].boolean);
  CHECK(a->items[5].type == Json::Type::kNull);
  CHECK(v->find("b")->find("c")->string == "d");
  CHECK(v->find("e")->string.empty() && !v->find("f"));
  // Where each value's text lies, as the payload bound reads it.
  std::string text = R"({"p":{"x": 1}})";
  auto p = parse_json(text, nullptr);
  CHECK(text.substr(p->find("p")->begin, p->find("p")->end - p->find("p")->begin) == "{\"x\": 1}");
}

TEST(json_reads_int64_at_its_bounds_and_larger_numbers_as_doubles) {
  auto v = parse_json("[9223372036854775807,-9223372036854775808,9223372036854775808,1e3]",
                      nullptr);
  CHECK(v->items[0].integral && v->items[0].integer == std::numeric_limits<int64_t>::max());
  CHECK(v->items[1].integral && v->items[1].integer == std::numeric_limits<int64_t>::min());
  CHECK(!v->items[2].integral && v->items[2].number == 9223372036854775808.0);
  CHECK(!v->items[3].integral && v->items[3].number == 1000);
}

TEST(json_reads_the_words_python_writes_for_non_finite_floats) {
  auto v = parse_json("[NaN,Infinity,-Infinity]", nullptr);
  CHECK(v && std::isnan(v->items[0].number));
  CHECK(v->items[1].number == std::numeric_limits<double>::infinity());
  CHECK(v->items[2].number == -std::numeric_limits<double>::infinity());
}

TEST(json_decodes_escapes_and_utf8) {
  auto v = parse_json(R"(["\"\\\/\b\f\n\r\t", "\u00e9\u4e2d", "\ud83d\ude00", "\udc00x", "é"])",
                      nullptr);
  CHECK(v && v->items[0].string == "\"\\/\b\f\n\r\t");
  CHECK(v->items[1].string == "\xc3\xa9\xe4\xb8\xad");
  CHECK(v->items[2].string == "\xf0\x9f\x98\x80");
  // A lone surrogate, which Python writes as an escape, reads as U+FFFD.
  CHECK(v->items[3].string == "\xef\xbf\xbdx");
  CHECK(v->items[4].string == "\xc3\xa9");
}

TEST(json_refuses_what_rfc_8259_refuses) {
  for (const char* text : {"", " ", "{", "[1,]", "{\"a\":1,}", "{\"a\" 1}", "{a:1}", "01", "1.",
                           ".5", "-", "+1", "1e", "tru", "nul", "\"abc", "\"\\x\"", "\"\\u12\"",
                           "\"\\u12g4\"", "[1] 2", "nan", "inf", "{\"a\":1,\"a\":2}"}) {
    CHECK(refused(text));
  }
  CHECK(refused(std::string("\"a\x01\"")));
  CHECK(refused(std::string("\"\xff\"")));
  CHECK(refused(std::string("\"\xc0\xaf\"")));      // overlong
  CHECK(refused(std::string("\"\xed\xa0\x80\"")));  // a surrogate in UTF-8
  CHECK(refused(std::string("\"\xf4\x90\x80\x80\"")));  // past U+10FFFF
}

TEST(json_refuses_values_nested_past_the_bound) {
  std::string deep(selene_rt::kMaxDepth + 1, '[');
  deep += std::string(selene_rt::kMaxDepth + 1, ']');
  CHECK(refused(deep));
  std::string ok(selene_rt::kMaxDepth, '[');
  ok += std::string(selene_rt::kMaxDepth, ']');
  CHECK(parse_json(ok, nullptr).has_value());
  CHECK(refused(std::string(100000, '[')));
}

TEST(json_strings_written_read_back) {
  for (std::string s : {std::string(""), std::string("plain"), std::string("q\"b\\s/"),
                        std::string("\x01\x1f\x7f", 3), std::string("\xc3\xa9\xf0\x9f\x98\x80")}) {
    std::string out;
    selene_rt::append_json_string(out, s);
    for (unsigned char c : out) CHECK(c >= 0x20 && c < 0x7f);
    auto v = parse_json(out, nullptr);
    CHECK(v && v->string == s);
  }
  std::string out;
  selene_rt::append_json_string(out, std::string("a\xff" "b"));
  CHECK(parse_json(out, nullptr)->string == "a\xef\xbf\xbd" "b");
}
