#include "csrc/selene_rt/record.h"

#include <string>

#include "csrc/selene_rt/json.h"
#include "csrc/selene_rt/test.h"

using selene_rt::parse_record;

namespace {

// A record as jax_titan.runtime.events.encode writes it: sorted keys, no spaces.
const char kRecord[] =
    R"({"attempt":2,"kind":"step","monotonic_ns":12,"payload":{"grad_norm":0.5,"loss":NaN,)"
    R"("replaced":0},"phase":"train","plan_digest":"d1","rank":1,"run_id":"r1","schema":1,)"
    R"("seq":7,"step":5,"wall_ns":1798743636337566198})";

// kRecord with the text of `field`'s value replaced.
std::string with(const std::string& field, const std::string& value) {
  std::string record = kRecord;
  size_t at = record.find("\"" + field + "\":") + field.size() + 3;
  size_t end = at;
  int depth = 0;
  while (end < record.size() && (depth > 0 || (record[end] != ',' && record[end] != '}'))) {
    if (record[end] == '{') depth++;
    if (record[end] == '}') depth--;
    end++;
  }
  return record.substr(0, at) + value + record.substr(end);
}

bool refused(const std::string& body, const std::string& why) {
  std::string error;
  return !parse_record(body, &error) && error.find(why) != std::string::npos;
}

}  // namespace

TEST(a_record_of_the_python_sender_is_taken) {
  std::string error;
  auto record = parse_record(kRecord, &error);
  CHECK(record.has_value());
  selene_rt::Identity identity{"r1", 2, "d1", 1};
  CHECK(record->identity == identity);
  CHECK(record->seq == 7 && record->step == 5 && record->kind == "step");
  CHECK(record->phase == "train" && record->wall_ns == 1798743636337566198);
  auto ended = parse_record(with("payload", R"({"status":"completed"})"), &error);
  CHECK(ended && ended->status == "completed");
  auto none = parse_record(with("step", "null"), &error);
  CHECK(none && !none->step.has_value());
}

TEST(a_record_that_breaks_the_format_is_refused) {
  CHECK(refused("[]", "a record is a JSON object"));
  CHECK(refused("{", "holds no JSON"));
  CHECK(refused(with("schema", "2"), "another schema"));
  CHECK(refused(with("schema", "1.0"), "another schema"));
  CHECK(refused(with("kind", "\"rumor\""), "no kind rumor"));
  CHECK(refused(with("kind", "\"fault\""), "no kind fault"));
  CHECK(refused(with("seq", "-1"), "seq is no count"));
  CHECK(refused(with("seq", "1.5"), "seq is no count"));
  CHECK(refused(with("seq", "true"), "seq is no count"));
  CHECK(refused(with("rank", "\"1\""), "rank is no count"));
  CHECK(refused(with("wall_ns", "9223372036854775808"), "wall_ns is no count"));
  CHECK(refused(with("step", "\"5\""), "step is no count"));
  CHECK(refused(with("run_id", "1"), "run_id is no string"));
  CHECK(refused(with("payload", "[]"), "a payload is a JSON object"));
  std::string big = "{\"x\":\"" + std::string(selene_rt::kMaxPayload, 'x') + "\"}";
  CHECK(refused(with("payload", big), "a payload of more than"));
  std::string extra = kRecord;
  extra.insert(1, "\"extra\":1,");
  CHECK(refused(extra, "the fields"));
  std::string missing = with("seq", "0");
  missing.replace(missing.find("\"seq\":0,"), 8, "");
  CHECK(refused(missing, "the fields"));
}

TEST(the_agents_records_are_records) {
  selene_rt::Identity identity{"r\"1", 3, "d", 0};
  std::string body = selene_rt::agent_record(identity, 4, 9, "fault",
                                             R"({"source":"deadline","why":"late"})", 5, 6);
  auto json = selene_rt::parse_json(body, nullptr);
  CHECK(json && json->members.size() == 12);
  CHECK(json->find("run_id")->string == "r\"1" && json->find("seq")->integer == 4);
  CHECK(json->find("step")->integer == 9 && json->find("kind")->string == "fault");
  CHECK(json->find("payload")->find("why")->string == "late");
  CHECK(selene_rt::agent_kind("fault") && !selene_rt::trainer_kind("fault"));
  auto no_step = selene_rt::parse_json(
      selene_rt::agent_record(identity, 0, std::nullopt, "exited", "{}", 0, 0), nullptr);
  CHECK(no_step && no_step->find("step")->type == selene_rt::Json::Type::kNull);
}
