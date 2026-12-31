#include "csrc/selene_rt/record.h"

#include <array>

#include "csrc/selene_rt/json.h"

namespace selene_rt {
namespace {

constexpr std::array<std::string_view, 12> kFields = {
    "schema", "run_id", "attempt", "plan_digest", "rank", "seq", "phase", "step",
    "monotonic_ns", "wall_ns", "kind", "payload"};
constexpr std::array<std::string_view, 9> kTrainerKinds = {
    "start", "initialized", "restored", "compiled", "step", "ready", "saving", "paused", "end"};
constexpr std::array<std::string_view, 3> kAgentKinds = {"supervising", "fault", "exited"};

template <size_t N>
bool member_of(const std::array<std::string_view, N>& set, std::string_view s) {
  for (std::string_view x : set) {
    if (x == s) return true;
  }
  return false;
}

bool count(const Json& v) { return v.type == Json::Type::kNumber && v.integral && v.integer >= 0; }

std::optional<Record> refuse(std::string* error, std::string why) {
  if (error) *error = std::move(why);
  return std::nullopt;
}

}  // namespace

bool trainer_kind(std::string_view kind) { return member_of(kTrainerKinds, kind); }

bool agent_kind(std::string_view kind) { return member_of(kAgentKinds, kind); }

std::optional<Record> parse_record(std::string_view body, std::string* error) {
  std::string why;
  std::optional<Json> json = parse_json(body, &why);
  if (!json) return refuse(error, "a frame that holds no JSON: " + why);
  if (json->type != Json::Type::kObject) return refuse(error, "a record is a JSON object");
  if (json->members.size() != kFields.size())
    return refuse(error, "a record has the fields of jax_titan.runtime.events.FIELDS");
  for (std::string_view field : kFields) {
    if (!json->find(field)) return refuse(error, "a record without " + std::string(field));
  }
  const Json& schema = *json->find("schema");
  if (!(schema.type == Json::Type::kNumber && schema.integral && schema.integer == kSchema))
    return refuse(error, "a record of another schema");
  for (std::string_view field : {"run_id", "plan_digest", "phase", "kind"}) {
    if (json->find(field)->type != Json::Type::kString)
      return refuse(error, std::string(field) + " is no string");
  }
  for (std::string_view field : {"attempt", "rank", "seq", "monotonic_ns", "wall_ns"}) {
    if (!count(*json->find(field))) return refuse(error, std::string(field) + " is no count");
  }
  const Json& step = *json->find("step");
  if (step.type != Json::Type::kNull && !count(step)) return refuse(error, "step is no count");
  const Json& payload = *json->find("payload");
  if (payload.type != Json::Type::kObject) return refuse(error, "a payload is a JSON object");
  if (payload.end - payload.begin > kMaxPayload)
    return refuse(error, "a payload of more than " + std::to_string(kMaxPayload) + " bytes");
  Record record;
  record.kind = json->find("kind")->string;
  if (!trainer_kind(record.kind)) return refuse(error, "a trainer sends no kind " + record.kind);
  record.identity = {json->find("run_id")->string, json->find("attempt")->integer,
                     json->find("plan_digest")->string, json->find("rank")->integer};
  record.seq = json->find("seq")->integer;
  record.phase = json->find("phase")->string;
  if (step.type != Json::Type::kNull) record.step = step.integer;
  record.monotonic_ns = json->find("monotonic_ns")->integer;
  record.wall_ns = json->find("wall_ns")->integer;
  if (const Json* status = payload.find("status"); status && status->type == Json::Type::kString)
    record.status = status->string;
  return record;
}

std::string agent_record(const Identity& identity, int64_t seq, std::optional<int64_t> step,
                         std::string_view kind, std::string_view payload,
                         int64_t monotonic_ns, int64_t wall_ns) {
  std::string out = "{\"schema\":" + std::to_string(kSchema) + ",\"run_id\":";
  append_json_string(out, identity.run_id);
  out += ",\"attempt\":" + std::to_string(identity.attempt) + ",\"plan_digest\":";
  append_json_string(out, identity.plan_digest);
  out += ",\"rank\":" + std::to_string(identity.rank) + ",\"seq\":" + std::to_string(seq) +
         ",\"phase\":\"agent\",\"step\":" + (step ? std::to_string(*step) : "null") +
         ",\"monotonic_ns\":" + std::to_string(monotonic_ns) +
         ",\"wall_ns\":" + std::to_string(wall_ns) + ",\"kind\":";
  append_json_string(out, kind);
  out += ",\"payload\":";
  out.append(payload);
  out += "}";
  return out;
}

}  // namespace selene_rt
