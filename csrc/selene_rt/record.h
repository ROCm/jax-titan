// The records of jax_titan.runtime.events: what a trainer process sends, which
// the agent checks as `events.check` does and forwards unchanged, and the
// records the agent adds about the process it supervises.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace selene_rt {

constexpr int64_t kSchema = 1;
constexpr size_t kMaxPayload = 1 << 12;

// The run, attempt and process that every record of a process names.
struct Identity {
  std::string run_id;
  int64_t attempt = 0;
  std::string plan_digest;
  int64_t rank = 0;

  bool operator==(const Identity&) const = default;
};

struct Record {
  Identity identity;
  int64_t seq = 0;
  std::string phase;
  std::optional<int64_t> step;
  int64_t monotonic_ns = 0;
  int64_t wall_ns = 0;
  std::string kind;
  // payload.status of an "end" record.
  std::string status;
};

// The kinds a trainer sends (events.KINDS), and those the agent adds
// (events.AGENT_KINDS).
bool trainer_kind(std::string_view kind);
bool agent_kind(std::string_view kind);

// `body` as a trainer's record, or nullopt with `*error` set.
std::optional<Record> parse_record(std::string_view body, std::string* error);

// The body of a record of the agent; `payload` is the text of a JSON object.
std::string agent_record(const Identity& identity, int64_t seq, std::optional<int64_t> step,
                         std::string_view kind, std::string_view payload,
                         int64_t monotonic_ns, int64_t wall_ns);

}  // namespace selene_rt
