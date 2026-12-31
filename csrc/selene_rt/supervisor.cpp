#include "csrc/selene_rt/supervisor.h"

#include <algorithm>
#include <utility>

namespace selene_rt {

Supervisor::Supervisor(Identity identity, Deadlines deadlines, int64_t now_ms)
    : identity_(std::move(identity)),
      deadlines_(deadlines),
      started_ms_(now_ms),
      last_record_ms_(now_ms) {}

std::optional<std::string> Supervisor::accept(const Record& record, int64_t now_ms,
                                              bool* forward) {
  *forward = false;
  if (!(record.identity == identity_))
    return "a record of another run, attempt, plan or process";
  if (record.seq < next_seq_) {
    repeated_++;
    return std::nullopt;
  }
  if (record.seq > next_seq_)
    return "skipped records " + std::to_string(next_seq_) + " to " +
           std::to_string(record.seq - 1);
  next_seq_++;
  last_record_ms_ = now_ms;
  *forward = true;
  if (record.kind == "step") {
    checked_ = record.step;
  } else if (record.kind == "ready" && record.step) {
    ready_ = std::max(ready_, *record.step);
  } else if (record.kind == "paused") {
    paused_ = record.step.value_or(0);
  } else if (record.kind == "end") {
    ended_ms_ = now_ms;
    end_status_ = record.status;
  }
  return std::nullopt;
}

std::optional<std::string> Supervisor::overdue(int64_t now_ms) const {
  if (stop_ms_ || exited_) return std::nullopt;
  const std::string process = "process " + std::to_string(identity_.rank);
  if (ended_ms_) {
    if (now_ms - *ended_ms_ > deadlines_.drain_ms)
      return process + " has not exited " + std::to_string(deadlines_.drain_ms) +
             " ms after its end record";
    return std::nullopt;
  }
  if (!checked_) {
    if (now_ms - started_ms_ > deadlines_.startup_ms)
      return process + " made no update within " + std::to_string(deadlines_.startup_ms) +
             " ms of its start";
    return std::nullopt;
  }
  if (!paused_ && now_ms - last_record_ms_ > deadlines_.step_ms)
    return process + " sent no record for " + std::to_string(deadlines_.step_ms) + " ms";
  return std::nullopt;
}

bool Supervisor::stop(int64_t now_ms) {
  if (stop_ms_) return false;
  stop_ms_ = now_ms;
  return true;
}

bool Supervisor::kill_due(int64_t now_ms) const {
  return stop_ms_ && now_ms - *stop_ms_ >= deadlines_.grace_ms;
}

std::optional<int64_t> Supervisor::next_wakeup() const {
  if (stop_ms_) return *stop_ms_ + deadlines_.grace_ms;
  if (exited_) return std::nullopt;
  // One past each deadline, as `overdue` asks for more than the deadline.
  if (ended_ms_) return *ended_ms_ + deadlines_.drain_ms + 1;
  if (!checked_) return started_ms_ + deadlines_.startup_ms + 1;
  if (paused_) return std::nullopt;
  return last_record_ms_ + deadlines_.step_ms + 1;
}

}  // namespace selene_rt
