// What the agent decides about the trainer it supervises, apart from the system
// calls that carry it out: which records it accepts and forwards, the deadline
// of each phase, and when to stop and to kill the trainer's process group.
// Times are milliseconds of a monotonic clock that the caller reads.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "csrc/selene_rt/record.h"

namespace selene_rt {

struct Deadlines {
  int64_t startup_ms = 900000;  // from the start to the trainer's first update
  int64_t step_ms = 600000;     // without a record from a trainer that trains
  int64_t drain_ms = 120000;    // from the trainer's end record to its exit
  int64_t grace_ms = 5000;      // from SIGTERM to SIGKILL when the agent stops it
};

class Supervisor {
 public:
  Supervisor(Identity identity, Deadlines deadlines, int64_t now_ms);

  // Takes a record of the trainer: why it breaks the protocol, or nullopt.
  // `*forward` says whether the driver gets it; a repeated record is dropped.
  std::optional<std::string> accept(const Record& record, int64_t now_ms, bool* forward);

  // Why the trainer has missed a deadline at `now_ms`, or nullopt; none once
  // it stops or has exited.
  std::optional<std::string> overdue(int64_t now_ms) const;

  // Starts to stop the trainer; false if it was stopping already.
  bool stop(int64_t now_ms);
  bool stopping() const { return stop_ms_.has_value(); }
  // Whether the grace period of the stop has passed.
  bool kill_due(int64_t now_ms) const;

  void exited() { exited_ = true; }

  // When `overdue` or `kill_due` can next turn true, or nullopt.
  std::optional<int64_t> next_wakeup() const;

  // The updates of the last step record, the last state reported ready, the
  // step the trainer paused at, its end status and the repeats dropped.
  std::optional<int64_t> checked() const { return checked_; }
  int64_t ready() const { return ready_; }
  std::optional<int64_t> paused() const { return paused_; }
  const std::string& end_status() const { return end_status_; }
  int64_t repeated() const { return repeated_; }

 private:
  Identity identity_;
  Deadlines deadlines_;
  int64_t started_ms_;
  int64_t last_record_ms_;
  int64_t next_seq_ = 0;
  std::optional<int64_t> checked_;
  int64_t ready_ = 0;
  std::optional<int64_t> paused_;
  std::optional<int64_t> ended_ms_;
  std::string end_status_;
  std::optional<int64_t> stop_ms_;
  bool exited_ = false;
  int64_t repeated_ = 0;
};

}  // namespace selene_rt
