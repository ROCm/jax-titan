#include "csrc/selene_rt/supervisor.h"

#include <string>

#include "csrc/selene_rt/test.h"

using selene_rt::Record;
using selene_rt::Supervisor;

namespace {

const selene_rt::Identity kIdentity{"run", 1, "digest", 0};
const selene_rt::Deadlines kDeadlines{/*startup_ms=*/1000, /*step_ms=*/100, /*drain_ms=*/50,
                                      /*grace_ms=*/20};

Record record(int64_t seq, const std::string& kind, std::optional<int64_t> step = std::nullopt) {
  Record r;
  r.identity = kIdentity;
  r.seq = seq;
  r.kind = kind;
  r.step = step;
  if (kind == "end") r.status = "completed";
  return r;
}

bool contains(const std::optional<std::string>& s, const std::string& part) {
  return s && s->find(part) != std::string::npos;
}

}  // namespace

TEST(records_are_taken_in_order_and_repeats_dropped) {
  Supervisor s(kIdentity, kDeadlines, 0);
  bool forward;
  CHECK(!s.accept(record(0, "start"), 1, &forward) && forward);
  CHECK(!s.accept(record(0, "start"), 2, &forward) && !forward && s.repeated() == 1);
  CHECK(!s.accept(record(1, "step", 1), 3, &forward) && forward && s.checked() == 1);
  CHECK(contains(s.accept(record(3, "step", 2), 4, &forward), "skipped records 2 to 2"));
  CHECK(!forward);
  Record stranger = record(2, "step", 2);
  stranger.identity.attempt = 2;
  CHECK(contains(s.accept(stranger, 5, &forward), "another run, attempt"));
}

TEST(progress_is_tracked_apart_from_liveness) {
  Supervisor s(kIdentity, kDeadlines, 0);
  bool forward;
  s.accept(record(0, "step", 4), 0, &forward);
  s.accept(record(1, "ready", 4), 0, &forward);
  s.accept(record(2, "ready", 2), 0, &forward);
  s.accept(record(3, "end", 4), 0, &forward);
  CHECK(s.checked() == 4 && s.ready() == 4 && s.end_status() == "completed");
}

TEST(the_startup_deadline) {
  Supervisor s(kIdentity, kDeadlines, 10);
  bool forward;
  s.accept(record(0, "start"), 500, &forward);
  CHECK(!s.overdue(1010) && s.next_wakeup() == 1011);
  CHECK(contains(s.overdue(1011), "process 0 made no update within 1000 ms of its start"));
}

TEST(the_step_deadline_and_a_pause) {
  Supervisor s(kIdentity, kDeadlines, 0);
  bool forward;
  s.accept(record(0, "step", 1), 10, &forward);
  CHECK(!s.overdue(110) && s.next_wakeup() == 111);
  CHECK(contains(s.overdue(111), "sent no record for 100 ms"));
  s.accept(record(1, "paused", 1), 111, &forward);
  CHECK(!s.overdue(1000000) && !s.next_wakeup());
}

TEST(the_drain_deadline) {
  Supervisor s(kIdentity, kDeadlines, 0);
  bool forward;
  s.accept(record(0, "step", 1), 0, &forward);
  s.accept(record(1, "end", 1), 10, &forward);
  CHECK(!s.overdue(60) && s.next_wakeup() == 61);
  CHECK(contains(s.overdue(61), "has not exited 50 ms after its end record"));
  s.exited();
  CHECK(!s.overdue(1000) && !s.next_wakeup());
}

TEST(a_stop_ends_the_deadlines_and_kills_after_the_grace_period) {
  Supervisor s(kIdentity, kDeadlines, 0);
  CHECK(s.stop(5) && !s.stop(6) && s.stopping());
  CHECK(!s.overdue(100000));
  CHECK(!s.kill_due(24) && s.kill_due(25) && s.next_wakeup() == 25);
}
