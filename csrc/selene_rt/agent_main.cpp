// selene_rt_agent: supervises one trainer process of a run that
// jax_titan.runtime.driver drives (docs/selene_rt.md).
//
//   selene_rt_agent --status=fd:N --rank=R --run_id=ID --attempt=K --plan_digest=D
//       [--startup_ms=MS] [--step_ms=MS] [--drain_ms=MS] [--grace_ms=MS] -- COMMAND...
//
// Starts COMMAND with --events=fd:M appended, in a process group of its own,
// and writes its records and the agent's own to the inherited descriptor N.
// SIGTERM, SIGINT, SIGHUP, a missed deadline, a broken record or the close of
// N stop the trainer: SIGTERM to its group, SIGKILL after --grace_ms. Exits
// with the trainer's status, 128 plus the signal that ended it, 127 when it did
// not start, and 2 on a bad command line.
#include <fcntl.h>

#include <charconv>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "csrc/selene_rt/agent.h"

namespace {

int usage(const std::string& why) {
  std::fprintf(stderr,
               "selene_rt_agent: %s\n"
               "usage: selene_rt_agent --status=fd:N --rank=R --run_id=ID --attempt=K "
               "--plan_digest=D [--startup_ms=MS] [--step_ms=MS] [--drain_ms=MS] "
               "[--grace_ms=MS] -- COMMAND...\n",
               why.c_str());
  return 2;
}

bool integer(std::string_view text, int64_t* out) {
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), *out);
  return error == std::errc() && end == text.data() + text.size();
}

}  // namespace

int main(int argc, char** argv) {
  selene_rt::AgentOptions options;
  bool have_status = false, have_rank = false, have_run = false, have_attempt = false,
       have_digest = false;
  int i = 1;
  for (; i < argc; i++) {
    std::string_view arg = argv[i];
    if (arg == "--") {
      i++;
      break;
    }
    size_t eq = arg.find('=');
    if (arg.substr(0, 2) != "--" || eq == std::string_view::npos)
      return usage("not a flag: " + std::string(arg));
    std::string_view name = arg.substr(2, eq - 2), value = arg.substr(eq + 1);
    int64_t number = 0;
    auto count = [&](int64_t* field, bool positive) {
      if (!integer(value, &number) || number < (positive ? 1 : 0)) return false;
      *field = number;
      return true;
    };
    bool ok = true;
    if (name == "status") {
      int64_t fd = -1;
      ok = value.substr(0, 3) == "fd:" && integer(value.substr(3), &fd) && fd >= 0 &&
           fd <= 1 << 20 && ::fcntl(static_cast<int>(fd), F_GETFD) != -1;
      options.status_fd = static_cast<int>(fd);
      have_status = ok;
    } else if (name == "rank") {
      ok = have_rank = count(&options.identity.rank, false);
    } else if (name == "run_id") {
      options.identity.run_id = value;
      have_run = true;
    } else if (name == "attempt") {
      ok = have_attempt = count(&options.identity.attempt, false);
    } else if (name == "plan_digest") {
      options.identity.plan_digest = value;
      have_digest = true;
    } else if (name == "startup_ms") {
      ok = count(&options.deadlines.startup_ms, true);
    } else if (name == "step_ms") {
      ok = count(&options.deadlines.step_ms, true);
    } else if (name == "drain_ms") {
      ok = count(&options.deadlines.drain_ms, true);
    } else if (name == "grace_ms") {
      ok = count(&options.deadlines.grace_ms, false);
    } else {
      return usage("no flag --" + std::string(name));
    }
    if (!ok) return usage("a bad value: " + std::string(arg));
  }
  for (; i < argc; i++) options.trainer.emplace_back(argv[i]);
  if (!have_status) return usage("--status=fd:N names no open descriptor");
  if (!(have_rank && have_run && have_attempt && have_digest))
    return usage("--rank, --run_id, --attempt and --plan_digest are needed");
  if (options.trainer.empty()) return usage("no trainer command after --");
  return selene_rt::run_agent(options);
}
