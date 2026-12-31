// The agent: starts one trainer process in a process group of its own, with a
// socket for its records, and supervises it until it and every process it left
// are gone. One thread and one event loop: socket readiness, the trainer's exit
// (a pidfd, and SIGCHLD for what it leaves), signals (a signalfd) and the
// deadlines (a timerfd). The agent forwards the trainer's records to the
// driver and adds its own (jax_titan.runtime.events.AGENT_KINDS).
#pragma once

#include <string>
#include <vector>

#include "csrc/selene_rt/record.h"
#include "csrc/selene_rt/supervisor.h"

namespace selene_rt {

struct AgentOptions {
  Identity identity;
  Deadlines deadlines;
  // The driver's stream, which the agent writes; it stops the trainer when the
  // driver closes it.
  int status_fd = -1;
  // The trainer's command, to which the agent appends --events=fd:N.
  std::vector<std::string> trainer;
};

// Runs the agent. Returns its exit status: the trainer's exit code, 128 plus
// the signal that ended it, or 127 when it did not start.
int run_agent(const AgentOptions& options);

}  // namespace selene_rt
