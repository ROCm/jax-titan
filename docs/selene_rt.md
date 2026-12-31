# SeleneRT's agent

`selene_rt_agent` (`csrc/selene_rt/`) is a small C++20 supervisor of one
trainer process, the optional native part of
[the SeleneRT RFC](https://github.com/ROCm/jax-titan/issues/79). The driver
([multi_process.md](multi_process.md#restarts-the-driver)) runs each process
under one with `--agent=PATH`; without it the driver starts the processes
itself, and nothing else needs native code. The agent never loads JAX or the
model, and does no work on the step path: it adds no device fence, no round
trip and no record to an update.

## What it does

The agent starts the trainer in a process group of its own, with a Unix socket
for its records (`--events=fd:N`), and stops it when the agent dies
(`PR_SET_PDEATHSIG`). One thread runs one event loop: the trainer's socket
and the driver's, the trainer's exit through a pidfd, SIGCHLD, SIGTERM, SIGINT
and SIGHUP through a signalfd, and the deadlines through a timerfd.

- **Records.** The agent checks each record as `jax_titan.runtime.events.check`
  does (frame bounds, fields, schema, kinds, counts, payload size), and that it
  names this run, attempt, plan and process with the next number. It forwards
  records unchanged and drops repeats. Its own records are numbered apart:
  `supervising` (its pid, the trainer's pid and process group), `fault` (why it
  stops the trainer) and `exited` (the exit code or signal, whether the agent
  had to signal, whether every process is gone, the repeats dropped).
- **Deadlines.** The same phases as the driver's, on the trainer's host: the
  first update after the start (`--startup_ms`), a record while the trainer
  trains (`--step_ms`, none while it is paused), and the exit after its end
  record (`--drain_ms`).
- **Stopping.** A missed deadline, a broken record, SIGTERM, SIGINT, SIGHUP or
  the driver closing its stream stop the trainer: SIGTERM to its process
  group, SIGKILL after `--grace_ms`. What the trainer started goes too, in its
  group or out of it: the agent is the subreaper of every process the trainer
  left, kills its children until none is left, and says in `exited` whether it
  managed to.
- **A slow driver.** Past 1 MiB of output the driver has not read, the agent
  stops reading the trainer's records; the trainer's sender then replaces
  routine records and never blocks. The agent waits up to 30 s for the driver
  to take its last records; a driver that has gone closes the stream, which
  ends the wait.

The agent exits with the trainer's status: its exit code, 128 plus the signal
that ended it, or 127 when it did not start.

```text
selene_rt_agent --status=fd:N --rank=R --run_id=ID --attempt=K --plan_digest=D
    [--startup_ms=MS] [--step_ms=MS] [--drain_ms=MS] [--grace_ms=MS] -- COMMAND...
```

## Under the driver

The driver gives each agent the plan's deadlines and half its own grace
period, and waits a grace period longer on its own deadlines, so that the
agents report first. From the agent's `supervising` record it learns the
trainer's process group: a drill's kill goes to the trainer and not to its
agent, and an attempt counts as fenced once both groups are empty. An agent's
fault fails the attempt with the source `agent` in the decisions and the
recovery report, so that each fault names what detected it: `exit`, `deadline`
and `protocol` are the driver's own.

The CPU drill of `tests/test_recovery.py` (lose process 1 after the state of
update 5 is ready, with checkpoints every 2 updates) recovers the same under
agents as without them: 5 updates held, step 4 restored, 1 replayed, and the
losses of a run without a fault. Run from the command line with the default
grace period of 10 s, the fault took 5.1 s to fence under agents and 10.1 s
without. That difference is the grace period alone: JAX's preemption service
catches SIGTERM, so the paused trainer waits for SIGKILL in both arms, and an
agent's grace period is half the driver's. A direct run with `--grace_s=5`
fences as fast. It is no gap that the agent closes. On two MI355X GPUs, one per
process, the drill passes under agents as without them, with the losses of a
run without a fault within 1e-6.

## Building and testing

Bazel builds the agent and its unit tests with the hermetic toolchain of
`.bazelrc` (LLVM 22, static libc++, a glibc 2.27 sysroot), and gives the agent
to the Python tests that run it:

```bash
bazel test //csrc/selene_rt/...                  # the unit tests
bazel build //csrc/selene_rt:selene_rt_agent
```

`tests/test_agent.py` runs the agent with a trainer that each test scripts
(`tests/agent_trainer.py`): a run that completes, a crash, each deadline, a
pause, broken and repeated records, a trainer that ignores SIGTERM, processes
it leaves in its group and out of it, a command that does not start, the
driver closing its stream, the agent killed, a slow driver, and bad command
lines. It takes the agent from `SELENE_RT_AGENT`, from Bazel, or builds one
with the host's C++ compiler. `tests/test_driver.py` checks the driver's side
against fakes, and `tests/test_recovery.py` runs the drill under agents and an
agent that stops a process for its startup deadline.

## Build contract

`scripts/selene_rt_check.sh` builds the agent with one pinned Clang and its
own compiler-rt and `llvm-symbolizer` in each profile of the RFC's section 7,
and runs the unit tests and `tests/test_agent.py` against each build:

| Profile | Compile, beyond `-std=c++20` | Link and run | Checks |
|---|---|---|---|
| `plain` | `-O2 -g -Wall -Wextra -Werror -Wthread-safety` | | the tests |
| `asan` | `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined` | `-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1` | the tests; the canaries heap_overflow, use_after_free, signed_overflow, leak |
| `tsan` | `-O1 -g -fno-omit-frame-pointer -fsanitize=thread` | `-fsanitize=thread`, `TSAN_OPTIONS=halt_on_error=1` | the tests; the canary data_race |
| `fuzz` | the library with `-fsanitize=fuzzer-no-link,address,undefined` | the harness with `-fsanitize=fuzzer,address,undefined` | `frame_fuzz` from `fuzz_corpus/` with seed 1 |
| `profile` | `-O3 -g -DNDEBUG -fno-omit-frame-pointer` | `-Wl,--build-id` | the build ID |

A canary (`canary.cpp`) makes one fault through a library, as the agent's code
runs in its own. It passes when its process fails with the sanitizer's report
of that fault and a symbolized frame of `canary.cpp`; a clean exit, a missing
runtime or another report fails it. `OUT/toolchain.txt` records the compiler,
the compiler-rt archives each link took, the sanitizer runtimes in each
binary, its dynamic dependencies and its build ID; a fuzz crash leaves its
reproducer in `OUT/fuzz/artifacts`. Reports are symbolized from the binaries'
own debug information: the script unsets `DEBUGINFOD_URLS`, with which
`llvm-symbolizer` crashed under ThreadSanitizer.

```bash
scripts/selene_rt_check.sh                       # every profile, with clang++
CLANG=clang++-18 FUZZ_SECONDS=120 scripts/selene_rt_check.sh asan fuzz
```

CI's job `SeleneRT agent` runs every profile with Ubuntu 24.04's Clang 18 and
uploads `OUT`; the sanitizer builds take a separately pinned Clang, as the
hermetic toolchain's sanitizer runtimes are untested. On this repository's
development host every profile passed with Clang 21.1.8, and Bazel's agent
passed `tests/test_agent.py`.

The agent has one thread, so ThreadSanitizer and Clang's thread-safety analysis
have no shared state of the agent's to check; the TSan build still runs every
test, and its canary proves the runtime works. Host sanitizers say nothing of
GPU streams or buffers. To profile the agent, run the `profile` build under
the driver and capture it with `scripts/perf_capture.sh` like a trainer
([multi_process.md](multi_process.md#diagnosis)).

## Not yet

- A launcher across hosts: the driver starts agents on its own host, through
  `LocalLauncher`.
- A capability the direct path lacks or a measured gap, which the RFC asks of
  the agent before it is kept.
