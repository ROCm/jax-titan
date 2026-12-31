"""A trainer for the agent's tests (tests/test_agent.py): it sends the records of
jax_titan.runtime.events that a scenario names to the socket the agent gives it,
and then behaves as the scenario says.

  python tests/agent_trainer.py SCENARIO --run_id=R --attempt=K --plan_digest=D --rank=I \
      --events=fd:N

It writes `pid PGID` of every process it starts to stdout, for the tests to
check that none is left.
"""

import argparse
import math
import os
import signal
import socket
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from jax_titan.runtime import events  # pylint: disable=g-import-not-at-top,wrong-import-position


def _linger(leave_group: bool) -> None:
  """Starts a process that ignores SIGTERM and sleeps, in the trainer's process
  group or in a session of its own."""
  pid = os.fork()
  if pid == 0:
    if leave_group:
      os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    print(f"pid {os.getpid()} {os.getpgid(0)}", flush=True)
    time.sleep(3600)
    os._exit(0)


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("scenario")
  for name in ("run_id", "plan_digest", "events"):
    parser.add_argument(f"--{name}", required=True)
  parser.add_argument("--attempt", type=int, required=True)
  parser.add_argument("--rank", type=int, required=True)
  args = parser.parse_args()
  identity = {"run_id": args.run_id, "attempt": args.attempt, "plan_digest": args.plan_digest,
              "rank": args.rank}
  print(f"pid {os.getpid()} {os.getpgid(0)}", flush=True)
  scenario = args.scenario

  def raw(seq, kind="step", step=1, **change):
    record = {**identity, "schema": events.SCHEMA, "seq": seq, "phase": "", "step": step,
              "monotonic_ns": time.monotonic_ns(), "wall_ns": time.time_ns(), "kind": kind,
              "payload": {}, **change}
    return events.encode(record)

  if scenario in ("garbage", "gap", "stranger", "repeat"):
    sock = socket.socket(fileno=int(args.events.split(":")[1]))
    frames = {
        "garbage": [raw(0, "start"), b"\x00\x00\x00\x05nope!"],
        "gap": [raw(0, "start"), raw(2)],
        "stranger": [raw(0, "start"), raw(1, attempt=args.attempt + 1)],
        "repeat": [raw(0, "start"), raw(0, "start"), raw(1),
                   raw(2, "end", payload={"status": "completed"})],
    }[scenario]
    for frame in frames:
      sock.sendall(frame)
    if scenario == "repeat":
      sock.close()
      return 0
    time.sleep(3600)
    return 1

  sender = events.Sender(args.events, identity)
  if scenario == "ignore_term":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
  if scenario != "silent":
    sender.send("start", phase="start", pid=os.getpid())
    sender.send("initialized", 0, "restore")
  if scenario in ("hang", "ignore_term", "crash", "pause"):
    sender.send("step", 1, "train", loss=1.0)
    if scenario == "pause":
      sender.send("ready", 1, "train")
      sender.send("paused", 1, "pause")
    if scenario == "crash":
      sender.close()
      return 3
    time.sleep(3600)
    return 1
  if scenario == "silent":
    time.sleep(3600)
    return 1
  if scenario in ("grandchild", "escape"):
    _linger(leave_group=scenario == "escape")
  steps = 20000 if scenario == "flood" else 3
  for step in range(1, steps + 1):
    sender.send("step", step, "train", loss=math.nan if scenario == "nan" else 1.0 / step,
                padding="x" * (2000 if scenario == "flood" else 0))
  sender.send("ready", steps, "save")
  sender.send("end", steps, "end", status="completed")
  sender.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
