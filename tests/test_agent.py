"""SeleneRT's agent (csrc/selene_rt) with a trainer that a test scripts
(tests/agent_trainer.py): the records it forwards and adds, the deadlines and
broken records that make it stop the trainer, SIGTERM and SIGKILL to the
trainer's process group, what the trainer leaves behind, a trainer that does not
start, the driver closing its stream, the agent killed, a slow driver, and bad
command lines.

The agent comes from tests/agent_binary.py; scripts/selene_rt_check.sh runs
these tests against each sanitizer build of it."""

import os
import pathlib
import signal
import socket
import subprocess
import sys
import time

import pytest

import agent_binary
from jax_titan.runtime import events

REPO = pathlib.Path(__file__).resolve().parents[1]
TRAINER = str(REPO / "tests" / "agent_trainer.py")
IDENTITY = ["--run_id=run", "--attempt=2", "--plan_digest=digest", "--rank=1"]


@pytest.fixture(scope="module")
def agent(tmp_path_factory) -> str:
  return agent_binary.path(tmp_path_factory.mktemp("agent"))


class Run:
  """The agent and its trainer, with the driver's end of the agent's stream."""

  def __init__(self, agent, scenario="complete", *flags, command=None):
    self.stream, theirs = socket.socketpair()
    command = command or [sys.executable, TRAINER, scenario, *IDENTITY]
    self.process = subprocess.Popen(
        [agent, f"--status=fd:{theirs.fileno()}", *IDENTITY, "--grace_ms=500", *flags, "--",
         *command], pass_fds=(theirs.fileno(),), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, cwd=REPO)
    theirs.close()
    self.started = time.monotonic()
    self.out = self.err = ""

  def wait(self, timeout_s=60) -> tuple[int, float]:
    """The agent's exit status and the seconds since its start."""
    self.out, self.err = self.process.communicate(timeout=timeout_s)
    return self.process.returncode, time.monotonic() - self.started

  def records(self) -> list[dict]:
    self.stream.settimeout(30)
    data = bytearray()
    while chunk := self.stream.recv(1 << 16):
      data += chunk
    return events.Decoder().feed(bytes(data))

  def pids(self) -> list[int]:
    """The trainer and every process it started, from what the trainer wrote."""
    return [int(line.split()[1]) for line in self.out.splitlines() if line.startswith("pid ")]


def _alive(pid: int) -> bool:
  try:
    os.kill(pid, 0)
  except ProcessLookupError:
    return False
  # A zombie is a process that exited; one that is going may be gone from /proc.
  try:
    with open(f"/proc/{pid}/stat") as f:
      return f.read().rsplit(")", 1)[1].split()[0] != "Z"
  except (FileNotFoundError, ProcessLookupError):
    return False


def _split(records):
  mine = [r for r in records if r["kind"] in events.AGENT_KINDS]
  theirs = [r for r in records if r["kind"] not in events.AGENT_KINDS]
  return mine, theirs


def _check(records, exit_payload):
  """The records' identity and numbering, and the agent's last record."""
  mine, theirs = _split(records)
  for r in records:
    assert (r["run_id"], r["attempt"], r["plan_digest"], r["rank"]) == ("run", 2, "digest", 1)
  assert [r["seq"] for r in mine] == list(range(len(mine)))
  assert [r["seq"] for r in theirs] == list(range(len(theirs)))
  assert mine[-1]["kind"] == "exited"
  assert {k: mine[-1]["payload"][k] for k in exit_payload} == exit_payload
  if mine[-1]["payload"]["started"]:
    assert mine[0]["kind"] == "supervising"
  return mine, theirs


@pytest.mark.parametrize("scenario", ["complete", "nan"])
def test_a_trainer_that_completes(agent, scenario):
  run = Run(agent, scenario)
  assert run.wait()[0] == 0, run.err
  mine, theirs = _check(run.records(), {"code": 0, "signal": None, "started": True,
                                        "terminated": False, "empty": True})
  assert [r["kind"] for r in theirs][:2] == ["start", "initialized"]
  assert theirs[-1]["kind"] == "end" and theirs[-1]["payload"]["status"] == "completed"
  supervising = mine[0]["payload"]
  assert supervising["trainer_pgid"] == supervising["trainer_pid"] == run.pids()[0]
  assert supervising["agent_pid"] == run.process.pid
  assert not any(_alive(p) for p in run.pids())


def test_a_crash_is_reported_with_its_exit_code(agent):
  run = Run(agent, "crash")
  assert run.wait()[0] == 3
  _check(run.records(), {"code": 3, "terminated": False, "empty": True})


@pytest.mark.parametrize("scenario, flag, why", [
    ("hang", "--step_ms=500", "process 1 sent no record for 500 ms"),
    ("silent", "--startup_ms=500", "process 1 made no update within 500 ms of its start"),
])
def test_a_missed_deadline_stops_the_trainer(agent, scenario, flag, why):
  run = Run(agent, scenario, flag)
  status, seconds = run.wait()
  assert status == 128 + signal.SIGTERM and seconds < 10
  mine, _ = _check(run.records(), {"signal": signal.SIGTERM, "terminated": True, "empty": True})
  assert mine[1]["kind"] == "fault"
  assert mine[1]["payload"] == {"source": "deadline", "why": why}
  assert not any(_alive(p) for p in run.pids())


def test_a_paused_trainer_has_no_step_deadline(agent):
  run = Run(agent, "pause", "--step_ms=200")
  time.sleep(1.5)
  assert run.process.poll() is None
  run.process.send_signal(signal.SIGTERM)
  assert run.wait()[0] == 128 + signal.SIGTERM
  mine, theirs = _check(run.records(), {"signal": signal.SIGTERM, "terminated": True})
  assert [r["kind"] for r in mine] == ["supervising", "exited"]
  assert theirs[-1]["kind"] == "paused"


@pytest.mark.parametrize("scenario, why", [
    ("garbage", "the trainer broke the wire format: a frame that holds no JSON"),
    ("gap", "skipped records 1 to 1"),
    ("stranger", "a record of another run, attempt, plan or process"),
])
def test_a_broken_record_stops_the_trainer(agent, scenario, why):
  run = Run(agent, scenario)
  status, seconds = run.wait()
  assert status == 128 + signal.SIGTERM and seconds < 10
  mine, theirs = _check(run.records(), {"terminated": True, "empty": True})
  assert mine[1]["payload"]["source"] == "protocol" and why in mine[1]["payload"]["why"]
  # Only the records before the broken one reach the driver.
  assert [r["kind"] for r in theirs] == ["start"]


def test_a_repeated_record_is_dropped(agent):
  run = Run(agent, "repeat")
  assert run.wait()[0] == 0
  _, theirs = _check(run.records(), {"code": 0, "repeated": 1})
  assert [r["kind"] for r in theirs] == ["start", "step", "end"]


def test_a_trainer_that_ignores_sigterm_is_killed_after_the_grace_period(agent):
  run = Run(agent, "ignore_term")
  time.sleep(1.0)
  t0 = time.monotonic()
  run.process.send_signal(signal.SIGTERM)
  assert run.wait()[0] == 128 + signal.SIGKILL
  assert 0.4 < time.monotonic() - t0 < 5
  _check(run.records(), {"signal": signal.SIGKILL, "terminated": True, "empty": True})


@pytest.mark.parametrize("scenario", ["grandchild", "escape"])
def test_what_the_trainer_leaves_is_killed(agent, scenario):
  """A process the trainer started that ignores SIGTERM: in the trainer's
  process group, or in a session of its own, which the agent reaps as the
  subreaper."""
  run = Run(agent, scenario)
  assert run.wait()[0] == 0
  _check(run.records(), {"code": 0, "terminated": True, "empty": True})
  trainer, left = run.pids()
  assert left != trainer and not _alive(left)


def test_a_trainer_that_does_not_start(agent, tmp_path):
  run = Run(agent, command=[str(tmp_path / "missing")])
  assert run.wait()[0] == 127
  mine, theirs = _check(run.records(), {"started": False, "empty": True})
  assert theirs == [] and [r["kind"] for r in mine] == ["fault", "exited"]
  assert mine[0]["payload"]["source"] == "spawn"
  assert "No such file or directory" in mine[0]["payload"]["why"]


def test_the_driver_closing_its_stream_stops_the_trainer(agent):
  run = Run(agent, "hang")
  time.sleep(1.0)
  run.stream.close()
  status, _ = run.wait()
  assert status == 128 + signal.SIGTERM
  assert "the driver's stream closed" in run.err
  assert not any(_alive(p) for p in run.pids())


def test_a_killed_agent_takes_its_trainer_with_it(agent):
  run = Run(agent, "hang")
  time.sleep(1.0)
  run.process.kill()
  run.wait()
  (trainer,) = run.pids()
  deadline = time.monotonic() + 5
  while _alive(trainer) and time.monotonic() < deadline:
    time.sleep(0.05)
  assert not _alive(trainer)


def test_a_slow_driver_holds_records_back_without_losing_any(agent):
  """The trainer sends 20,000 updates of 2 kB each while the driver reads
  nothing: the agent stops reading past its bound, and the trainer's sender
  replaces routine records instead of blocking."""
  run = Run(agent, "flood")
  time.sleep(3.0)
  records = run.records()
  assert run.wait()[0] == 0
  _, theirs = _check(records, {"code": 0, "empty": True})
  steps = [r for r in theirs if r["kind"] == "step"]
  assert steps[-1]["step"] == 20000 and len(steps) < 20000
  assert steps[-1]["payload"]["replaced"] > 0
  assert [r["kind"] for r in theirs[-2:]] == ["ready", "end"]


@pytest.mark.parametrize("flags, why", [
    (["--rank=1", "--run_id=r", "--attempt=1", "--plan_digest=d", "--", "true"], "--status"),
    (["--status=fd:999", "--rank=1", "--run_id=r", "--attempt=1", "--plan_digest=d", "--", "true"],
     "--status"),
    (["--status=fd:2", "--run_id=r", "--attempt=1", "--plan_digest=d", "--", "true"], "--rank"),
    (["--status=fd:2", "--rank=1", "--run_id=r", "--attempt=1", "--plan_digest=d"], "no trainer"),
    (["--status=fd:2", "--rank=-1", "--run_id=r", "--attempt=1", "--plan_digest=d", "--", "true"],
     "a bad value"),
    (["--status=fd:2", "--speed=9", "--", "true"], "no flag --speed"),
])
def test_a_bad_command_line(agent, flags, why):
  result = subprocess.run([agent, *flags], capture_output=True, text=True, check=False)
  assert result.returncode == 2 and why in result.stderr
