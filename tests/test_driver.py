"""The driver's protocol on this host alone, with no trainer and no JAX: the records' wire format
and their sender, and the driver against a fake launcher, clock and checkpoint store, which say
what the processes and their checkpoints do. A clean run, a lost process and its restart from the
committed step, publication that never moves back or comes from a revoked attempt, records that
are stale, from another plan, out of order or malformed, every deadline, an attempt that cannot be
fenced, the restart budget, a cancelled run, and the injections of the recovery drills."""

import json
import os
import socket
import threading

import pytest

from jax_titan.runtime import commits
from jax_titan.runtime import driver as driver_lib
from jax_titan.runtime import events


def _record(seq=0, kind="step", step=1, **fields):
  record = {"schema": events.SCHEMA, "run_id": "run", "attempt": 1, "plan_digest": "digest",
            "rank": 0, "seq": seq, "phase": "", "step": step, "monotonic_ns": 1, "wall_ns": 2,
            "kind": kind, "payload": {}}
  return {**record, **fields}


def _frame(value) -> bytes:
  body = json.dumps(value).encode()
  return len(body).to_bytes(4, "big") + body


def test_records_split_at_their_frames_wherever_the_bytes_break():
  stream = b"".join(events.encode(_record(seq=i, step=i)) for i in range(5))
  decoder, got = events.Decoder(), []
  for i in range(0, len(stream), 7):
    got += decoder.feed(stream[i:i + 7])
  assert [r["seq"] for r in got] == list(range(5)) and decoder.pending == 0


@pytest.mark.parametrize("data, message", [
    (b"\x00\x00\x00\x00", "a frame of 0 bytes"),
    ((events.MAX_FRAME + 1).to_bytes(4, "big"), "a frame of 65537 bytes"),
    (b"\x00\x00\x00\x03abc", "holds no JSON"),
    (_frame({k: v for k, v in _record().items() if k != "seq"}), "has the fields"),
    (_frame([1, 2]), "not list"),
])
def test_a_bad_frame_is_refused(data, message):
  with pytest.raises(events.FrameError, match=message):
    events.Decoder().feed(data)


@pytest.mark.parametrize("change, message", [
    ({"schema": 2}, "schema 2"), ({"kind": "rumor"}, "no kind"), ({"seq": -1}, "seq -1"),
    ({"step": "1"}, "step '1'"), ({"payload": {"x": "y" * events.MAX_PAYLOAD}}, "payload of more"),
])
def test_a_bad_record_is_refused(change, message):
  with pytest.raises(events.FrameError, match=message):
    events.check(_record(**change))


def test_the_sender_replaces_waiting_progress_and_numbers_what_leaves_without_gaps():
  ours, theirs = socket.socketpair()
  ours.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
  sender = events.Sender(f"fd:{ours.detach()}", {"run_id": "run", "attempt": 1,
                                                  "plan_digest": "digest", "rank": 0})
  # Nobody reads until all is sent: the socket fills, and records wait in the queue.
  padding = "x" * 3000
  for step in range(1, 400):
    sender.send("step", step, loss=1.0, padding=padding)
    if step % 100 == 0:
      sender.send("ready", step)
  sender.send("end", 399, status="completed")
  got, decoder = [], events.Decoder()

  def read():
    while data := theirs.recv(1 << 16):
      got.extend(decoder.feed(data))

  reader = threading.Thread(target=read)
  reader.start()
  sender.close()
  reader.join(30)
  assert [r["seq"] for r in got] == list(range(len(got)))
  assert [r["step"] for r in got if r["kind"] == "ready"] == [100, 200, 300]
  assert got[-1]["kind"] == "end" and [r for r in got if r["kind"] == "step"][-1]["step"] == 399
  assert len(got) < 399 and got[-2]["payload"]["replaced"] > 0


class FakeLauncher:
  """Processes that the test drives: it writes their records and says how they exit."""

  host = "127.0.0.1"

  def __init__(self):
    self.attempts = []  # (commands, sockets, exit codes) per launch
    self.empty = True
    self.killed = []

  def launch_group(self, commands, fds, logs, cwd=None):  # pylint: disable=unused-argument
    group = driver_lib._Group([None] * len(commands))  # pylint: disable=protected-access
    self.attempts.append((commands, [socket.socket(fileno=os.dup(fd)) for fd in fds], group))
    return group

  def poll(self, group):
    return list(group)

  def kill(self, group, rank):
    self.killed.append(rank)
    group[rank] = -9

  def cancel_group(self, group, grace_s):  # pylint: disable=unused-argument
    for i, code in enumerate(group):
      if code is None:
        group[i] = -15

  def confirm_empty(self, group):  # pylint: disable=unused-argument
    return self.empty


class FakeStore:
  """Complete steps by attempt."""

  def __init__(self):
    self.complete = {}
    self.deleted = []

  def complete_steps(self, directory):
    return sorted(self.complete.get(int(directory.parent.name), []))

  steps = complete_steps

  def delete(self, directory, step):
    self.complete[int(directory.parent.name)].remove(step)
    self.deleted.append((int(directory.parent.name), step))


class Run:
  """A driver of two processes against the fakes, with a clock the test moves."""

  def __init__(self, tmp_path, grace_s=0.0, **plan):
    self.now = 0.0
    self.launcher, self.store = FakeLauncher(), FakeStore()
    self.injection = plan.pop("injection", None)
    self.plan = driver_lib.Plan(run_dir=tmp_path, run_id="run", num_processes=2,
                                trainer_flags=("--steps=8",), **plan)
    self.driver = driver_lib.Driver(self.plan, self.launcher, clock=lambda: self.now,
                                    store=self.store, injection=self.injection, tick_s=0.01,
                                    grace_s=grace_s)
    self.seq = {}

  def start(self, attempt):
    self.driver.start(attempt)

  def send(self, rank, kind, step=None, attempt=None, digest=None, seq=None, **payload):
    """Sends a record from process `rank` of the active attempt, or from its agent for
    the agent's kinds; `attempt`, `digest` and `seq` give the record other ones."""
    key = (self.driver.attempt, rank, kind in events.AGENT_KINDS)
    record = {"schema": events.SCHEMA, "run_id": "run",
              "attempt": attempt or self.driver.attempt,
              "plan_digest": digest or self.driver.digest, "rank": rank,
              "seq": self.seq.get(key, 0) if seq is None else seq, "phase": "", "step": step,
              "monotonic_ns": 0, "wall_ns": 0, "kind": kind, "payload": payload}
    self.seq[key] = max(self.seq.get(key, 0), record["seq"] + 1)
    self.launcher.attempts[-1][1][rank].sendall(events.encode(record))

  def both(self, kind, step=None, **payload):
    for rank in (0, 1):
      self.send(rank, kind, step, **payload)

  def exit(self, rank, code):
    self.launcher.attempts[-1][2][rank] = code

  def tick(self, until=None):
    """Ticks until the attempt ends, or a few times."""
    for _ in range(20):
      outcome = self.driver.tick()
      if outcome or until is None:
        return outcome
    return None

  def decisions(self):
    return [json.loads(line) for line in
            (self.plan.run_dir / "driver" / "decisions.jsonl").read_text().splitlines()]


def _train(run, start, end, saves=()):
  run.both("start")
  run.both("restored" if start else "initialized", start)
  run.both("compiled", start)
  for step in range(start + 1, end + 1):
    run.both("step", step, loss=1.0)
    if step in saves:
      run.both("ready", step)
      run.both("saving", step)
      run.store.complete.setdefault(run.driver.attempt, []).append(step)
    run.now += 1.0
    run.tick()


def _finish(run):
  run.both("end", 8, status="completed")
  run.exit(0, 0)
  run.exit(1, 0)
  return run.tick(until=True)


def test_a_clean_run_publishes_each_complete_step(tmp_path):
  run = Run(tmp_path)
  run.start(1)
  _train(run, 0, 8, saves=(4, 8))
  assert _finish(run) == "complete"
  assert [d["step"] for d in run.decisions() if d["decision"] == "publish"] == [4, 8]
  assert commits.read(tmp_path) == {**run.driver.committed, "step": 8, "attempt": 1,
                                    "generation": 2}
  manifest = json.loads((tmp_path / "attempts" / "1" / "manifest.json").read_text())
  assert manifest["restore"] is None and manifest["plan_digest"] == run.driver.digest
  command = manifest["commands"][1]
  assert "--process_id=1" in command and "--steps=8" in command
  assert any(f.startswith("--events=fd:") for f in command)
  assert f"--checkpoint_dir={tmp_path / 'attempts' / '1' / 'checkpoints'}" in command
  assert "--checkpoint_keep=0" in command and not run.store.deleted


def test_the_driver_deletes_the_checkpoints_no_restart_can_need(tmp_path):
  run = Run(tmp_path, max_restarts=1)
  run.start(1)
  _train(run, 0, 7, saves=(2, 4, 6))
  assert run.store.deleted == [(1, 2)]
  run.exit(0, 1)
  run.tick(until=True)
  run.start(2)
  _train(run, 6, 8, saves=(8,))
  assert run.store.deleted == [(1, 2), (1, 4), (1, 6)]
  assert [d["checkpoints"] for d in run.decisions() if d["decision"] == "delete"] == [
      [[1, 2]], [[1, 4], [1, 6]]]


def test_a_lost_process_restarts_from_the_committed_step(tmp_path):
  run = Run(tmp_path, max_restarts=1)
  run.start(1)
  _train(run, 0, 5, saves=(2, 4))
  run.exit(1, -9)
  assert run.tick(until=True) == "failed"
  assert run.launcher.attempts[0][2] == [-15, -9]
  run.start(2)
  command = run.launcher.attempts[1][0][0]
  assert f"--restore_from={tmp_path / 'attempts' / '1' / 'checkpoints'}" in command
  assert "--restore_step=4" in command and "--attempt=2" in command
  _train(run, 4, 8, saves=(6, 8))
  assert _finish(run) == "complete"
  (recovery,) = run.driver.write_summary("complete")["recoveries"]
  assert (recovery["held"], recovery["checked"], recovery["restored"]) == (4, 5, 4)
  assert (recovery["replayed"], recovery["redone"]) == (0, 1)
  assert recovery["update_gap_s"] is not None and recovery["fault_to_new_commit_s"] is not None


def test_a_revoked_attempt_publishes_nothing_and_the_reference_never_moves_back(tmp_path):
  run = Run(tmp_path)
  run.start(1)
  _train(run, 0, 4, saves=(4,))
  run.exit(0, 1)
  assert run.tick(until=True) == "failed"
  # Step 6 of the revoked attempt becomes complete after the fault: never published.
  run.store.complete[1].append(6)
  run.start(2)
  assert "--restore_step=4" in run.launcher.attempts[1][0][0]
  run.store.complete[2] = [2]
  run.tick()
  assert run.driver.committed["step"] == 4 and run.driver.committed["attempt"] == 1


def test_stale_and_repeated_records_are_ignored(tmp_path):
  run = Run(tmp_path)
  run.start(1)
  _train(run, 0, 2)
  run.exit(0, 1)
  run.tick(until=True)
  run.start(2)
  run.send(0, "step", 3, attempt=1, seq=5)
  run.send(1, "start")
  run.send(1, "initialized", 0, seq=0)
  run.send(1, "step", 1)
  assert run.tick() is None
  assert any(d["decision"] == "stale" and d["record_attempt"] == 1 for d in run.decisions())
  received = [json.loads(line) for line in
              (tmp_path / "driver" / "events.jsonl").read_text().splitlines()]
  assert [(r["kind"], r["seq"]) for r in received if r["attempt"] == 2] == [("start", 0),
                                                                             ("step", 1)]


@pytest.mark.parametrize("send, why", [
    (lambda run: run.send(0, "step", 1, digest="other"), "another run or plan"),
    (lambda run: run.send(1, "step", 1, seq=3), "skipped records 0 to 2"),
    (lambda run: run.launcher.attempts[0][1][0].sendall(b"\x00\x00\x00\x05nope!"), "wire format"),
])
def test_a_record_that_breaks_the_protocol_fails_the_attempt(tmp_path, send, why):
  run = Run(tmp_path)
  run.start(1)
  send(run)
  assert run.tick(until=True) == "failed"
  (fault,) = [d for d in run.decisions() if d["decision"] == "fault"]
  assert fault["source"] == "protocol" and why in fault["why"]


def _wait(run, seconds):
  """Moves the clock by `seconds`, in which the attempt must not fail."""
  assert run.tick() is None
  run.now += seconds
  assert run.tick() is None


def _saves_slowly(run):
  run.both("step", 1)
  run.both("saving", 1)
  _wait(run, 500)
  run.both("step", 2)


def _ends_but_stays(run):
  run.both("step", 1)
  run.both("end", 1, status="completed")
  run.exit(0, 0)
  _wait(run, 100)


@pytest.mark.parametrize("play, seconds, why", [
    (lambda run: _wait(run, 899), 2, "made no update within 900 s"),
    (lambda run: (run.both("step", 1), _wait(run, 599)), 2, "sent no record for 600 s"),
    (_saves_slowly, 401, "the checkpoint of step 1 is not complete 900 s after its save"),
    (_ends_but_stays, 21, "process 1 has not exited 120 s after its last record"),
])
def test_every_deadline_fails_the_attempt(tmp_path, play, seconds, why):
  run = Run(tmp_path)
  run.start(1)
  play(run)
  run.now += seconds
  assert run.tick(until=True) == "failed"
  (fault,) = [d for d in run.decisions() if d["decision"] == "fault"]
  assert fault["source"] == "deadline" and why in fault["why"]


def test_a_paused_process_has_no_step_deadline(tmp_path):
  run = Run(tmp_path)
  run.start(1)
  run.both("step", 1)
  run.both("paused", 1)
  _wait(run, 10_000)


def test_an_attempt_that_cannot_be_fenced_stops_the_run(tmp_path):
  run = Run(tmp_path, max_restarts=3)
  run.launcher.empty = False
  run.driver.start(1)
  run.exit(0, 1)
  assert run.tick(until=True) == "unsafe"


def test_the_restarts_are_counted_and_a_cancelled_run_does_not_restart(tmp_path):
  run = Run(tmp_path, max_restarts=1)
  launches = []
  original = run.launcher.launch_group

  def launch(*args, **kwargs):
    group = original(*args, **kwargs)
    group[0] = 1
    launches.append(group)
    return group

  run.launcher.launch_group = launch
  assert run.driver.run() == 1
  assert len(launches) == 2
  summary = json.loads((tmp_path / "driver" / "summary.json").read_text())
  assert summary["outcome"] == "failed" and summary["attempts"] == 2
  cancelled = Run(tmp_path / "cancelled", max_restarts=5)
  cancelled.driver.cancelled = True
  assert cancelled.driver.run() == 1
  assert len(cancelled.launcher.attempts) == 1
  assert [d["decision"] for d in cancelled.decisions()][-2:] == ["cancelled", "end"]


@pytest.mark.parametrize("injection, play", [
    (driver_lib.Injection("after_ready", 1, 3),
     lambda run: (run.both("step", 3), run.both("ready", 3), run.both("paused", 3))),
    (driver_lib.Injection("at_step", 0, 2), lambda run: run.send(0, "step", 2)),
    (driver_lib.Injection("while_saving", 1, 2), lambda run: run.send(1, "saving", 2)),
])
def test_an_injection_kills_its_process_once_when_due(tmp_path, injection, play):
  run = Run(tmp_path, injection=injection, max_restarts=1)
  run.start(1)
  paused = [f for f in run.launcher.attempts[0][0][0] if f.startswith("--pause_at_step")]
  assert paused == (["--pause_at_step=3"] if injection.kind == "after_ready" else [])
  assert run.tick() is None and not run.launcher.killed
  play(run)
  assert run.tick(until=True) == "failed"
  assert run.launcher.killed == [injection.rank]
  run.start(2)
  assert not any(f.startswith("--pause_at_step") for f in run.launcher.attempts[1][0][0])


AGENT = "/opt/selene_rt_agent"


def test_under_agents_each_process_starts_through_its_agent(tmp_path):
  run = Run(tmp_path, grace_s=10.0, agent=AGENT)
  run.start(1)
  command = run.launcher.attempts[0][0][1]
  cut = command.index("--")
  assert command[0] == AGENT and "--rank=1" in command[:cut] and "--grace_ms=5000" in command
  assert any(f.startswith("--status=fd:") for f in command[:cut])
  assert "--startup_ms=900000" in command and "--step_ms=600000" in command
  assert command[cut + 1:cut + 4] == [run.driver.python, "-m", "jax_titan.trainer.train"]
  assert "--process_id=1" in command[cut:] and not any(f.startswith("--events") for f in command)


def test_an_agents_records_are_numbered_apart_and_its_fault_fails_the_attempt(tmp_path):
  run = Run(tmp_path, agent=AGENT)
  run.start(1)
  run.send(1, "supervising", agent_pid=10, trainer_pid=4242, trainer_pgid=4242)
  run.send(1, "start")
  run.send(1, "initialized", 0)
  assert run.tick() is None
  assert run.launcher.attempts[0][2].trainers == {1: 4242}
  run.send(1, "fault", 0, source="deadline", why="process 1 sent no record for 600000 ms")
  assert run.tick(until=True) == "failed"
  (fault,) = [d for d in run.decisions() if d["decision"] == "fault"]
  assert fault["source"] == "agent"
  assert fault["why"] == ("the agent of process 1: deadline: process 1 sent no record for "
                          "600000 ms")


def test_an_agent_that_skips_records_fails_the_attempt(tmp_path):
  run = Run(tmp_path, agent=AGENT)
  run.start(1)
  run.send(0, "supervising", seq=1, trainer_pgid=7)
  assert run.tick(until=True) == "failed"
  (fault,) = [d for d in run.decisions() if d["decision"] == "fault"]
  assert fault["source"] == "protocol" and "the agent of process 0 skipped records 0 to 0" in (
      fault["why"])


def test_under_agents_the_drivers_deadlines_wait_out_the_grace_period(tmp_path):
  run = Run(tmp_path, grace_s=30.0, agent=AGENT)
  run.start(1)
  _wait(run, 925)
  run.now += 6
  assert run.tick(until=True) == "failed"
  (fault,) = [d for d in run.decisions() if d["decision"] == "fault"]
  assert fault["source"] == "deadline" and "made no update within 900 s" in fault["why"]


def test_the_driver_refuses_the_flags_it_sets(tmp_path):
  with pytest.raises(SystemExit, match="sets --checkpoint_dir=x"):
    driver_lib.main([f"--run_dir={tmp_path}", "--num_processes=2", "--", "--checkpoint_dir=x"])
