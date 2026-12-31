"""Runs a training run of several processes as attempts, and restarts it from its
last committed checkpoint when one of them fails: the direct path of the SeleneRT
RFC (https://github.com/ROCm/jax-titan/issues/79).

  python -m jax_titan.runtime.driver --run_dir=RUN --num_processes=2 \
      [--local_device_ids=0,1,2,3/4,5,6,7] [--transfers] [--max_restarts=1] \
      [--deadline_startup_s=S ...] [--inject=KIND:RANK:STEP] [--agent=PATH] -- TRAINER_FLAGS

An attempt starts every process of the run through a launcher, with a
coordinator of its own and a checkpoint directory of its own,
RUN/attempts/<k>/checkpoints, from the committed checkpoint. The driver reads
every process's records (jax_titan.runtime.events) and the attempt's checkpoint
directory, and it alone writes the committed reference, RUN/committed.json
(jax_titan.runtime.commits): it moves it to each later step that the active
attempt has written completely, never back, and never for an attempt it has
revoked. It alone deletes checkpoints too: once the active attempt has
published, all but its latest --keep complete steps, and every earlier
attempt's. When a process exits before the run is done, breaks the protocol or
misses a deadline, the driver revokes the attempt, stops every process of it,
confirms that none is left, and starts the next attempt from the committed
reference, at most --max_restarts times. It stops without a restart when it
cannot confirm that the processes are gone, and when the user interrupts it.

With --agent, each process runs under SeleneRT's agent (csrc/selene_rt,
docs/selene_rt.md), which starts it in a process group of its own, enforces
the deadlines on its host, stops it and what it left, and forwards its records
with the agent's own. The driver then fails an attempt on an agent's fault as
well.

RUN/driver/decisions.jsonl is the ordered record of what the driver did, and
RUN/driver/events.jsonl every record it accepted with the time it received it.
Each attempt has a manifest and the output of its processes in
RUN/attempts/<k>, and RUN/driver/summary.json has, at the end, the phases of
each recovery. The processes write their logs to RUN/trainer, where each attempt
appends to the same files, for `jax_titan.observability.ettr`.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import selectors
import signal
import socket
import subprocess
import sys
import time

from jax_titan.runtime import commits
from jax_titan.runtime import events as events_lib

# Trainer flags the driver sets for each attempt and process.
_OWN_FLAGS = ("num_processes", "process_id", "coordinator_address", "transfer_address",
              "local_device_ids", "run_id", "attempt", "plan_digest", "events", "checkpoint_dir",
              "checkpoint_keep", "run_dir", "restore_from", "restore_step", "pause_at_step",
              "log_file")
INJECTIONS = ("after_ready", "at_step", "while_saving")


@dataclasses.dataclass(frozen=True)
class Deadlines:
  """Seconds the driver waits before it fails an attempt."""

  startup_s: float = 900.0  # from the launch to every process's first update
  step_s: float = 600.0  # without a record from a process that trains
  save_s: float = 900.0  # for a checkpoint that the processes write to be complete
  drain_s: float = 120.0  # for a process to exit after its last record


@dataclasses.dataclass(frozen=True)
class Injection:
  """A fault the driver makes once, in the first attempt, for a recovery drill.

  `after_ready` stops every process once the state after `step` updates is
  ready and the checkpoints saved before it are written (the trainer's
  --pause_at_step), and then kills `rank`; `at_step` kills
  `rank` when it reports update `step`; `while_saving` kills it while the
  checkpoint of `step` is written.
  """

  kind: str
  rank: int
  step: int

  @classmethod
  def parse(cls, text: str) -> "Injection":
    kind, rank, step = text.split(":")
    if kind not in INJECTIONS:
      raise ValueError(f"--inject={text}: the kind is one of {', '.join(INJECTIONS)}")
    return cls(kind, int(rank), int(step))


@dataclasses.dataclass(frozen=True)
class Plan:
  """What every attempt of a run starts."""

  run_dir: pathlib.Path
  run_id: str
  num_processes: int
  trainer_flags: tuple
  local_device_ids: tuple | None = None
  transfers: bool = False
  max_restarts: int = 1
  keep: int = 2  # complete checkpoints of the active attempt to keep; 0 keeps every one
  deadlines: Deadlines = Deadlines()
  agent: str | None = None  # the agent that each process runs under

  def digest(self) -> str:
    """The digest of what every attempt runs, which every record carries."""
    plan = {"run_id": self.run_id, "num_processes": self.num_processes,
            "trainer_flags": list(self.trainer_flags), "local_device_ids": self.local_device_ids,
            "transfers": self.transfers}
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def _free_port() -> int:
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


def _environment() -> dict:
  # JAX's coordination service connects through a proxy that the environment names unless told
  # not to, also on the loopback interface.
  env = dict(os.environ)
  for name in ("NO_PROXY", "no_proxy"):
    env[name] = ",".join(filter(None, [env.get(name, ""), "127.0.0.1,localhost"]))
  return env


class _Group(list):
  """The processes of an attempt, and the process group of each one's trainer
  that its agent reported."""

  def __init__(self, processes):
    super().__init__(processes)
    self.trainers = {}


class LocalLauncher:
  """Starts the processes of an attempt on this host, each in a process group
  of its own, and stops them by their groups."""

  host = "127.0.0.1"

  def launch_group(self, commands, fds, logs, cwd=None):
    """Starts `commands`, process i inheriting the file descriptor fds[i] and
    writing its output to logs[i]."""
    group = _Group([])
    for command, fd, log in zip(commands, fds, logs):
      with open(log, "ab") as out:
        group.append(subprocess.Popen(command, pass_fds=(fd,), start_new_session=True, cwd=cwd,
                                      env=_environment(), stdout=out, stderr=subprocess.STDOUT))
    return group

  def poll(self, group) -> list:
    return [p.poll() for p in group]

  def kill(self, group, rank: int) -> None:
    self._signal(group[rank], signal.SIGKILL)

  def cancel_group(self, group, grace_s: float) -> None:
    """Sends every process group SIGTERM, and SIGKILL to what is left after
    `grace_s` seconds."""
    for p in group:
      self._signal(p, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and any(p.poll() is None for p in group):
      time.sleep(0.1)
    for p in group:
      self._signal(p, signal.SIGKILL)
    for p in group:
      p.wait()

  def confirm_empty(self, group) -> bool:
    """Whether every process of the attempt, and every process of their
    groups, has exited."""
    for p in group:
      if p.poll() is None:
        return False
      try:
        os.killpg(p.pid, 0)
        return False
      except ProcessLookupError:
        pass
      except PermissionError:
        return False
    return True

  @staticmethod
  def _signal(p, sig) -> None:
    try:
      os.killpg(p.pid, sig)
    except ProcessLookupError:
      pass


class AgentLauncher(LocalLauncher):
  """LocalLauncher for processes that each run under an agent, which starts its
  trainer in a process group of its own and reports it: a drill's kill goes to
  the trainer's group, and an attempt is empty once the agents' groups and the
  trainers' are."""

  def kill(self, group, rank: int) -> None:
    pgid = group.trainers.get(rank)
    if pgid is None:
      super().kill(group, rank)
      return
    try:
      os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
      pass

  def cancel_group(self, group, grace_s: float) -> None:
    """The agents stop their trainers within half of `grace_s`; what is left
    gets SIGKILL after it."""
    super().cancel_group(group, grace_s)
    for pgid in group.trainers.values():
      try:
        os.killpg(pgid, signal.SIGKILL)
      except ProcessLookupError:
        pass

  def confirm_empty(self, group) -> bool:
    if not super().confirm_empty(group):
      return False
    for pgid in group.trainers.values():
      try:
        os.killpg(pgid, 0)
        return False
      except ProcessLookupError:
        pass
      except PermissionError:
        return False
    return True


class _Rank:
  """What the driver knows of one process of the active attempt."""

  def __init__(self, index, sock):
    self.index = index
    self.sock = sock
    self.decoder = events_lib.Decoder()
    self.next_seq = 0
    self.next_agent_seq = 0
    self.last_record = None
    self.first = {}  # kind -> receipt time of the first record of the kind
    self.restored = None
    self.updates = None  # the updates of the last step record
    self.ready = 0  # the updates of the last state it reported ready
    self.paused = None
    self.end_status = None
    self.exited = None  # the exit code
    self.exited_at = None
    self.agent_fault = None  # why the agent stopped the process
    self.agent_exit = None  # the payload of the agent's exited record


class Driver:
  """Runs the attempts of `plan`; see the module's docstring.

  `launcher`, `clock` (monotonic seconds) and `store` (with `complete_steps`)
  are this host's by default; tests give their own.
  """

  def __init__(self, plan: Plan, launcher=None, clock=time.monotonic, store=commits,
               injection: Injection | None = None, python=sys.executable, tick_s: float = 0.2,
               grace_s: float = 10.0, cwd=None):
    self.plan = plan
    self.launcher = launcher or (AgentLauncher() if plan.agent else LocalLauncher())
    self.clock = clock
    self.store = store
    self.injection = injection
    self.python = python
    self.tick_s = tick_s
    self.grace_s = grace_s
    self.cwd = cwd
    self.digest = plan.digest()
    self.committed = commits.read(plan.run_dir)
    self.revoked = set()
    self.attempt = 0
    self.cancelled = False
    self.timeline = []  # one dict per attempt
    attempts = plan.run_dir / "attempts"
    earlier = ([int(a.name) for a in attempts.iterdir() if a.name.isdigit()]
               if attempts.is_dir() else [])
    self.first_attempt = max(earlier, default=0) + 1
    self._injected = False
    self._group = None
    self._ranks = []
    self._selector = None
    self._saving = {}  # step -> receipt time of its first saving record
    driver_dir = plan.run_dir / "driver"
    driver_dir.mkdir(parents=True, exist_ok=True)
    self._decisions = open(driver_dir / "decisions.jsonl", "a")
    self._events = open(driver_dir / "events.jsonl", "a")

  # The record of what the driver did and received.

  def decide(self, what: str, **fields) -> None:
    self._decisions.write(json.dumps({"decision": what, "time": time.time(),
                                      "clock": self.clock(), "attempt": self.attempt,
                                      **fields}) + "\n")
    self._decisions.flush()

  def directory(self, attempt: int) -> pathlib.Path:
    return self.plan.run_dir / "attempts" / str(attempt)

  # An attempt.

  def commands(self, attempt: int, fds, restore: dict | None) -> list[list[str]]:
    """The command of every process of `attempt`, process i inheriting fds[i]."""
    port = _free_port()
    out = []
    for i, fd in enumerate(fds):
      own = [f"--num_processes={self.plan.num_processes}", f"--process_id={i}",
             f"--coordinator_address={self.launcher.host}:{port}",
             f"--run_id={self.plan.run_id}", f"--attempt={attempt}",
             f"--plan_digest={self.digest}",
             f"--checkpoint_dir={self.directory(attempt) / 'checkpoints'}",
             "--checkpoint_keep=0", f"--run_dir={self.plan.run_dir / 'trainer'}"]
      if self.plan.transfers:
        own.append(f"--transfer_address={self.launcher.host}:{_free_port()}")
      if self.plan.local_device_ids:
        own.append(f"--local_device_ids={self.plan.local_device_ids[i]}")
      if restore:
        own += [f"--restore_from={restore['directory']}", f"--restore_step={restore['step']}"]
      if self._injects(attempt) and self.injection.kind == "after_ready":
        own.append(f"--pause_at_step={self.injection.step}")
      trainer = [self.python, "-m", "jax_titan.trainer.train", *self.plan.trainer_flags, *own]
      if not self.plan.agent:
        out.append([*trainer, f"--events=fd:{fd}"])
        continue
      # The agent gives the trainer its own --events.
      d = self.plan.deadlines
      out.append([self.plan.agent, f"--status=fd:{fd}", f"--rank={i}",
                  f"--run_id={self.plan.run_id}", f"--attempt={attempt}",
                  f"--plan_digest={self.digest}", f"--startup_ms={int(d.startup_s * 1000)}",
                  f"--step_ms={int(d.step_s * 1000)}", f"--drain_ms={int(d.drain_s * 1000)}",
                  f"--grace_ms={int(self.grace_s * 500)}", "--", *trainer])
    return out

  def _injects(self, attempt: int) -> bool:
    return (self.injection is not None and attempt == self.first_attempt
            and not self._injected)

  def start(self, attempt: int) -> None:
    """Starts every process of `attempt` from the committed reference."""
    self._close_attempt()
    self.attempt = attempt
    restore = self.committed
    directory = self.directory(attempt)
    (directory / "checkpoints").mkdir(parents=True, exist_ok=True)
    pairs = [socket.socketpair() for _ in range(self.plan.num_processes)]
    for parent, child in pairs:
      child.set_inheritable(True)
      parent.setblocking(False)
    fds = [child.fileno() for _, child in pairs]
    commands = self.commands(attempt, fds, restore)
    manifest = {"run_id": self.plan.run_id, "attempt": attempt, "plan_digest": self.digest,
                "restore": restore, "commands": commands, "time": time.time()}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    self._group = self.launcher.launch_group(
        commands, fds, [directory / f"process{i}.out" for i in range(len(commands))],
        cwd=self.cwd)
    for _, child in pairs:
      child.close()
    self._selector = selectors.DefaultSelector()
    self._ranks = []
    for i, (parent, _) in enumerate(pairs):
      rank = _Rank(i, parent)
      self._selector.register(parent, selectors.EVENT_READ, rank)
      self._ranks.append(rank)
    self._saving = {}
    now = self.clock()
    self.timeline.append({"attempt": attempt, "launched": now, "restore": restore,
                          "first": {}, "commits": []})
    self.decide("launch", restore=restore, processes=len(commands))

  def _read(self, rank: _Rank) -> str | None:
    """Reads what `rank`'s socket holds; returns why the attempt fails, or None."""
    while True:
      try:
        data = rank.sock.recv(1 << 16)
      except (BlockingIOError, InterruptedError):
        return None
      except OSError:
        data = b""
      if not data:
        self._selector.unregister(rank.sock)
        rank.sock.close()
        return None
      try:
        records = rank.decoder.feed(data)
      except events_lib.FrameError as e:
        return f"process {rank.index} broke the wire format: {e}"
      for record in records:
        why = self._accept(rank, record)
        if why:
          return why

  def _accept(self, rank: _Rank, record: dict) -> str | None:
    """Takes one record of `rank`; returns why the attempt fails, or None."""
    if record["run_id"] != self.plan.run_id or record["plan_digest"] != self.digest:
      return f"process {rank.index} sent a record of another run or plan"
    if record["attempt"] != self.attempt:
      self.decide("stale", rank=rank.index, record_attempt=record["attempt"], seq=record["seq"])
      return None
    if record["rank"] != rank.index:
      return f"process {rank.index} sent a record of process {record['rank']}"
    # An agent numbers its own records apart from the process's.
    agent = record["kind"] in events_lib.AGENT_KINDS
    expected = rank.next_agent_seq if agent else rank.next_seq
    if record["seq"] < expected:
      return None
    if record["seq"] > expected:
      sender = f"the agent of process {rank.index}" if agent else f"process {rank.index}"
      return f"{sender} skipped records {expected} to {record['seq'] - 1}"
    now = self.clock()
    if agent:
      rank.next_agent_seq += 1
    else:
      rank.next_seq += 1
      rank.last_record = now
    rank.first.setdefault(record["kind"], now)
    first = self.timeline[-1]["first"].setdefault(record["kind"], {})
    first.setdefault(str(record["step"]), now)
    self._events.write(json.dumps({"received": now, **record}) + "\n")
    kind, step = record["kind"], record["step"]
    if kind == "restored":
      rank.restored = step
    elif kind == "initialized":
      rank.restored = 0
    elif kind == "step":
      rank.updates = step
    elif kind == "ready":
      rank.ready = max(rank.ready, step)
    elif kind == "saving":
      self._saving.setdefault(step, now)
    elif kind == "paused":
      rank.paused = step
    elif kind == "end":
      rank.end_status = record["payload"].get("status")
    elif kind == "supervising":
      pgid = record["payload"].get("trainer_pgid")
      if isinstance(pgid, int) and hasattr(self._group, "trainers"):
        self._group.trainers[rank.index] = pgid
    elif kind == "fault":
      payload = record["payload"]
      rank.agent_fault = (f"the agent of process {rank.index}: {payload.get('source')}: "
                          f"{payload.get('why')}")
    elif kind == "exited":
      rank.agent_exit = record["payload"]
    return None

  def _publish(self) -> None:
    """Moves the committed reference to the latest complete step of the active
    attempt, when it is later than the one it names."""
    if self.attempt in self.revoked:
      return
    directory = self.directory(self.attempt) / "checkpoints"
    complete = self.store.complete_steps(directory)
    if not complete or (self.committed and complete[-1] <= self.committed["step"]):
      return
    reference = {"run_id": self.plan.run_id, "attempt": self.attempt, "step": complete[-1],
                 "directory": str(directory),
                 "generation": (self.committed or {}).get("generation", 0) + 1,
                 "time": time.time()}
    commits.publish(self.plan.run_dir, reference)
    self.committed = reference
    self.timeline[-1]["commits"].append((self.clock(), complete[-1]))
    self.decide("publish", step=complete[-1], generation=reference["generation"])
    self._retain(complete)

  def _retain(self, complete: list[int]) -> None:
    """Deletes the checkpoints that no restart can need, now that the active
    attempt has published the latest of its `complete` steps."""
    if not self.plan.keep:
      return
    directory = self.directory(self.attempt) / "checkpoints"
    deleted = []
    for step in complete[:-self.plan.keep]:
      self.store.delete(directory, step)
      deleted.append((self.attempt, step))
    for earlier in sorted((self.plan.run_dir / "attempts").iterdir()):
      if earlier.name.isdigit() and int(earlier.name) < self.attempt:
        for step in self.store.steps(earlier / "checkpoints"):
          self.store.delete(earlier / "checkpoints", step)
          deleted.append((int(earlier.name), step))
    if deleted:
      self.decide("delete", checkpoints=deleted)

  def _inject(self) -> None:
    if not self._injects(self.attempt):
      return
    kind, rank, step = self.injection.kind, self.injection.rank, self.injection.step
    target = self._ranks[rank]
    due = {"after_ready": all(r.paused == step for r in self._ranks),
           "at_step": target.updates == step,
           "while_saving": step in self._saving}[kind]
    if due:
      self._injected = True
      self.launcher.kill(self._group, rank)
      self.decide("inject", kind=kind, rank=rank, step=step)

  def _exits(self) -> str | None:
    """Why the attempt fails because of a process that exited, or "complete"
    once every process has finished the run, or None."""
    now = self.clock()
    for rank, code in zip(self._ranks, self.launcher.poll(self._group)):
      if code is None or rank.exited is not None:
        continue
      rank.exited, rank.exited_at = code, now
      if rank.sock.fileno() != -1:
        why = self._read(rank)
        if why:
          return why
      if code != 0 or rank.end_status != "completed":
        return f"process {rank.index} exited with {code} ({rank.end_status or 'no end record'})"
    if all(r.exited == 0 for r in self._ranks):
      return "complete"
    return None

  def _overdue(self) -> str | None:
    d, now = self.plan.deadlines, self.clock()
    launched = self.timeline[-1]["launched"]
    # Agents enforce the same deadlines and need the grace period to report and
    # stop their processes; the driver's own are then the backstop.
    margin = self.grace_s if self.plan.agent else 0.0
    for rank in self._ranks:
      if rank.exited is not None:
        continue
      if rank.updates is None:
        if now - launched > d.startup_s + margin:
          return f"process {rank.index} made no update within {d.startup_s:.0f} s of its launch"
      elif rank.end_status is not None:
        if now - rank.last_record > d.drain_s + margin:
          return f"process {rank.index} has not exited {d.drain_s:.0f} s after its last record"
      elif rank.paused is None and now - rank.last_record > d.step_s + margin:
        return f"process {rank.index} sent no record for {d.step_s:.0f} s"
    directory = self.directory(self.attempt) / "checkpoints"
    complete = set(self.store.complete_steps(directory)) if self._saving else set()
    for step, since in self._saving.items():
      if step not in complete and now - since > d.save_s:
        return f"the checkpoint of step {step} is not complete {d.save_s:.0f} s after its save"
    return None

  def tick(self) -> str | None:
    """One turn of the attempt's loop: reads the records that arrived, publishes,
    makes a due injection and checks exits and deadlines. Returns "complete",
    "failed", "unsafe" or "cancelled" once the attempt is over, else None."""
    for key, _ in self._selector.select(timeout=self.tick_s):
      why = self._read(key.data)
      if why:
        self._events.flush()
        return self._fail("protocol", why)
    self._events.flush()
    for rank in self._ranks:
      if rank.agent_fault:
        return self._fail("agent", rank.agent_fault)
    self._publish()
    if self.cancelled:
      self.revoked.add(self.attempt)
      self.launcher.cancel_group(self._group, self.grace_s)
      empty = self.launcher.confirm_empty(self._group)
      self._drain()
      self.decide("cancelled", empty=empty)
      return "cancelled"
    self._inject()
    why = self._exits()
    if why == "complete":
      return self._complete()
    if why:
      return self._fail("exit", why)
    why = self._overdue()
    if why:
      return self._fail("deadline", why)
    return None

  def _fail(self, source: str, why: str) -> str:
    """Revokes the attempt, stops its processes and confirms that none is left."""
    now = self.clock()
    self.revoked.add(self.attempt)
    # The updates whose state every process reported ready, and those whose status every
    # process checked, which may be more.
    held = min((r.ready for r in self._ranks), default=0)
    checked = min((r.updates or 0 for r in self._ranks), default=0)
    self.decide("fault", source=source, why=why, held=held, checked=checked)
    self.timeline[-1].update(fault=now, fault_source=source, fault_why=why, held=held,
                             checked=checked)
    self.launcher.cancel_group(self._group, self.grace_s)
    empty = self.launcher.confirm_empty(self._group)
    self.timeline[-1]["fenced"] = self.clock()
    self._drain()
    self.decide("fenced", empty=empty)
    return "failed" if empty else "unsafe"

  def _drain(self) -> None:
    """Reads what the stopped processes, or their agents, sent last."""
    for rank in self._ranks:
      if rank.sock.fileno() != -1:
        self._read(rank)
    self._events.flush()

  def _complete(self) -> str:
    self._publish()
    last = max(self._saving, default=None)
    if last is not None and (self.committed is None or self.committed["step"] < last):
      return self._fail("exit", f"the processes exited with the checkpoint of step {last} "
                        "incomplete")
    self.timeline[-1]["completed"] = self.clock()
    self.decide("complete", step=(self.committed or {}).get("step"))
    return "complete"

  def run(self) -> int:
    """Runs attempts until the run is complete, the restarts are spent, an
    attempt cannot be fenced or the user cancels. Returns 0 when complete."""
    outcome = None
    for attempt in range(self.first_attempt, self.first_attempt + self.plan.max_restarts + 1):
      self.start(attempt)
      outcome = None
      while outcome is None:
        outcome = self.tick()
      self._close_attempt()
      if outcome in ("complete", "unsafe", "cancelled"):
        break
    self.decide("end", outcome=outcome)
    self.write_summary(outcome)
    return 0 if outcome == "complete" else 1

  def write_summary(self, outcome: str) -> dict:
    """RUN/driver/summary.json: each attempt's phases, and each recovery's."""
    recoveries = []
    for failed, retry in zip(self.timeline, self.timeline[1:]):
      if "fault" not in failed:
        continue
      held, restored = failed.get("held", 0), (retry["restore"] or {}).get("step", 0)
      first = retry["first"]
      after = [t for t, step in retry["commits"] if step > held]
      recoveries.append({
          "attempt": failed["attempt"], "source": failed["fault_source"],
          "why": failed["fault_why"], "held": held, "checked": failed["checked"],
          "restored": restored, "replayed": max(held - restored, 0),
          "redone": max(failed["checked"] - restored, 0),
          "fault_to_fenced_s": failed["fenced"] - failed["fault"],
          "fault_to_relaunch_s": retry["launched"] - failed["fault"],
          "fault_to_compiled_s": _since(first, "compiled", failed["fault"]),
          "fault_to_restored_s": _since(first, "restored", failed["fault"]),
          "fault_to_first_update_s": _since(first, "step", failed["fault"]),
          "update_gap_s": _gap(failed, retry, held),
          "fault_to_new_commit_s": after[0] - failed["fault"] if after else None,
      })
    summary = {"run_id": self.plan.run_id, "outcome": outcome, "attempts": len(self.timeline),
               "committed": self.committed, "recoveries": recoveries,
               "timeline": [{k: v for k, v in t.items() if k != "first"} for t in self.timeline]}
    path = self.plan.run_dir / "driver" / "summary.json"
    path.write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary

  def _close_attempt(self) -> None:
    if self._selector is not None:
      self._selector.close()
      self._selector = None
    for rank in self._ranks:
      rank.sock.close()

  def close(self) -> None:
    self._close_attempt()
    self._decisions.close()
    self._events.close()


def _gap(failed: dict, retry: dict, held: int) -> float | None:
  """Seconds from the failed attempt's update `held` to the retry's next one."""
  after = retry["first"].get("step", {}).get(str(held + 1))
  if after is None:
    return None
  return after - failed["first"].get("step", {}).get(str(held), failed["fault"])


def _since(first: dict, kind: str, t0: float) -> float | None:
  """Seconds from t0 to the first record of `kind` of any process."""
  times = list(first.get(kind, {}).values())
  return min(times) - t0 if times else None


def parse_args(argv=None):
  argv = list(sys.argv[1:] if argv is None else argv)
  if "--" not in argv:
    raise SystemExit("give the trainer's flags after --")
  cut = argv.index("--")
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--run_dir", required=True)
  parser.add_argument("--run_id", default="", help="Default the run directory's name.")
  parser.add_argument("--num_processes", type=int, required=True)
  parser.add_argument("--local_device_ids", default="",
                      help="Each process's --local_device_ids, separated by '/'.")
  parser.add_argument("--transfers", action="store_true",
                      help="Give each process a --transfer_address, which CPUs need.")
  parser.add_argument("--max_restarts", type=int, default=1)
  parser.add_argument("--keep", type=int, default=2,
                      help="Complete checkpoints of the active attempt to keep; 0 keeps every one.")
  parser.add_argument("--grace_s", type=float, default=10.0,
                      help="Seconds from SIGTERM to SIGKILL when the driver stops an attempt. "
                      "JAX's preemption service catches SIGTERM, so a JAX process ends at the "
                      "SIGKILL.")
  for name, default in dataclasses.asdict(Deadlines()).items():
    parser.add_argument(f"--deadline_{name}", type=float, default=default)
  parser.add_argument("--inject", default="", help=f"KIND:RANK:STEP, KIND one of {INJECTIONS}.")
  parser.add_argument("--agent", default="",
                      help="SeleneRT's agent (csrc/selene_rt), to run each process under.")
  args = parser.parse_args(argv[:cut])
  return args, argv[cut + 1:]


def main(argv=None) -> int:
  args, trainer_flags = parse_args(argv)
  taken = [f for f in trainer_flags if f.lstrip("-").split("=")[0] in _OWN_FLAGS]
  if taken:
    raise SystemExit(f"the driver sets {', '.join(taken)} itself")
  ids = tuple(args.local_device_ids.split("/")) if args.local_device_ids else None
  if ids and len(ids) != args.num_processes:
    raise SystemExit(f"--local_device_ids names {len(ids)} processes, not {args.num_processes}")
  agent = os.path.abspath(args.agent) if args.agent else None
  if agent and not os.access(agent, os.X_OK):
    raise SystemExit(f"--agent={args.agent} is no executable")
  run_dir = pathlib.Path(args.run_dir).absolute()
  run_dir.mkdir(parents=True, exist_ok=True)
  plan = Plan(run_dir=run_dir, run_id=args.run_id or run_dir.name,
              num_processes=args.num_processes, trainer_flags=tuple(trainer_flags),
              local_device_ids=ids, transfers=args.transfers, max_restarts=args.max_restarts,
              keep=args.keep, agent=agent,
              deadlines=Deadlines(**{k: getattr(args, f"deadline_{k}")
                                     for k in dataclasses.asdict(Deadlines())}))
  driver = Driver(plan, injection=Injection.parse(args.inject) if args.inject else None,
                  grace_s=args.grace_s)

  def cancel(signum, frame):  # pylint: disable=unused-argument
    driver.cancelled = True

  signal.signal(signal.SIGINT, cancel)
  signal.signal(signal.SIGTERM, cancel)
  try:
    code = driver.run()
  finally:
    driver.close()
  summary = json.loads((run_dir / "driver" / "summary.json").read_text())
  print(json.dumps({"outcome": summary["outcome"], "attempts": summary["attempts"],
                    "committed": summary["committed"], "recoveries": summary["recoveries"]},
                   indent=1))
  return code


if __name__ == "__main__":
  raise SystemExit(main())
