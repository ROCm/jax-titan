"""The records a trainer process sends the driver, and their wire format.

A record is a JSON object of `FIELDS`: the run, attempt and plan it belongs to,
the process (`rank`), its number among the process's records (`seq`), the
phase of the run, `step` (the updates done when it was sent), the process's
monotonic and wall-clock times, its `kind` and a `payload` of at most
`MAX_PAYLOAD` bytes. On the wire it is four bytes of its length, big-endian,
then its UTF-8 JSON, at most `MAX_FRAME` bytes in all.

Each process numbers its records from 0, without gaps. `Sender` never blocks
the trainer: records wait in a bounded queue for a thread that writes them.
A routine record (`ROUTINE`) replaces a waiting one of its kind, taking its
place at the end of the queue, so that a slow reader gets the latest progress
and gets the records in the order they were sent; the next routine record that
leaves says how many were replaced, and records are numbered as they leave, so
a replaced one leaves no gap. A record of another kind is never dropped.
`Decoder` splits a byte stream into records and raises on anything that breaks
the format.
"""

import collections
import json
import socket
import struct
import threading
import time

SCHEMA = 1
MAX_FRAME = 1 << 16
MAX_PAYLOAD = 1 << 12
FIELDS = ("schema", "run_id", "attempt", "plan_digest", "rank", "seq", "phase", "step",
          "monotonic_ns", "wall_ns", "kind", "payload")
# What a process reports, in the order of a run:
#   start        the process joined the run: pid, host, processes, its devices
#   initialized  the training state is new; restored: restored from `payload.step`
#   compiled     the step is compiled: lower_s, compile_s
#   step         an update's status was checked on every process: loss, grad_norm, step_time_s
#   ready        the state after `step` updates is on the devices, every array of it
#   saving       the checkpoint of `step` is written in the background
#   paused       the process waits at `step` until it is stopped
#   end          the process leaves the loop: status, "completed" or the error
KINDS = frozenset({"start", "initialized", "restored", "compiled", "step", "ready", "saving",
                   "paused", "end"})
# What the agent (csrc/selene_rt) adds about the process it supervises, numbered
# apart from the process's own records:
#   supervising  it started the process: agent_pid, trainer_pid, trainer_pgid
#   fault        it stops the process, which missed a deadline or broke the
#                protocol: source, why
#   exited       the process and all it started are gone, or the agent gave up:
#                code, signal, started, terminated, empty, repeated
AGENT_KINDS = frozenset({"supervising", "fault", "exited"})
ROUTINE = frozenset({"step"})
_LENGTH = struct.Struct(">I")


class FrameError(ValueError):
  """A byte stream or a record that breaks the wire format."""


def check(record) -> dict:
  """`record`, if it has the fields and types of a record; raises FrameError."""
  if not isinstance(record, dict) or set(record) != set(FIELDS):
    raise FrameError(f"a record has the fields {sorted(FIELDS)}, not "
                     f"{sorted(record) if isinstance(record, dict) else type(record).__name__}")
  if record["schema"] != SCHEMA:
    raise FrameError(f"schema {record['schema']!r}, and this reader takes {SCHEMA}")
  if record["kind"] not in KINDS | AGENT_KINDS:
    raise FrameError(f"no kind {record['kind']!r}")
  for name in ("attempt", "rank", "seq", "monotonic_ns", "wall_ns"):
    if not isinstance(record[name], int) or isinstance(record[name], bool) or record[name] < 0:
      raise FrameError(f"{name} {record[name]!r} is no count")
  if record["step"] is not None and (not isinstance(record["step"], int) or record["step"] < 0):
    raise FrameError(f"step {record['step']!r} is no count")
  if not isinstance(record["payload"], dict):
    raise FrameError("a payload is a JSON object")
  if len(json.dumps(record["payload"])) > MAX_PAYLOAD:
    raise FrameError(f"a payload of more than {MAX_PAYLOAD} bytes")
  return record


def encode(record: dict) -> bytes:
  body = json.dumps(check(record), sort_keys=True, separators=(",", ":")).encode()
  if len(body) > MAX_FRAME:
    raise FrameError(f"a record of {len(body)} bytes, more than {MAX_FRAME}")
  return _LENGTH.pack(len(body)) + body


class Decoder:
  """Splits a byte stream into records."""

  def __init__(self):
    self._buffer = bytearray()

  def feed(self, data: bytes) -> list[dict]:
    """The records that `data` completes; raises FrameError on a bad frame."""
    self._buffer += data
    out = []
    while len(self._buffer) >= _LENGTH.size:
      (length,) = _LENGTH.unpack_from(self._buffer)
      if not 0 < length <= MAX_FRAME:
        raise FrameError(f"a frame of {length} bytes")
      if len(self._buffer) < _LENGTH.size + length:
        break
      body = bytes(self._buffer[_LENGTH.size:_LENGTH.size + length])
      del self._buffer[:_LENGTH.size + length]
      try:
        record = json.loads(body)
      except ValueError:
        raise FrameError("a frame that holds no JSON") from None
      out.append(check(record))
    return out

  @property
  def pending(self) -> int:
    """Bytes of a record not yet complete."""
    return len(self._buffer)


def connect(address: str) -> socket.socket:
  """A socket to `address`: `fd:N`, a socket this process inherited as file
  descriptor N, or `tcp:HOST:PORT`."""
  kind, _, rest = address.partition(":")
  if kind == "fd":
    return socket.socket(fileno=int(rest))
  if kind == "tcp":
    host, _, port = rest.rpartition(":")
    return socket.create_connection((host, int(port)), timeout=30)
  raise ValueError(f"--events={address}: give fd:N or tcp:HOST:PORT")


class Sender:
  """Sends the records of one process to `address` from a thread of its own."""

  def __init__(self, address: str, identity: dict, queue_limit: int = 256):
    """`identity` holds `run_id`, `attempt`, `plan_digest` and `rank`."""
    self._identity = dict(identity)
    self._socket = connect(address)
    self._socket.settimeout(None)
    self._queue = collections.deque()
    self._limit = queue_limit
    self._ready = threading.Condition()
    self._seq = 0
    self._replaced = 0
    self._closed = False
    self.error = None
    self._thread = threading.Thread(target=self._write, name="jax-titan-events", daemon=True)
    self._thread.start()

  def send(self, kind: str, step: int | None = None, phase: str = "", **payload) -> None:
    """Queues a record; returns at once."""
    record = {**self._identity, "schema": SCHEMA, "seq": 0, "phase": phase, "step": step,
              "monotonic_ns": time.monotonic_ns(), "wall_ns": time.time_ns(), "kind": kind,
              "payload": payload}
    with self._ready:
      if self.error is not None or self._closed:
        return
      if kind in ROUTINE:
        waiting = [r for r in self._queue if r["kind"] == kind]
        if waiting:
          self._queue.remove(waiting[0])
          self._replaced += 1
        elif sum(r["kind"] in ROUTINE for r in self._queue) >= self._limit:
          self._replaced += 1
          return
      self._queue.append(record)
      self._ready.notify()

  def _write(self) -> None:
    while True:
      with self._ready:
        while not self._queue and not self._closed:
          self._ready.wait()
        if not self._queue:
          return
        record = self._queue.popleft()
        record["seq"] = self._seq
        self._seq += 1
        if record["kind"] in ROUTINE:
          record["payload"] = {**record["payload"], "replaced": self._replaced}
      try:
        self._socket.sendall(encode(record))
      except OSError as e:
        with self._ready:
          self.error = e
          self._queue.clear()
        return

  def close(self, timeout_s: float = 30.0) -> None:
    """Sends what is queued, within `timeout_s`, and closes the socket."""
    with self._ready:
      self._closed = True
      self._ready.notify()
    self._thread.join(timeout_s)
    self._socket.close()
