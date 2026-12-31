"""Runs a command as several JAX processes on this machine, as one run.

Each process gets the flags of `jax_titan.runtime.distributed` for its index:
one coordinator address on the loopback interface, and a transfer address of
its own for copies between processes' devices.
"""

import os
import socket
import subprocess
import sys
import time


def free_port() -> int:
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


def flags(num_processes: int, index: int, coordinator_port: int, transfer_port: int | None,
          heartbeat_timeout_s: int = 30) -> list[str]:
  """The trainer's flags of process `index` of a run on this machine; without
  `transfer_port`, no transfer server."""
  return [
      f"--num_processes={num_processes}", f"--process_id={index}",
      f"--coordinator_address=127.0.0.1:{coordinator_port}",
      *([f"--transfer_address=127.0.0.1:{transfer_port}"] if transfer_port else []),
      f"--heartbeat_timeout_s={heartbeat_timeout_s}", "--shutdown_timeout_s=60",
      "--initialization_timeout_s=60",
  ]


def env() -> dict:
  # os.environ, not the process environment: see conftest's ROCPROFILER note. JAX's coordination
  # service connects through a proxy that the environment names unless told not to.
  return {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}


def run(commands: list[list[str]], cwd,
        timeout_s: float = 600) -> list[subprocess.CompletedProcess]:
  """Runs `commands`, one per process, at once; returns their results in that
  order. Kills every process still running at the timeout, or once one has
  failed and the others have had a minute to fail too."""
  procs = [subprocess.Popen(c, cwd=cwd, env=env(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True) for c in commands]
  deadline = time.monotonic() + timeout_s
  failed_at = None
  outs = [None] * len(procs)

  def drain(i, p):
    outs[i] = p.communicate()

  while any(o is None for o in outs):
    for i, p in enumerate(procs):
      if outs[i] is None and p.poll() is not None:
        drain(i, p)
        if p.returncode and failed_at is None:
          failed_at = time.monotonic()
    now = time.monotonic()
    if now > deadline or (failed_at is not None and now > failed_at + 60):
      for i, p in enumerate(procs):
        if outs[i] is None:
          p.kill()
          drain(i, p)
      break
    time.sleep(0.1)
  return [subprocess.CompletedProcess(c, p.returncode, o, e)
          for c, p, (o, e) in zip(commands, procs, outs)]


def trainer(num_processes: int, flags_of, cwd, timeout_s: float = 600, transfers: bool = True):
  """Runs the trainer as `num_processes` processes; `flags_of(index)` gives
  the trainer flags of process `index` beyond those of `flags`. `transfers`
  starts JAX's transfer server in each, which CPUs need."""
  port = free_port()
  commands = [[sys.executable, "-m", "jax_titan.trainer.train",
               *flags(num_processes, i, port, free_port() if transfers else None), *flags_of(i)]
              for i in range(num_processes)]
  return run(commands, cwd, timeout_s)
