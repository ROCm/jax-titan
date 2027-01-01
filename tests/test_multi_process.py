"""A run over several processes, one per node in production and two on one host
here, trains as one process does: FSDP over the devices of both, and a pipeline
whose two stages lie in different processes. A checkpoint written by two
processes resumes in one."""

import os
import pathlib
import random
import resource
import shutil
import socket
import subprocess
import sys

import numpy as np
import pytest

from jax_titan.observability import records
from jax_titan.trainer import train

REPO = pathlib.Path(__file__).resolve().parents[1]
FLAGS = [
    "--platform=cpu", "--model=llama3-test", "--data=synthetic", "--seq_len=64",
    "--microbatches=4", "--microbatch_size=4", "--steps=4", "--warmup_steps=2",
    '--model_overrides={"vocab_size": 1024}', "--dtype=float32",
    "--eval_every=2", "--eval_batches=1",
]
# The most memory a process here may lock: a pipeline over CPU processes needs no limit.
LOCKED_MEMORY = resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]


def _free_ports(count: int) -> list[int]:
  """`count` distinct ports, free now and below the kernel's ephemeral range.

  The trainer binds them seconds later, and a socket that takes one meanwhile
  hangs the run instead of failing it: XLA's transfer server binds with
  SO_REUSEPORT and retries a connect without end. A port the kernel gives out
  for port 0, as Gloo and gRPC bind, never lies below the ephemeral range.
  """
  low = int(pathlib.Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
  ports = []
  for port in random.sample(range(10000, max(low, 10100)), 100):
    try:
      with socket.socket() as s:
        s.bind(("127.0.0.1", port))
    except OSError:
      continue
    ports.append(port)
    if len(ports) == count:
      return ports
  raise RuntimeError(f"found {len(ports)} free ports below {low}, not {count}")


# Sets the locked-memory limit, then becomes the trainer. Not preexec_fn, which may
# deadlock in a test process that has threads.
_LIMIT_THEN_RUN = ("import os, resource, sys; n = int(sys.argv[1]); "
                   "resource.setrlimit(resource.RLIMIT_MEMLOCK, (n, n)); "
                   "os.execv(sys.executable, [sys.executable, *sys.argv[2:]])")


def _command(log, *flags, locked_memory=None):
  """The trainer's command line; with `locked_memory`, in bytes, it may lock no more."""
  command = [sys.executable, "-m", "jax_titan.trainer.train", *FLAGS, f"--log_file={log}", *flags]
  if locked_memory is not None:
    command = [sys.executable, "-c", _LIMIT_THEN_RUN, str(locked_memory), *command[1:]]
  return command


def _launch(tmp_path, name, *flags, processes=2, transfer=False, locked_memory=None):
  """Runs the trainer as `processes` processes on this host; their results.

  `locked_memory`, in bytes, limits the memory each process may lock.
  """
  ports = _free_ports(1 + processes)
  running = []
  for i in range(processes):
    extra = [f"--num_processes={processes}", f"--process_id={i}",
             f"--coordinator_address=127.0.0.1:{ports[0]}"]
    if transfer:
      extra.append(f"--transfer_address=127.0.0.1:{ports[1 + i]}")
    running.append(subprocess.Popen(
        _command(tmp_path / f"{name}.p{i}.jsonl", *flags, *extra, locked_memory=locked_memory),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=REPO,
        # os.environ, not the process environment: see conftest's ROCPROFILER note.
        env=dict(os.environ)))
  out = []
  for p in running:
    try:
      text, _ = p.communicate(timeout=600)
    except subprocess.TimeoutExpired:
      for q in running:
        q.kill()
      raise
    out.append((p.returncode, text))
  return out


def _single(tmp_path, name, *flags):
  log = tmp_path / f"{name}.jsonl"
  result = subprocess.run(_command(log, *flags), capture_output=True, text=True, check=False,
                          cwd=REPO, env=dict(os.environ))
  assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
  return log


def _losses(log):
  rows = records.read(log)
  return ({r["step"]: r["loss"] for r in records.steps(rows)},
          {e["step"]: e["loss"] for e in records.events(rows, "eval")})


def _assert_ok(results):
  failed = [f"process {i} exited with {code}:\n{text[-3000:]}"
            for i, (code, text) in enumerate(results) if code != 0]
  assert not failed, "\n\n".join(failed)


def _assert_same(log, reference):
  steps, evals = _losses(log)
  ref_steps, ref_evals = _losses(reference)
  assert sorted(steps) == sorted(ref_steps)
  np.testing.assert_allclose([steps[k] for k in sorted(steps)],
                             [ref_steps[k] for k in sorted(steps)], rtol=1e-6)
  np.testing.assert_allclose([evals[k] for k in sorted(evals)],
                             [ref_evals[k] for k in sorted(evals)], rtol=1e-6)


def test_fsdp_over_two_processes_trains_as_one_and_resumes_in_one(tmp_path):
  reference = _single(tmp_path, "one")
  _assert_ok(_launch(tmp_path, "two", "--checkpoint_every=2",
                     f"--checkpoint_dir={tmp_path / 'ckpt'}"))
  for i in range(2):
    _assert_same(tmp_path / f"two.p{i}.jsonl", reference)
  # Step 2 of the two processes' checkpoint, resumed by one process.
  (tmp_path / "resume").mkdir()
  shutil.copytree(tmp_path / "ckpt" / "2", tmp_path / "resume" / "2")
  resumed = _single(tmp_path, "resumed", f"--checkpoint_dir={tmp_path / 'resume'}",
                    "--checkpoint_every=2")
  steps, _ = _losses(resumed)
  ref_steps, _ = _losses(reference)
  assert sorted(steps) == [2, 3]
  np.testing.assert_allclose([steps[2], steps[3]], [ref_steps[2], ref_steps[3]], rtol=1e-6)


@pytest.mark.skipif(LOCKED_MEMORY != resource.RLIM_INFINITY,
                    reason="locked memory is limited (ulimit -l), which the trainer refuses")
def test_pipeline_with_a_stage_in_each_process_trains_as_one(tmp_path):
  reference = _single(tmp_path, "one", "--pipeline_parallel=2")
  _assert_ok(_launch(tmp_path, "two", "--pipeline_parallel=2", transfer=True))
  for i in range(2):
    _assert_same(tmp_path / f"two.p{i}.jsonl", reference)


@pytest.mark.parametrize("flags, transfer, message", [
    ([], False, "give every process --transfer_address"),
    (["--checkpoint_dir=CKPT"], True, "--checkpoint_dir in a multi-process pipeline"),
])
def test_multi_process_pipeline_refuses(tmp_path, flags, transfer, message):
  flags = [f.replace("CKPT", str(tmp_path / "ckpt")) for f in flags]
  for code, text in _launch(tmp_path, "two", "--pipeline_parallel=2", *flags, transfer=transfer):
    assert code != 0
    assert message in text


def test_cpu_pipeline_over_processes_refuses_limited_locked_memory(tmp_path):
  limit = 65536 if LOCKED_MEMORY == resource.RLIM_INFINITY else min(65536, LOCKED_MEMORY)
  for code, text in _launch(tmp_path, "two", "--pipeline_parallel=2", transfer=True,
                            locked_memory=limit):
    assert code != 0
    assert "needs unlimited locked memory" in text


@pytest.mark.parametrize("flags, message", [
    (["--num_processes=2"], "needs --coordinator_address"),
    (["--num_processes=2", "--process_id=2", "--coordinator_address=h:1"], "is not in 0..1"),
    (["--platform=cpu", "--num_processes=3", "--coordinator_address=h:1"], "does not divide"),
])
def test_process_flags_are_checked(capsys, flags, message):
  with pytest.raises(SystemExit):
    train.parse_args(flags)
  assert message in capsys.readouterr().err
