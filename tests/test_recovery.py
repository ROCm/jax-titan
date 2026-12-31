"""The driver (jax_titan.runtime.driver) runs two trainer processes on CPU as a pipeline with each
stage on a process of its own: a run without a fault, and recovery drills that kill a process
after a state it reported ready, at an update and while a checkpoint is written. Each drill
restarts from the committed checkpoint and ends with the losses of the run without a fault. The
first drill also runs with each process under SeleneRT's agent, which also stops a process that
misses its deadline. On GPUs, the first drill with one GPU per process, directly and under
agents."""

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import agent_binary
import processes
from jax_titan.observability import ettr
from jax_titan.observability import records
from jax_titan.runtime import commits

REPO = pathlib.Path(__file__).resolve().parents[1]
FLAGS = [
    "--model=llama3-test", "--data=synthetic", "--seq_len=64", "--microbatches=4",
    "--microbatch_size=4", "--steps=8", "--warmup_steps=2", "--dtype=float32",
    "--model_overrides=" + json.dumps({"vocab_size": 1024}), "--power_sample_s=0",
    "--checkpoint_every=2", "--pipeline_parallel=2", "--heartbeat_timeout_s=30",
    "--shutdown_timeout_s=30",
]
CPU = ["--transfers", "--", "--platform=cpu", "--data_parallel=4", *FLAGS]


def _drive(run_dir: pathlib.Path, *flags: str, code: int = 0) -> dict:
  """Runs the driver, which must exit with `code`; returns its summary, its
  decisions, the records it received and each attempt's losses."""
  result = subprocess.run(
      [sys.executable, "-m", "jax_titan.runtime.driver", f"--run_dir={run_dir}",
       "--num_processes=2", "--grace_s=2", "--deadline_startup_s=300", "--deadline_step_s=120",
       *flags],
      capture_output=True, text=True, check=False, cwd=REPO, env=processes.env(), timeout=900)
  outs = "\n".join(p.read_text()[-3000:] for p in sorted(run_dir.glob("attempts/*/process*.out")))
  assert result.returncode == code, result.stdout[-2000:] + result.stderr[-3000:] + outs
  driver = run_dir / "driver"
  decisions = [json.loads(line) for line in (driver / "decisions.jsonl").read_text().splitlines()]
  received = [json.loads(line) for line in (driver / "events.jsonl").read_text().splitlines()]
  losses = []
  for log in ("train.jsonl", "train.p1.jsonl"):
    if (run_dir / "trainer" / log).exists():
      attempts = records.attempts(records.read(run_dir / "trainer" / log))
      losses.append([{r["step"]: r["loss"] for r in records.steps(a)} for a in attempts])
  assert all(attempt == losses[0] for attempt in losses)
  summary = json.loads((driver / "summary.json").read_text())
  return {"summary": summary, "decisions": decisions, "received": received,
          "losses": losses[0] if losses else []}


def _published(decisions) -> list[tuple[int, int]]:
  return [(d["attempt"], d["step"]) for d in decisions if d["decision"] == "publish"]


@pytest.fixture(scope="module")
def agent(tmp_path_factory) -> str:
  return agent_binary.path(tmp_path_factory.mktemp("agent"))


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
  run_dir = tmp_path_factory.mktemp("clean")
  return run_dir, _drive(run_dir, *CPU)


def test_a_run_without_a_fault(clean):
  run_dir, run = clean
  assert run["summary"]["outcome"] == "complete" and run["summary"]["attempts"] == 1
  assert run["summary"]["recoveries"] == []
  assert _published(run["decisions"]) == [(1, 2), (1, 4), (1, 6), (1, 8)]
  assert sorted(run["losses"][0]) == list(range(8))
  # The driver keeps the latest two complete checkpoints of the attempt.
  directory = run_dir / "attempts" / "1" / "checkpoints"
  assert commits.complete_steps(directory) == [6, 8]
  assert commits.read(run_dir) == run["summary"]["committed"]
  assert commits.read(run_dir)["step"] == 8


def _check_drill(clean_run, run, restored):
  losses = clean_run["losses"][0]
  first, second = run["losses"]
  assert all(first[s] == losses[s] for s in first)
  assert second == {s: losses[s] for s in range(restored, 8)}
  assert run["summary"]["outcome"] == "complete" and run["summary"]["attempts"] == 2
  assert run["summary"]["committed"]["attempt"] == 2 and run["summary"]["committed"]["step"] == 8
  fenced = [d for d in run["decisions"] if d["decision"] == "fenced"]
  assert [d["empty"] for d in fenced] == [True]


def test_a_process_lost_after_a_ready_state_resumes_from_the_committed_step(tmp_path, clean):
  run = _drive(tmp_path, "--inject=after_ready:1:5", *CPU)
  _check_drill(clean[1], run, restored=4)
  (recovery,) = run["summary"]["recoveries"]
  assert (recovery["held"], recovery["checked"], recovery["restored"]) == (5, 5, 4)
  assert (recovery["replayed"], recovery["redone"]) == (1, 1)
  assert recovery["why"] == "process 1 exited with -9 (no end record)"
  assert recovery["update_gap_s"] > 0 and recovery["fault_to_new_commit_s"] > 0
  assert _published(run["decisions"]) == [(1, 2), (1, 4), (2, 6), (2, 8)]
  # The first attempt's checkpoints go once the second has published its own.
  deletes = [d["checkpoints"] for d in run["decisions"] if d["decision"] == "delete"]
  assert deletes == [[[1, 2], [1, 4]]]
  assert commits.steps(tmp_path / "attempts" / "1" / "checkpoints") == []
  measured = ettr.measure(str(tmp_path / "trainer"), skip=1)
  assert (measured["attempts"], measured["committed_steps"], measured["lost_steps"]) == (2, 8, 1)


def test_a_process_lost_at_an_update_resumes_from_the_committed_step(tmp_path, clean):
  run = _drive(tmp_path, "--inject=at_step:1:3", *CPU)
  _check_drill(clean[1], run, restored=2)
  (recovery,) = run["summary"]["recoveries"]
  # Update 3 was checked on every process, but no process had reported its state ready.
  assert (recovery["held"], recovery["restored"], recovery["replayed"]) == (2, 2, 0)
  assert recovery["checked"] >= 2 and recovery["redone"] == recovery["checked"] - 2
  assert _published(run["decisions"]) == [(1, 2), (2, 4), (2, 6), (2, 8)]


def test_a_process_lost_while_saving_is_never_restored_from_that_step(tmp_path, clean):
  run = _drive(tmp_path, "--inject=while_saving:0:4", *CPU)
  (recovery,) = run["summary"]["recoveries"]
  # The checkpoint of step 4 is published only if it was complete before the fault.
  restored = recovery["restored"]
  assert restored in (2, 4)
  assert _published(run["decisions"]) == [(1, 2), (1 if restored == 4 else 2, 4), (2, 6), (2, 8)]
  _check_drill(clean[1], run, restored=restored)


def test_the_drill_under_agents(tmp_path, clean, agent):
  run = _drive(tmp_path, f"--agent={agent}", "--inject=after_ready:1:5", *CPU)
  _check_drill(clean[1], run, restored=4)
  (recovery,) = run["summary"]["recoveries"]
  assert (recovery["held"], recovery["restored"], recovery["replayed"]) == (5, 4, 1)
  supervised = {(r["attempt"], r["rank"]) for r in run["received"] if r["kind"] == "supervising"}
  exits = {(r["attempt"], r["rank"]): r["payload"] for r in run["received"]
           if r["kind"] == "exited"}
  assert supervised == set(exits) == {(1, 0), (1, 1), (2, 0), (2, 1)}
  # The drill killed process 1's trainer; the driver stopped process 0's through its agent.
  assert exits[(1, 1)]["signal"] == 9 and exits[(1, 0)]["terminated"]
  assert exits[(2, 0)]["code"] == exits[(2, 1)]["code"] == 0
  assert all(e["empty"] for e in exits.values())


def test_an_agent_stops_a_process_that_misses_its_deadline(tmp_path, agent):
  run = _drive(tmp_path, f"--agent={agent}", "--deadline_startup_s=1", "--max_restarts=0", *CPU,
               code=1)
  assert run["summary"]["outcome"] == "failed"
  (fault,) = [d for d in run["decisions"] if d["decision"] == "fault"]
  assert fault["source"] == "agent"
  assert "deadline: process" in fault["why"] and "made no update within 1000 ms" in fault["why"]
  assert [d["empty"] for d in run["decisions"] if d["decision"] == "fenced"] == [True]


@pytest.mark.gpu(2)
@pytest.mark.parametrize("under", ["direct", "agent"])
def test_a_lost_gpu_process_resumes_from_the_committed_step(tmp_path, agent, under):
  """Each process drives one GPU, and the ROCm plugin makes the copies between them."""
  run_dir = tmp_path / "drill"
  arm = [f"--agent={agent}"] if under == "agent" else []
  run = _drive(run_dir, *arm, "--local_device_ids=0/1", "--inject=after_ready:1:5", "--", *FLAGS)
  (recovery,) = run["summary"]["recoveries"]
  assert (recovery["held"], recovery["restored"], recovery["replayed"]) == (5, 4, 1)
  first, second = run["losses"]
  assert sorted(first) == [0, 1, 2, 3, 4] and sorted(second) == [4, 5, 6, 7]
  # Without a fault, as one attempt. XLA's GPU kernels differ between runs in the last bit, also
  # before the fault, so the losses agree within rounding rather than exactly.
  clean_run = _drive(tmp_path / "clean", "--local_device_ids=0/1", "--", *FLAGS)
  losses = clean_run["losses"][0]
  for attempt in (first, second):
    np.testing.assert_allclose([attempt[s] for s in sorted(attempt)],
                               [losses[s] for s in sorted(attempt)], rtol=1e-6)
