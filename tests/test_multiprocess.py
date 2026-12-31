"""Two JAX processes run as one run: on CPU, the trainer without a pipeline (N), as a pipeline
with each stage on a process of its own (B) and with each stage on both (C), each against a run
of one process, resumed in fresh processes from the checkpoints of either layout, also in another
layout or with one process; a step across the stage boundary checked lane by lane, and the step
status read on every process. On GPUs, the same with one GPU per process."""

import collections
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

import processes
from jax_titan.observability import records
from jax_titan.runtime import placement

REPO = pathlib.Path(__file__).resolve().parents[1]
FLAGS = [
    "--model=llama3-test", "--data=synthetic", "--seq_len=64", "--microbatches=4",
    "--microbatch_size=4", "--steps=4", "--warmup_steps=2", "--dtype=float32",
    "--model_overrides=" + json.dumps({"vocab_size": 1024}), "--power_sample_s=0",
    "--checkpoint_every=2",
]
CPU = ["--platform=cpu"]
B = ["--pipeline_parallel=2", "--data_parallel=4"]
C = [*B, "--stage_devices=0:0,0:1,1:0,1:1/0:2,0:3,1:2,1:3"]
N = ["--num_stages=2", "--data_parallel=8"]
CHECK = "import sys; sys.path.insert(0, 'tests'); import process_checks; process_checks.main()"


def _losses(log) -> dict[int, float]:
  return {r["step"]: r["loss"] for r in records.steps(records.read(log))}


def _one(tmp_path, name, *flags) -> dict[int, float]:
  """The losses of a run of one process, which checkpoints into tmp_path/name."""
  log = tmp_path / f"{name}.jsonl"
  result = subprocess.run(
      [sys.executable, "-m", "jax_titan.trainer.train", *FLAGS, *flags,
       f"--checkpoint_dir={tmp_path / name}", f"--log_file={log}"],
      capture_output=True, text=True, check=False, cwd=REPO, env=processes.env())
  assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
  return _losses(log)


def _two(tmp_path, name, *flags) -> tuple[dict[int, float], list[str]]:
  """The losses of a run of two processes, which checkpoints into tmp_path/name,
  as process 0 logs them; and both processes' output."""
  def flags_of(i):
    return [*FLAGS, *flags, f"--checkpoint_dir={tmp_path / name}",
            f"--log_file={tmp_path / name}.p{i}.jsonl"]

  results = processes.trainer(2, flags_of, REPO)
  for r in results:
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
  both = [_losses(tmp_path / f"{name}.p{i}.jsonl") for i in range(2)]
  assert both[0] == both[1]
  return both[0], [r.stdout for r in results]


def _copy_step(src: pathlib.Path, dst: pathlib.Path, step: int = 2) -> None:
  """Step `step` of the checkpoints in `src`, with its stages', alone in `dst`."""
  dst.mkdir()
  shutil.copytree(src / str(step), dst / str(step))
  for stage in sorted(src.glob("stages/*")):
    shutil.copytree(stage / str(step), dst / "stages" / stage.name / str(step))


def test_stage_devices_name_each_device_by_its_process():
  device = collections.namedtuple("Device", "id process_index")
  # JAX numbers the devices of process 1 from 2048 on CPU; --stage_devices never reads the ids.
  devices = [device(i, 0) for i in range(4)] + [device(2048 + i, 1) for i in range(4)]
  assert placement.order(devices, "", 2) == devices
  ordered = placement.order(devices, "0:0,0:1,1:0,1:1/0:2,0:3,1:2,1:3", 2)
  assert [d.id for d in ordered] == [0, 1, 2048, 2049, 2, 3, 2050, 2051]
  for spec, message in [
      ("0:0,0:1,0:2,0:3/1:0,1:1,1:2,1:3/0:0", "names 3 device meshes"),
      ("0:0,0:1,0:2/0:3,1:0,1:1,1:2,1:3", "every device mesh has 4"),
      ("0:0,0:1,0:2,0:4/1:0,1:1,1:2,1:3", "'0:4' is no process:index"),
      ("0:0,0:1,0:2,2:0/1:0,1:1,1:2,1:3", "'2:0' is no process:index"),
      ("0:0,0:1,0:2,0:0/1:0,1:1,1:2,1:3", "names a device twice"),
  ]:
    with pytest.raises(ValueError, match=message):
      placement.order(devices, spec, 2)


def test_the_processes_agree_on_the_flags(tmp_path):
  def flags_of(i):
    return [*CPU, *FLAGS, f"--steps={4 + i}", f"--log_file={tmp_path}/run.p{i}.jsonl"]

  for r in processes.trainer(2, flags_of, REPO):
    assert r.returncode != 0 and "the processes disagree about the flags" in r.stderr
    assert "'steps': 4" in r.stderr and "'steps': 5" in r.stderr


def test_without_a_pipeline_as_one_process(tmp_path):
  one = _one(tmp_path, "one", *CPU, "--data_parallel=8")
  two, outs = _two(tmp_path, "two", *CPU, "--data_parallel=8")
  # The processes sum the gradients over Gloo, in another order than one process.
  np.testing.assert_allclose([two[s] for s in range(4)], [one[s] for s in range(4)], rtol=1e-6)
  assert all("DP 8 over 8 devices, no pipeline" in out for out in outs)
  log = records.read(tmp_path / "two.p1.jsonl")
  (start,), (layout,) = records.events(log, "start"), records.events(log, "layout")
  assert (start["process_index"], start["process_count"], len(start["local_devices"])) == (1, 2, 4)
  assert start["clocks"]["wall_spread_ns"] >= 0
  assert layout["mesh_processes"] == [[0, 0, 0, 0, 1, 1, 1, 1]]
  assert (tmp_path / "two" / "2" / "state").is_dir()


@pytest.mark.parametrize("name, flags, mesh_processes, state", [
    ("B", B, [[0, 0, 0, 0], [1, 1, 1, 1]], "stages"),
    ("C", C, [[0, 0, 1, 1], [0, 0, 1, 1]], "state"),
])
def test_a_pipeline_as_one_process(tmp_path, name, flags, mesh_processes, state):
  one = _one(tmp_path, "one", *CPU, *B)
  two, _ = _two(tmp_path, name, *CPU, *flags)
  assert two == one
  (layout,) = records.events(records.read(tmp_path / f"{name}.p0.jsonl"), "layout")
  assert layout["mesh_processes"] == mesh_processes
  step = tmp_path / name / "2"
  if state == "stages":
    # Each stage lies in one process, which writes it alone.
    assert not (step / "state").exists()
    assert json.loads((step / "meta" / "metadata").read_text())["stage_processes"] == [[0], [1]]
    assert all((tmp_path / name / "stages" / str(i) / "2" / "state").is_dir() for i in (0, 1))
  else:
    assert (step / "state").is_dir() and not (tmp_path / name / "stages").exists()


def test_checkpoints_resume_in_fresh_processes_and_other_layouts(tmp_path):
  one = _one(tmp_path, "one", *CPU, *B)
  _two(tmp_path, "B", *CPU, *B)
  _two(tmp_path, "C", *CPU, *C)
  for name, source, run, flags in [
      ("B_B", "B", _two, B), ("B_one", "B", _one, B), ("B_N", "B", _two, N),
      ("one_B", "one", _two, B), ("C_B", "C", _two, B),
  ]:
    _copy_step(tmp_path / source, tmp_path / name)
    got = run(tmp_path, name, *CPU, *flags)
    resumed = got[0] if run is _two else got
    assert sorted(resumed) == [2, 3], name
    if flags is N:
      # Without the pipeline the gradients are summed in another order.
      np.testing.assert_allclose([resumed[s] for s in (2, 3)], [one[s] for s in (2, 3)],
                                 rtol=1e-6, err_msg=name)
    else:
      assert all(resumed[s] == one[s] for s in (2, 3)), (name, resumed, one)


def test_a_step_cut_off_in_one_stage_is_not_resumed_from(tmp_path):
  one = _one(tmp_path, "one", *CPU, *B)
  _two(tmp_path, "B", *CPU, *B)
  # Step 4 with stage 1 unwritten, as when its process died during the save.
  _copy_step(tmp_path / "B", tmp_path / "cut")
  shutil.copytree(tmp_path / "B" / "4", tmp_path / "cut" / "4")
  shutil.copytree(tmp_path / "B" / "stages" / "0" / "4", tmp_path / "cut" / "stages" / "0" / "4")
  resumed, outs = _two(tmp_path, "cut", *CPU, *B)
  assert all("restored step 2" in out for out in outs)
  assert resumed == {s: one[s] for s in (2, 3)}
  assert all((tmp_path / "cut" / "stages" / str(i) / "4" / "state").is_dir() for i in (0, 1))


def _check(name: str, layout: str) -> list[dict]:
  port = processes.free_port()
  results = processes.run(
      [[sys.executable, "-c", CHECK, name, layout, str(i), str(port), str(processes.free_port())]
       for i in range(2)], REPO, timeout_s=300)
  found = []
  for r in results:
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    found.append(json.loads([line for line in r.stdout.splitlines() if line.startswith("{")][-1]))
  return sorted(found, key=lambda f: f["process"])


@pytest.mark.parametrize("layout", ["B", "C"])
def test_the_stage_boundary_lane_by_lane(layout):
  p0, p1 = _check("stage_boundary", layout)
  # Two processes: the updated parameters, the loss, the gradients and y = 3 * 2 * x as the
  # second device mesh's lanes hold it. A swap of lanes 0 and 1 would give a loss of 436.5.
  for p in (p0, p1):
    for key in ("a", "grad_a", "b", "grad_b", "loss"):
      assert len({v for _, v in p[key]}) <= 1, (key, p[key])
  held = {key: {v for p in (p0, p1) for _, v in p[key]} for key in ("a", "b", "loss")}
  assert held == {"a": {2 - 450 / 128}, "b": {3 - 300 / 128}, "loss": {450.0}}
  assert {v for p in (p0, p1) for _, v in p["grad_a"]} == {450.0}
  assert {v for p in (p0, p1) for _, v in p["grad_b"]} == {300.0}
  assert sorted(map(tuple, p0["y"] + p1["y"])) == [(0, 6.0), (1, 12.0), (2, 18.0), (3, 24.0)]
  if layout == "B":
    # The first device mesh is process 0's, the second process 1's.
    assert (p0["b"], p0["loss"], p0["y"], p1["a"]) == ([], [], [], [])


@pytest.mark.parametrize("layout, copies, readable", [("B", (0, 1), ("non-addressable", "read")),
                                                      ("C", (2, 2), ("read", "read")),
                                                      ("N", (4, 4), ("read", "read"))])
def test_the_step_status_on_every_process(layout, copies, readable):
  p0, p1 = _check("status", layout)
  # The ownership the RFC's probe checks: a process with no replica cannot read a scalar.
  assert (p0["local_copies"] > 0, p1["local_copies"] > 0) == tuple(c > 0 for c in copies)
  assert (p0["float"], p1["float"]) == readable
  for p in (p0, p1):
    assert p["values"] == [2.5, 0.75] and p["nan"] == ["nan", "0.75"]
  if layout == "B":
    # Process 1 holds the scalars and sends its step; process 0 finds another.
    assert "do not read the same step" in p0["other_step"] and p1["other_step"] == "read"
  else:
    assert p0["other_step"] == p1["other_step"] == "read"


@pytest.mark.gpu(2)
@pytest.mark.parametrize("name, flags", [("pipeline", ["--pipeline_parallel=2"]),
                                         ("no_pipeline", ["--data_parallel=2"])])
def test_one_gpu_per_process(tmp_path, name, flags):
  """Each process drives one GPU: the ROCm plugin makes the copies between them."""
  def flags_of(i):
    return [*FLAGS, *flags, f"--local_device_ids={i}", f"--checkpoint_dir={tmp_path / name}",
            f"--log_file={tmp_path / name}.p{i}.jsonl"]

  results = processes.trainer(2, flags_of, REPO, transfers=False)
  for r in results:
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
  both = [_losses(tmp_path / f"{name}.p{i}.jsonl") for i in range(2)]
  assert both[0] == both[1] and sorted(both[0]) == [0, 1, 2, 3]
  assert all(np.isfinite(v) for v in both[0].values())
  _copy_step(tmp_path / name, tmp_path / f"{name}_resumed")
  for r in processes.trainer(2, lambda i: [*flags_of(i)[:-2],
                                           f"--checkpoint_dir={tmp_path / name}_resumed",
                                           f"--log_file={tmp_path / name}_resumed.p{i}.jsonl"],
                             REPO, transfers=False):
    assert r.returncode == 0 and "restored step 2" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
