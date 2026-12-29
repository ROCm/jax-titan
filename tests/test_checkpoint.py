"""Resuming from an Orbax checkpoint continues training exactly, with other degrees and with
or without a pipeline over the same stages, and an older checkpoint converts once."""

import dataclasses
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import jax
import numpy as np
import orbax.checkpoint as ocp

from jax_titan.models import llama
from jax_titan.observability import records
from jax_titan.trainer import checkpoint

REPO = pathlib.Path(__file__).resolve().parents[1]
FLAGS = [
    "--platform=cpu", "--model=llama3-test", "--data=synthetic", "--seq_len=64",
    "--microbatches=4", "--microbatch_size=4", "--steps=6", "--warmup_steps=2",
    "--checkpoint_every=3",
]
DP = ["--data_parallel=8"]
# A small vocabulary, and float32 for runs that resume in another layout.
VOCAB = 1024
SMALL = ["--model_overrides=" + json.dumps({"vocab_size": VOCAB}), "--dtype=float32"]
CONFIG = dataclasses.replace(llama.CONFIGS["llama3-test"], vocab_size=VOCAB)


def _run(ckpt_dir, log, *flags):
  return subprocess.run(
      [sys.executable, "-m", "jax_titan.trainer.train", *FLAGS,
       f"--checkpoint_dir={ckpt_dir}", f"--log_file={log}", *flags],
      # os.environ, not the process environment: see conftest's ROCPROFILER note.
      capture_output=True, text=True, check=False, cwd=REPO, env=dict(os.environ),
  )


def _train(ckpt_dir, log, *flags):
  result = _run(ckpt_dir, log, *flags)
  assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
  return {r["step"]: r["loss"] for r in records.steps(records.read(log))}, result.stdout


def _resume(tmp_path, name, *flags):
  """The losses of a run that resumes with `flags` from the checkpoint of `full` after step 3."""
  (tmp_path / name).mkdir()
  shutil.copytree(tmp_path / "full" / "3", tmp_path / name / "3")
  resumed, out = _train(tmp_path / name, tmp_path / f"{name}.jsonl", *flags)
  assert "restored step 3" in out
  assert sorted(resumed) == [3, 4, 5]
  return resumed


def _resume_from_step_3(tmp_path, name, *flags):
  full, _ = _train(tmp_path / "full", tmp_path / "full.jsonl", *DP)
  return full, _resume(tmp_path, name, *flags)


def test_resume_is_exact(tmp_path):
  full, resumed = _resume_from_step_3(tmp_path, "resumed", *DP)
  for step in (3, 4, 5):
    assert resumed[step] == full[step], (step, resumed[step], full[step])


def test_resume_after_a_synthetic_warmup_is_exact(tmp_path):
  full, resumed = _resume_from_step_3(tmp_path, "warm", *DP, "--synthetic_warmup=2")
  for step in (3, 4, 5):
    assert resumed[step] == full[step], (step, resumed[step], full[step])


def test_fp8_delayed_resume_is_exact(tmp_path):
  flags = (*DP, "--quantization=fp8_delayed")
  full, _ = _train(tmp_path / "full", tmp_path / "full.jsonl", *flags)
  assert (tmp_path / "full" / "3" / "delayed_state").is_dir()
  # A state that did not resume would scale steps 3 to 5 otherwise.
  for name, extra in (("resumed", ()), ("warm", ("--synthetic_warmup=2",))):
    resumed = _resume(tmp_path, name, *flags, *extra)
    for step in (3, 4, 5):
      assert resumed[step] == full[step], (name, step, resumed[step], full[step])


def test_restore_into_fsdp(tmp_path):
  full, resumed = _resume_from_step_3(tmp_path, "fsdp")
  # FSDP sums the gradients in another order than data parallelism, and how a float32 sum
  # rounds depends on the CPU: on some machines the two runs' losses come 1e-5 apart.
  for step in (3, 4, 5):
    np.testing.assert_allclose(resumed[step], full[step], rtol=5e-5)


def test_a_run_resumes_with_the_configuration_it_was_written_with(tmp_path):
  full, _ = _train(tmp_path / "full", tmp_path / "full.jsonl", *DP)
  (layout,) = records.events(records.read(tmp_path / "full.jsonl"), "layout")
  assert layout["config"]["num_layers"] == 4
  # Another configuration of the same shapes is refused, with the field that differs.
  for name in ("other", "old"):
    (tmp_path / name).mkdir()
    shutil.copytree(tmp_path / "full" / "3", tmp_path / name / "3")
  # Without its arrays, a checkpoint fails in Orbax as soon as anything is restored from it.
  shutil.rmtree(tmp_path / "other" / "3" / "state")
  refused = _run(tmp_path / "other", tmp_path / "other.jsonl", *DP,
                 "--model_overrides=" + json.dumps({"norm_eps": 1e-6}))
  assert refused.returncode != 0 and "another configuration" in refused.stderr
  assert "norm_eps (1e-05, now 1e-06)" in refused.stderr
  # A checkpoint written before configurations were recorded holds none, and resumes.
  meta = tmp_path / "old" / "3" / "meta" / "metadata"
  saved = json.loads(meta.read_text())
  assert saved.pop("config") == layout["config"]
  meta.write_text(json.dumps(saved))
  resumed, out = _train(tmp_path / "old", tmp_path / "old.jsonl", *DP)
  assert "restored step 3" in out
  for step in (3, 4, 5):
    assert resumed[step] == full[step], (step, resumed[step], full[step])


def test_a_pipeline_resumes_without_a_pipeline_and_with_other_degrees(tmp_path):
  full, _ = _train(tmp_path / "full", tmp_path / "full.jsonl", *SMALL, "--pipeline_parallel=2")
  meta = json.loads((tmp_path / "full" / "3" / "meta" / "metadata").read_text())
  assert meta["stages"] == checkpoint.stage_sizes(llama.Model(CONFIG, num_stages=2).abstract())
  for name, flags in {
      "stages": ["--num_stages=2"],
      "stages_dp": ["--num_stages=2", "--data_parallel=8"],
      "pipeline_tp": ["--pipeline_parallel=2", "--tensor_parallel=2"],
  }.items():
    resumed = _resume(tmp_path, name, *SMALL, *flags)
    np.testing.assert_allclose([resumed[s] for s in (3, 4, 5)], [full[s] for s in (3, 4, 5)],
                               rtol=1e-5, err_msg=name)


def test_another_cut_is_refused_before_anything_is_restored(tmp_path):
  _train(tmp_path / "full", tmp_path / "full.jsonl", *SMALL, "--num_stages=2")
  (tmp_path / "cut").mkdir()
  shutil.copytree(tmp_path / "full" / "3", tmp_path / "cut" / "3")
  # Without its arrays, a checkpoint fails in Orbax as soon as anything is restored from it.
  shutil.rmtree(tmp_path / "cut" / "3" / "state")

  def sizes(num_stages, layers=None):
    model = llama.Model(CONFIG, num_stages=num_stages, layers=layers)
    return checkpoint.stage_sizes(model.abstract())

  for flags, stages in (([], sizes(1)), (["--num_stages=4"], sizes(4)),
                        (["--num_stages=2", "--stage_layers=3,1"], sizes(2, (3, 1))),
                        (["--pipeline_parallel=2", "--stage_layers=1,3"], sizes(2, (1, 3)))):
    refused = _run(tmp_path / "cut", tmp_path / "cut.jsonl", *SMALL, *flags)
    assert refused.returncode != 0, flags
    message = (f"the checkpoint holds llama3-test in stages of {sizes(2)} parameters, not "
               f"llama3-test in stages of {stages}: resume with the same --num_stages and "
               "--stage_layers")
    assert message in refused.stderr, (flags, refused.stderr[-2000:])


def _convert(*argv):
  result = subprocess.run(
      [sys.executable, "-m", "jax_titan.trainer.convert_checkpoint", *map(str, argv)],
      capture_output=True, text=True, check=False, cwd=REPO, env=dict(os.environ))
  return result


def _refused_unconverted(ckpt_dir, log, *flags):
  refused = _run(ckpt_dir, log, *flags)
  assert refused.returncode != 0
  assert re.search(r"written before checkpoints recorded the stages of the model: convert it "
                   r"once with python -m jax_titan\.trainer\.convert_checkpoint", refused.stderr)


def test_converts_a_checkpoint_of_one_tree_per_stage_in_place(tmp_path):
  flags = [*SMALL, "--pipeline_parallel=2"]
  full, _ = _train(tmp_path / "full", tmp_path / "full.jsonl", *flags)
  # As main's trainer wrote a pipeline's checkpoint: no stages, and the structure of the run.
  (tmp_path / "old").mkdir()
  shutil.copytree(tmp_path / "full" / "3", tmp_path / "old" / "3")
  record = tmp_path / "old" / "3" / "meta" / "metadata"
  meta = json.loads(record.read_text())
  stages, _ = meta.pop("stages"), meta.pop("config")
  record.write_text(json.dumps(meta | {"structure": "mpmd:2"}))
  _refused_unconverted(tmp_path / "old", tmp_path / "refused.jsonl", *flags)
  # A checkpoint does not hold frozen parameters, and a seed gives others than it did.
  record.write_text(json.dumps(meta | {"structure": "mpmd:2", "frozen_from": "seed 0"}))
  refused = _convert(tmp_path / "old")
  assert refused.returncode != 0
  assert "took its frozen parameters from seed 0" in refused.stderr
  record.write_text(json.dumps(meta | {"structure": "mpmd:2"}))

  converted = _convert(tmp_path / "old")
  assert converted.returncode == 0, converted.stdout[-2000:] + converted.stderr[-4000:]
  assert "step 3: 2 stages, record rewritten in place" in converted.stdout
  assert json.loads(record.read_text()) == meta | {"stages": stages}
  again = _convert(tmp_path / "old")
  assert again.returncode == 0 and "step 3: already records its stages" in again.stdout

  resumed, out = _train(tmp_path / "old", tmp_path / "resumed.jsonl", *flags)
  assert "restored step 3" in out and sorted(resumed) == [3, 4, 5]
  for step in (3, 4, 5):
    assert resumed[step] == full[step], (step, resumed[step], full[step])


def test_converts_a_checkpoint_of_one_tree_for_the_whole_model_into_a_new_one(tmp_path):
  flags = [*SMALL, *DP]
  full, _ = _train(tmp_path / "full", tmp_path / "full.jsonl", *flags)
  # As main's trainer wrote a run without a pipeline: (params, opt_state), and no stages.
  state = tmp_path / "full" / "3" / "state"
  host = jax.sharding.make_single_device_sharding(jax.devices()[0])
  target = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=host),
                        ocp.StandardCheckpointer().metadata(state).item_metadata.tree)
  written = checkpoint.Checkpointer(str(tmp_path / "full"))
  ((params,), (opt_state,)), meta = written.restore(3, target)
  written.close()
  old = checkpoint.Checkpointer(str(tmp_path / "old"))
  old.save(3, (params, opt_state),
           {k: v for k, v in meta.items() if k not in ("stages", "config")}
           | {"structure": "spmd"}, force=True)
  old.close()
  _refused_unconverted(tmp_path / "old", tmp_path / "refused.jsonl", *flags)

  refused = _convert(tmp_path / "old")
  assert refused.returncode != 0
  assert "holds one tree for the whole model: give --out" in refused.stderr
  # A directory that exists is refused: the checkpoints in it would be removed.
  refused = _convert(tmp_path / "old", "--out", tmp_path / "full")
  assert refused.returncode != 0 and "exists: give a new directory" in refused.stderr
  assert (tmp_path / "full" / "3" / "state").exists()
  converted = _convert(tmp_path / "old", "--out", tmp_path / "new")
  assert converted.returncode == 0, converted.stdout[-2000:] + converted.stderr[-4000:]
  assert f"step 3: the whole model as one stage, written to {tmp_path / 'new'}" in converted.stdout
  record = json.loads((tmp_path / "new" / "3" / "meta" / "metadata").read_text())
  assert record["stages"] == meta["stages"] and "structure" not in record

  resumed, out = _train(tmp_path / "new", tmp_path / "resumed.jsonl", *flags)
  assert "restored step 3" in out and sorted(resumed) == [3, 4, 5]
  for step in (3, 4, 5):
    assert resumed[step] == full[step], (step, resumed[step], full[step])
