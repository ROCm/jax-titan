"""--quantization through the trainer: the region of each stage, what is
refused, and training and resuming across recipes (docs/design/quantization.md)."""

import math
import os
import pathlib
import subprocess
import sys

import jax
import optax
import pytest

from jax_titan import ops
from jax_titan.observability import records
from jax_titan.trainer import builders, train

REPO = pathlib.Path(__file__).resolve().parents[1]
LLAMA = ["--platform=cpu", "--model=llama3-test", "--data=synthetic", "--seq_len=64",
         "--microbatches=2", "--microbatch_size=8", "--steps=2", "--warmup_steps=1"]


@pytest.fixture(autouse=True)
def _clean():
  ops.reset_selections()
  ops.set_policy("")
  yield
  ops.set_policy("")


def _layout(*flags):
  args = train.parse_args([*LLAMA, *flags])
  ops.set_policy(args.ops)
  return builders.build(args, jax.devices(), lambda decays=None: optax.sgd(0.0))[0]


def _trace(*flags):
  """The layout and the selections of its traced training step, after the region check."""
  layout = _layout(*flags)
  ops.reset_selections()
  layout.step.lower(*layout.abstract_state, layout.input_spec, layout.target_spec)
  ops.check_region()
  return layout, ops.selections()


def test_each_stage_takes_its_region():
  _, chosen = _trace("--quantization=fp8", "--num_stages=2",
                     "--quantization_exclude=stage0.attn.o,stage1.mlp")
  recipes = {(s.stage, s.name): (s.provider, s.recipe) for s in chosen if s.name}
  quantized, bf16 = ("xla", "fp8"), ("native", None)
  assert recipes == {
      (0, "attn.q"): quantized, (0, "attn.k"): quantized, (0, "attn.v"): quantized,
      (0, "attn.o"): bf16, (0, "mlp"): quantized,
      (1, "attn.q"): quantized, (1, "attn.k"): quantized, (1, "attn.v"): quantized,
      (1, "attn.o"): quantized, (1, "mlp"): bf16}


def test_the_evaluation_step_takes_the_recipe():
  def evaluation(*flags):
    layout = _layout(*flags)
    return layout.eval_step.lower(
        layout.abstract_state[0], layout.input_spec, layout.target_spec).as_text()

  assert "f4E2M1FN" in evaluation("--quantization=mxfp4")
  assert "f4E2M1FN" not in evaluation()


def test_region_flags_need_a_recipe():
  with pytest.raises(ValueError, match="change the region of --quantization"):
    train.main([*LLAMA, "--quantization_exclude=attn.o"])


def test_a_recipe_takes_bfloat16():
  with pytest.raises(ValueError, match="--quantization=fp8 takes --dtype=bfloat16, not float32"):
    train.main([*LLAMA, "--quantization=fp8", "--dtype=float32"])


def test_tp_is_refused():
  with pytest.raises(NotImplementedError, match="--quantization has not run with TP"):
    _layout("--quantization=fp8", "--tensor_parallel=2")


def test_models_of_other_repositories_are_refused():
  with pytest.raises(NotImplementedError, match="runs its own linear layers"):
    _layout("--model=maxtext:llama2-7b", "--quantization=fp8")


def test_a_stage_the_run_does_not_have():
  with pytest.raises(ValueError, match=r"names stage 2, and the run has 2 stage\(s\)"):
    _layout("--quantization=fp8", "--num_stages=2", "--quantization_exclude=stage2")


def test_a_name_no_linear_layer_carries():
  with pytest.raises(ValueError, match="--quantization_include=lm_head names no linear layer; "
                     "the model's linear layers are attn.k, attn.o, attn.q, attn.v, mlp"):
    _trace("--quantization=fp8", "--quantization_include=lm_head")
  with pytest.raises(ValueError, match="stage1.attn.x names no linear layer of stage 1"):
    _trace("--quantization=fp8", "--num_stages=2", "--quantization_exclude=stage1.attn.x")


def test_a_region_without_a_linear_layer():
  with pytest.raises(ValueError, match="--quantization=fp8 reaches no linear layer"):
    _trace("--quantization=fp8", "--quantization_exclude=attn,mlp")


def test_a_linear_layer_the_recipe_cannot_run_on():
  # 16 sequences of 33 tokens: 528 rows, not a multiple of 32.
  with pytest.raises(ValueError, match="--quantization=mxfp8 cannot run on attn.q:\n  xla: 528 "
                     r"rows and a weight of \[256, 256\] are not all multiples of 32\n"
                     "Leave it in BF16 with --quantization_exclude=attn.q."):
    _trace("--quantization=mxfp8", "--seq_len=33")


def test_trains_and_resumes_across_recipes(tmp_path):
  def run(log, *flags):
    # os.environ, not the process environment: see conftest's ROCPROFILER note.
    result = subprocess.run(
        [sys.executable, "-m", "jax_titan.trainer.train", *LLAMA, "--data_parallel=8",
         f"--checkpoint_dir={tmp_path / 'ckpt'}", f"--log_file={log}", *flags],
        capture_output=True, text=True, check=False, cwd=REPO, env=dict(os.environ))
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    return result.stdout, records.read(log)

  run(tmp_path / "bf16.jsonl", "--steps=1")
  out, log = run(tmp_path / "fp8.jsonl", "--quantization=fp8", "--eval_every=2",
                 "--eval_batches=1")
  assert "restored step 1" in out and "| quantization fp8" in out
  assert "linear attn.q -> xla fp8" in out and "swiglu mlp -> xla fp8" in out
  [step] = records.steps(log)
  assert step["step"] == 1 and math.isfinite(step["loss"])
  assert all(math.isfinite(e["loss"]) for e in records.events(log, "eval"))
