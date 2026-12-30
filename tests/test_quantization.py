"""--quantization through the trainer: the region of each stage, what is
refused, and training and resuming across recipes (docs/design/quantization.md)."""

import json
import math
import os
import pathlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jax_titan import ops
from jax_titan.models import llama
from jax_titan.observability import records
from jax_titan.ops import delayed
from jax_titan.trainer import builders, train

REPO = pathlib.Path(__file__).resolve().parents[1]
LLAMA = ["--platform=cpu", "--model=llama3-test", "--data=synthetic", "--seq_len=64",
         "--microbatches=2", "--microbatch_size=8", "--steps=2", "--warmup_steps=1"]
# The small configurations of tests/test_flux.py, test_ideogram.py and test_command_a_training.py.
FLUX = ["--model=flux-dev", "--resolution=64", "--text_tokens=8", "--model_overrides=" + json.dumps({
    "in_channels": 16, "num_layers": 2, "num_single_layers": 2, "attention_head_dim": 16,
    "num_attention_heads": 2, "joint_attention_dim": 32, "pooled_projection_dim": 16,
    "axes_dims_rope": [4, 6, 6]})]
IDEOGRAM = ["--model=ideogram4", "--resolution=64", "--text_tokens=8", "--microbatches=4",
            "--microbatch_size=4", "--model_overrides=" + json.dumps({
                "attention_head_dim": 32, "num_attention_heads": 2, "in_channels": 16,
                "llm_features_dim": 48, "adaln_dim": 32, "intermediate_size": 128,
                "num_layers": 4, "mrope_section": [4, 3, 2]})]
COMMAND_A = ["--model=command-a-plus", "--seq_len=16", "--image_tiles=2", "--model_overrides=" +
             json.dumps({
                 "vocab_size": 128, "hidden_size": 32, "num_hidden_layers": 4,
                 "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                 "intermediate_size": 32, "num_experts": 8, "num_experts_per_tok": 2,
                 "num_shared_experts": 2, "sliding_window": 8, "image_token_id": 5,
                 "alignment_intermediate_size": 48, "vision_hidden_size": 16,
                 "vision_intermediate_size": 32, "vision_num_hidden_layers": 2,
                 "vision_num_attention_heads": 2, "vision_image_size": 16, "vision_patch_size": 4})]
ATTENTION = ("attn.q", "attn.k", "attn.v", "attn.o")


@pytest.fixture(autouse=True)
def _clean():
  ops.reset_selections()
  ops.set_policy("")
  yield
  ops.set_policy("")


def _layout(*flags):
  args = train.parse_args([*LLAMA, *flags])
  return builders.build(args, jax.devices(), lambda decays=None: optax.sgd(0.0))[0]


def _trace(*flags):
  """The layout and the selections of its traced training step, after the region check."""
  layout = _layout(*flags)
  ops.reset_selections()
  layout.step.lower(*layout.abstract_state, layout.input_spec, layout.target_spec)
  ops.check_region()
  return layout, ops.selections()


@pytest.mark.parametrize("flags, region, others", [
    ([], (*ATTENTION, "mlp"), ()),
    (FLUX, (*ATTENTION, "mlp.1", "mlp.2", "out"),
     ("mod", "embed.time.1", "embed.time.2", "embed.guidance.1", "embed.guidance.2",
      "embed.pooled.1", "embed.pooled.2", "embed.image", "embed.text", "final.mod",
      "final.out")),
    (IDEOGRAM, (*ATTENTION, "mlp"),
     ("mod", "embed.time.1", "embed.time.2", "embed.image", "embed.text", "embed.cond",
      "final.mod", "final.out")),
    (COMMAND_A, (*ATTENTION, "mlp"),
     ("router", "lm_head", "vision.patch", "vision.attn.q", "vision.attn.k", "vision.attn.v",
      "vision.attn.o", "vision.mlp.1", "vision.mlp.2", "projector.1", "projector.2")),
], ids=["llama", "flux", "ideogram4", "command_a"])
def test_every_linear_layer_has_a_name_and_the_default_region_takes_the_recipe(
    flags, region, others):
  _, chosen = _trace(*flags, "--quantization=fp8")
  gemms = [s for s in chosen if s.op in ("linear", "swiglu")]
  assert all(s.name for s in gemms), [s for s in gemms if not s.name]
  assert {s.name for s in gemms if s.recipe} == set(region)
  assert {s.name for s in gemms if not s.recipe} == set(others)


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


def test_a_pipeline_takes_the_region_of_each_stage():
  _, chosen = _trace("--quantization=fp8", "--pipeline_parallel=2", "--data_parallel=4",
                     "--quantization_exclude=stage1.mlp,stage0.attn")
  recipes = {(s.stage, s.name): s.recipe for s in chosen if s.name}
  assert recipes == {
      **{(0, n): None for n in ATTENTION}, (0, "mlp"): "fp8",
      **{(1, n): "fp8" for n in ATTENTION}, (1, "mlp"): None}


def test_the_evaluation_step_takes_the_recipe():
  def evaluation(*flags):
    layout = _layout(*flags)
    return layout.eval_step.lower(
        layout.abstract_state[0], layout.input_spec, layout.target_spec).as_text()

  assert "f4E2M1FN" in evaluation("--quantization=mxfp4")
  assert "f4E2M1FN" not in evaluation()


def test_region_flags_need_a_recipe():
  with pytest.raises(ValueError, match="change the region of --quantization"):
    _layout("--quantization_exclude=attn.o")


def test_a_recipe_takes_bfloat16():
  with pytest.raises(ValueError, match="--quantization=fp8 takes --dtype=bfloat16, not float32"):
    _layout("--quantization=fp8", "--dtype=float32")


def test_tp_takes_the_region():
  _, chosen = _trace("--quantization=mxfp8", "--tensor_parallel=2")
  assert {(s.name, s.recipe) for s in chosen if s.name} == {(n, "mxfp8") for n in (*ATTENTION, "mlp")}


def test_fp8_on_te_is_refused_with_fsdp():
  with pytest.raises(NotImplementedError, match="--quantization=fp8 on te is wrong with FSDP"):
    _layout("--quantization=fp8", "--ops=linear=te,swiglu=te")
  with pytest.raises(NotImplementedError, match="--quantization=fp8 on te is wrong with FSDP"):
    _layout("--quantization=fp8", "--ops=stage1.swiglu=te:xla", "--num_stages=2")
  _layout("--quantization=fp8", "--ops=linear=te,swiglu=te", "--data_parallel=8")
  _layout("--quantization=mxfp8", "--ops=linear=te,swiglu=te")


def test_stages_are_traced_with_the_batch_placement():
  # pylint: disable=protected-access
  seen = []

  def linear(x, w):
    seen.append((ops.registry._batch_placement.get(), ops.registry.in_batch_placement(x) is x))
    return x @ w

  ops.register(ops.Provider("fake_placed", lambda: {"linear": ops.Impl(linear, "fake")}, "fp8"))
  flags = ("--quantization=fp8", "--ops=linear=fake_placed", "--quantization_exclude=mlp")
  try:
    layout, _ = _trace(*flags)
    assert seen and all(c == layout.parallelism.constrain and not kept for c, kept in seen)
    # A stage that runs on one device's share of a microbatch has no placement to keep.
    del seen[:]
    layout, _ = _trace(*flags, "--pipeline_parallel=2", "--data_parallel=4")
    assert seen and all(c == layout.parallelism.constrain and kept for c, kept in seen)
  finally:
    del ops.registry._PROVIDERS[("fake_placed", "fp8")]


@pytest.mark.gpu(4)
def test_mxfp4_on_aiter_with_fsdp_takes_the_first_step_of_data_parallelism():
  pytest.importorskip("jax_aiter")
  # The kernels need sequences, dimensions and, with FSDP, each device's share of a weight's
  # first dimension in multiples of 256.
  model = {"vocab_size": 1024, "emb_dim": 1024, "mlp_dim": 1024, "num_query_heads": 8,
           "num_kv_heads": 8, "head_dim": 128}
  flags = ["--model=llama3-test", "--model_overrides=" + json.dumps(model),
           "--data=synthetic", "--seq_len=256", "--microbatches=1", "--microbatch_size=8",
           "--quantization=mxfp4", "--ops=linear=aiter,swiglu=aiter"]

  def first_step(*layout_flags):
    args = train.parse_args([*flags, *layout_flags])
    layout, work = builders.build(args, jax.devices()[:4], lambda decays=None: optax.sgd(0.0))
    batch = np.random.default_rng(0).integers(0, work.vocab_size, (8, 257), dtype=np.int32)
    _, _, loss, norm = layout.step(*layout.init(), *layout.put_batch(batch))
    return float(loss), float(norm)

  (loss, norm), (dp_loss, dp_norm) = first_step(), first_step("--data_parallel=4")
  # The kernels are not repeatable: over 8 runs of the two layouts the loss spread by 5e-4
  # and the norm by 8e-3.
  assert loss == pytest.approx(dp_loss, rel=2e-3)
  assert norm == pytest.approx(dp_norm, rel=3e-2)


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


def test_a_validation_batch_the_recipe_cannot_run_on_stops_the_run_before_training():
  # 16 sequences of 50 tokens make 800 rows, a multiple of 32; 8 for validation make 400.
  # Without --platform, which sets up JAX: this process has it set up.
  flags = [f for f in LLAMA if f != "--platform=cpu"]
  with pytest.raises(ValueError, match="cannot run on attn.q:\n  xla: 400 rows"):
    train.main([*flags, "--quantization=mxfp4", "--seq_len=50", "--eval_batch_size=8",
                "--eval_every=1", "--step_timeout=0"])


def test_trains_and_resumes_across_recipes(tmp_path):
  ckpt = tmp_path / "ckpt"

  def run(name, *flags):
    """The output and the record of a run that goes on from the last checkpoint."""
    # os.environ, not the process environment: see conftest's ROCPROFILER note.
    result = subprocess.run(
        [sys.executable, "-m", "jax_titan.trainer.train", *LLAMA, "--data_parallel=8",
         f"--checkpoint_dir={ckpt}", f"--log_file={tmp_path / name}", *flags],
        capture_output=True, text=True, check=False, cwd=REPO, env=dict(os.environ))
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    return result.stdout, records.read(tmp_path / name)

  def trained(out, log, step, recipe):
    assert f"restored step {step}" in out and f"| quantization {recipe}" in out
    assert f"linear attn.q -> xla {recipe}" in out and f"swiglu mlp -> xla {recipe}" in out
    [record] = records.steps(log)
    assert record["step"] == step and math.isfinite(record["loss"])
    assert all(math.isfinite(e["loss"]) for e in records.events(log, "eval"))

  run("bf16.jsonl", "--steps=1")
  trained(*run("fp8.jsonl", "--quantization=fp8", "--eval_every=2", "--eval_batches=1"), 1, "fp8")
  delayed_flags = ("--quantization=fp8_delayed", "--eval_every=1", "--eval_batches=1")
  out, log = run("delayed.jsonl", *delayed_flags, "--steps=3")
  trained(out, log, 2, "fp8_delayed")
  # fp8's checkpoint holds no state, and this run's does.
  assert "it starts new" in out and (ckpt / "3" / "delayed_state").is_dir()
  out, _ = run("delayed_again.jsonl", *delayed_flags, "--steps=4")
  assert "restored step 3" in out and "it starts new" not in out
  # Another region has other linear layers, whose state starts new.
  out, _ = run("delayed_region.jsonl", *delayed_flags, "--steps=5",
               "--quantization_exclude=attn.o")
  assert "restored step 4" in out and "it starts new" in out
  out, _ = run("bf16_again.jsonl", "--steps=6")
  assert "restored step 5" in out and not (ckpt / "6" / "delayed_state").exists()


def test_fp8_delayed_is_refused_with_a_pipeline_and_with_other_models():
  with pytest.raises(NotImplementedError, match="--quantization=fp8_delayed has not run with a "
                     "pipeline: use --quantization=fp8"):
    _layout("--quantization=fp8_delayed", "--pipeline_parallel=2", "--data_parallel=4")
  for flags, model in ((FLUX, "flux-dev"), (IDEOGRAM, "ideogram4"), (COMMAND_A, "command-a-plus")):
    with pytest.raises(NotImplementedError, match=f"fp8_delayed has not run with {model}"):
      _layout(*flags, "--quantization=fp8_delayed")


def test_fp8_delayed_keeps_one_state_for_each_gemm():
  layout = _layout("--quantization=fp8_delayed", "--quantization_exclude=attn.o")
  [stage] = layout.abstract_delayed_state
  weights = ["w_down", "w_gate", "w_up", "wk", "wq", "wv"]
  assert sorted(stage) == weights
  layers = layout.abstract_state[0][0]["layers"]["wq"].shape[0]
  assert stage["wq"]["history"].shape == (layers, 3, delayed.HISTORY)
  params, opt_states = layout.init()
  amax = {k: np.abs(np.asarray(params[0]["layers"][k].astype(jnp.bfloat16), np.float32)).max(
      axis=(1, 2)) for k in weights}
  vocab = llama.CONFIGS["llama3-test"].vocab_size
  batch = np.random.default_rng(0).integers(0, vocab, (16, 65), dtype=np.int32)
  _, _, (state,), loss, _ = layout.step(params, opt_states, layout.init_delayed_state(),
                                        *layout.put_batch(batch))
  assert np.isfinite(float(loss))
  for k in weights:
    history, scale = np.asarray(state[k]["history"]), np.asarray(state[k]["scale"])
    # After one step the amaxes are in the last entry, and nothing else is.
    assert not history[..., :-1].any() and np.isfinite(history).all()
    # W's amax is that of its own layer's weight, exactly: no other call added to it.
    np.testing.assert_array_equal(history[:, 1, -1], amax[k])
    np.testing.assert_allclose(scale[:, 1], 448 / amax[k], rtol=1e-6)
    assert (history[:, 2, -1] > 0).all()
  for a, b in (("wq", "wk"), ("wq", "wv"), ("w_gate", "w_up")):
    np.testing.assert_array_equal(np.asarray(state[a]["history"][:, 0]),
                                  np.asarray(state[b]["history"][:, 0]))
