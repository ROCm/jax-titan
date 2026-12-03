"""The MPMD pipeline step matches single-mesh `jax.jit` in every layout."""

import json
import pathlib
import subprocess
import sys

import jax
import numpy as np
import optax
import pytest

from jax_titan.trainer import builders, train

REPO = pathlib.Path(__file__).resolve().parents[1]


def _run(script, *flags):
  result = subprocess.run(
      [sys.executable, str(REPO / script), "--platform=cpu", *flags],
      capture_output=True, text=True, check=False,
  )
  assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
  return result.stdout


def test_two_mesh_spike(tmp_path):
  out = _run("examples/mpmd_two_mesh_spike.py", f"--dump_dir={tmp_path}")
  assert "params match the single-mesh reference" in out


# The example's flags of parallelism are the trainer's: two device meshes of 4 by default, with
# FSDP inside them unless --data_parallel says DP.
@pytest.mark.parametrize("flags", [
    ["--data_parallel=4", "--reduce_grads=step"],
    ["--data_parallel=4", "--reduce_grads=microbatch"],
    ["--reduce_grads=step"],
    ["--reduce_grads=microbatch"],
    ["--data_parallel=2", "--tensor_parallel=2", "--reduce_grads=step"],
    ["--reduce_grads=microbatch", "--tensor_parallel=2"],
    ["--reduce_grads=step", "--tensor_parallel=2"],
    ["--data_parallel=4", "--schedule=GPIPE"],
    ["--pipeline_parallel=4", "--data_parallel=2", "--microbatches=8"],
    ["--data_parallel=4", '--mpmd_options={"mpmd_merge_inferred_after_scheduling": true}'],
    ["--data_parallel=4", "--schedule=ZERO_BUBBLE_H1"],
    ["--data_parallel=4", "--schedule=CIRCULAR", "--num_stages=4"],
    ["--data_parallel=4", "--stage_layers=3,1"],
    ["--data_parallel=4", "--reduce_grads=step", "--per_device=shard_map"],
    ["--reduce_grads=step", "--per_device=shard_map", "--tensor_parallel=2"],
    # MLPerf Llama 3.1 8B's AdamW under each schedule it might run.
    ["--data_parallel=4", "--optimizer=adamw", "--lr=1e-3"],
    ["--data_parallel=4", "--optimizer=adamw", "--lr=1e-3", "--schedule=GPIPE"],
    ["--data_parallel=4", "--optimizer=adamw", "--lr=1e-3", "--schedule=ZERO_BUBBLE_H1"],
    ["--optimizer=adamw", "--lr=1e-3", "--reduce_grads=microbatch", "--tensor_parallel=2"],
], ids=lambda f: " ".join(f))
def test_llama_parity(flags):
  out = _run("examples/llama_mpmd_parity.py", *flags)
  assert "matches the single-mesh reference" in out


def _four_steps(flags):
  """Four SGD steps of the trainer's layout for `flags`, on random token windows: the layout,
  its stages' parameters on the host before the steps, the parameters after them, the
  losses and the gradient norms."""
  args = train.parse_args(flags)
  layout, work = builders.build(args, jax.devices(), lambda decays=None: optax.sgd(0.1))
  (params, opt_states), losses, norms = layout.init(), [], []
  frozen = (layout.frozen(),) if layout.frozen else ()
  initial = jax.device_get(params)
  for step in range(4):
    batch = np.random.default_rng(step).integers(
        0, work.vocab_size, (args.microbatches * args.microbatch_size, args.seq_len + 1),
        dtype=np.int32)
    params, opt_states, loss, norm = layout.step(
        params, opt_states, *frozen, *layout.put_batch(batch))
    losses.append(float(loss))
    norms.append(float(norm))
  return layout, initial, params, losses, norms


def _assert_close(a, b, **kwargs):
  assert jax.tree.structure(a) == jax.tree.structure(b)
  for (path, x), y in zip(jax.tree_util.tree_flatten_with_path(a)[0], jax.tree.leaves(b)):
    np.testing.assert_allclose(x, y, err_msg=jax.tree_util.keystr(path), **kwargs)


def test_command_a_frozen_parity():
  """A pipeline step with frozen parameters against one `jax.jit` program."""
  overrides = json.dumps({
      "vocab_size": 128, "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 4,
      "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 32, "num_experts": 8,
      "num_experts_per_tok": 2, "num_shared_experts": 2, "sliding_window": 8})
  flags = [
      "--model=command-a-plus", f"--model_overrides={overrides}", "--dtype=float32",
      "--freeze=experts,embed", "--num_stages=2",
      "--microbatches=2", "--microbatch_size=8", "--seq_len=16", "--data=synthetic",
      "--reduce_grads=microbatch"]

  def run(*layout_flags):
    layout, _, params, losses, norms = _four_steps([*flags, *layout_flags])
    return losses, norms, layout.export(params)

  (losses, norms, params), (reference, expected_norms, expected) = (
      run("--pipeline_parallel=2", "--data_parallel=4"), run("--data_parallel=8"))
  np.testing.assert_allclose(losses, reference, rtol=1e-5)
  np.testing.assert_allclose(norms, expected_norms, rtol=1e-5)
  assert sorted(params["layers"]) == sorted(expected["layers"]) and "w_gate" not in params["layers"]
  _assert_close(params, expected, rtol=1e-5, atol=1e-7)


LLAMA = ["--model=llama3-test", '--model_overrides={"vocab_size": 1024}', "--dtype=float32",
         "--microbatches=2", "--microbatch_size=8", "--seq_len=32", "--data=synthetic"]


@pytest.mark.parametrize("flags,num_stages", [
    (["--pipeline_parallel=2"], 2),
    (["--pipeline_parallel=2", "--reduce_grads=microbatch"], 2),
    (["--pipeline_parallel=2", "--data_parallel=4", "--reduce_grads=microbatch"], 2),
    (["--pipeline_parallel=2", "--tensor_parallel=2"], 2),
    (["--pipeline_parallel=2", "--num_stages=4", "--schedule=CIRCULAR", "--data_parallel=4",
      "--reduce_grads=microbatch"], 4),
], ids=lambda f: " ".join(f) if isinstance(f, list) else None)
def test_llama_pipeline_matches_its_stages_without_a_pipeline(flags, num_stages):
  """The trainer's Llama pipeline against the same stages in one `jax.jit` program."""
  layout, initial, params, losses, norms = _four_steps([*LLAMA, *flags])
  reference, expected_initial, expected, expected_losses, expected_norms = _four_steps(
      [*LLAMA, f"--num_stages={num_stages}"])
  assert layout.parallelism.pipeline_parallel == 2 and reference.parallelism.pipeline_parallel == 1
  assert layout.parallelism.num_stages == reference.parallelism.num_stages == num_stages
  # Every stage is initialized on its own device mesh, from the same seed.
  jax.tree.map(np.testing.assert_array_equal, initial, expected_initial)
  np.testing.assert_allclose(losses, expected_losses, rtol=1e-5)
  # Every step is clipped, so the parameters alone would not show a factor on the gradients.
  np.testing.assert_allclose(norms, expected_norms, rtol=1e-5)
  _assert_close(jax.device_get(params), jax.device_get(expected), rtol=1e-5, atol=1e-7)
  _assert_close(layout.export(params), reference.export(expected), rtol=1e-5, atol=1e-7)
