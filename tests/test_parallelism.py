"""A run's parallelism: the degrees and device meshes resolved from the flags, what each
builder refuses, the rule that places parameters, the same weights for every cut of a model,
and --show_placement."""

import dataclasses
import json
import os
import pathlib
import re
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jax_titan import parallel
from jax_titan.models import command_a
from jax_titan.models import ideogram
from jax_titan.models import llama
from jax_titan.trainer import builders, train

REPO = pathlib.Path(__file__).resolve().parents[1]
P = jax.sharding.PartitionSpec
LLAMA = {"vocab_size": 1024}
FLUX = {"in_channels": 16, "num_layers": 2, "num_single_layers": 2, "attention_head_dim": 16,
        "num_attention_heads": 2, "joint_attention_dim": 32, "pooled_projection_dim": 16,
        "axes_dims_rope": [4, 6, 6]}
IDEOGRAM = {"attention_head_dim": 32, "num_attention_heads": 2, "in_channels": 16,
            "llm_features_dim": 48, "adaln_dim": 32, "intermediate_size": 128, "num_layers": 4,
            "mrope_section": [4, 3, 2]}
COMMAND_A = {"vocab_size": 128, "hidden_size": 32, "num_hidden_layers": 4,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
             "intermediate_size": 32, "num_experts": 8, "num_experts_per_tok": 2,
             "num_shared_experts": 2, "sliding_window": 8, "image_token_id": 5,
             "alignment_intermediate_size": 48, "vision_hidden_size": 16,
             "vision_intermediate_size": 32, "vision_num_hidden_layers": 2,
             "vision_num_attention_heads": 2, "vision_image_size": 16, "vision_patch_size": 4}


def test_the_degree_of_fsdp_is_what_the_others_leave():
  assert parallel.degrees(8) == (1, 1, 8, 1)
  assert parallel.degrees(8, tensor_parallel=2) == (1, 1, 4, 2)
  assert parallel.degrees(8, pipeline_parallel=2) == (2, 1, 4, 1)
  assert parallel.degrees(8, pipeline_parallel=2, data_parallel=4) == (2, 4, 1, 1)
  assert parallel.degrees(8, data_parallel=8) == (1, 8, 1, 1)
  # Written, it is checked.
  assert parallel.degrees(8, fsdp_parallel=4, tensor_parallel=2) == (1, 1, 4, 2)
  with pytest.raises(ValueError, match=re.escape(
      "--pipeline_parallel=1 x --data_parallel=1 x --fsdp_parallel=4 x --tensor_parallel=1 is "
      "4 devices, and the run has 8")):
    parallel.degrees(8, fsdp_parallel=4)


@pytest.mark.parametrize("degrees,error,message", [
    ({"tensor_parallel": 0}, ValueError, "--tensor_parallel=0: a degree is 1 or more"),
    ({"fsdp_parallel": 0}, ValueError, "--fsdp_parallel=0: a degree is 1 or more"),
    ({"pipeline_parallel": -1}, ValueError, "--pipeline_parallel=-1: a degree is 1 or more"),
    ({"tensor_parallel": 3}, ValueError,
     "8 devices do not split into --pipeline_parallel=1 x --data_parallel=1 x "
     "--tensor_parallel=3"),
    ({"data_parallel": 2}, NotImplementedError,
     "--data_parallel=2 with FSDP over 4 devices is hybrid sharding, which no layout runs yet: "
     "for data parallelism alone, write --data_parallel=8"),
    ({"data_parallel": 2, "fsdp_parallel": 4}, NotImplementedError, "is hybrid sharding"),
], ids=["tp0", "fsdp0", "pp-1", "tp3", "hybrid", "hybrid-written"])
def test_degrees_are_refused(degrees, error, message):
  with pytest.raises(error, match=re.escape(message)):
    parallel.degrees(8, **degrees)
  with pytest.raises(error, match=re.escape(message)):
    parallel.resolve(jax.devices(), **degrees)


@pytest.mark.parametrize("degrees,shape", [
    ({}, (1, 8, 1)),
    ({"data_parallel": 8}, (1, 8, 1)),
    ({"tensor_parallel": 2}, (1, 4, 2)),
    ({"pipeline_parallel": 2}, (2, 4, 1)),
    ({"pipeline_parallel": 2, "tensor_parallel": 2}, (2, 2, 2)),
    ({"pipeline_parallel": 4, "data_parallel": 2}, (4, 2, 1)),
], ids=["fsdp", "dp", "tp", "pp", "pp-tp", "pp4-dp"])
def test_device_meshes_take_consecutive_devices(degrees, shape):
  devices = jax.devices()
  p = parallel.resolve(devices, **degrees)
  num_meshes, data, tensor = shape
  assert p.devices == tuple(devices)
  assert len(p.meshes) == p.pipeline_parallel == num_meshes
  assert p.data_axis_size == p.data_parallel * p.fsdp_parallel == data
  for i, mesh in enumerate(p.meshes):
    assert mesh.axis_names == (parallel.DATA_AXIS, parallel.TENSOR_AXIS)
    assert dict(mesh.shape) == {"data": data, "tensor": tensor}
    # A device mesh holds the next devices, and a tensor-parallel group neighbouring ones.
    np.testing.assert_array_equal(
        mesh.devices, np.asarray(devices[i * data * tensor:(i + 1) * data * tensor]).reshape(
            data, tensor))


def test_stages_default_to_one_per_device_mesh():
  assert train.parse_args([]).num_stages is None
  assert parallel.resolve(jax.devices()).num_stages == 1
  assert parallel.resolve(jax.devices(), pipeline_parallel=2).num_stages == 2
  assert parallel.resolve(jax.devices(), pipeline_parallel=4, data_parallel=2).num_stages == 4
  # More stages than device meshes, and stages without a pipeline.
  circular = parallel.resolve(jax.devices(), pipeline_parallel=2, num_stages=4)
  assert circular.num_stages == 4 and len(circular.meshes) == 2
  stages = parallel.resolve(jax.devices(), num_stages=2, stage_layers=[3, 1])
  assert stages.pipeline_parallel == 1 and stages.num_stages == 2
  assert stages.stage_layers == (3, 1) and len(stages.meshes) == 1


@pytest.mark.parametrize("num_stages", [3, 0])
def test_stages_must_split_over_the_device_meshes(num_stages):
  with pytest.raises(ValueError, match=re.escape(
      f"--num_stages={num_stages} does not split over --pipeline_parallel=2 device meshes")):
    parallel.resolve(jax.devices(), pipeline_parallel=2, num_stages=num_stages)


@pytest.mark.parametrize("flags", [{"reduce_grads": "step"}, {"per_device": "shard_map"}],
                         ids=["reduce_grads", "per_device"])
def test_how_a_pipeline_reduces_is_refused_without_one(flags):
  with pytest.raises(ValueError, match="without --pipeline_parallel a step has one reduction"):
    parallel.resolve(jax.devices(), **flags)
  with pytest.raises(ValueError, match="without --pipeline_parallel a step has one reduction"):
    parallel.resolve(jax.devices(), num_stages=2, **flags)
  pipeline = parallel.resolve(jax.devices(), pipeline_parallel=2, **flags)
  assert all(getattr(pipeline, k) == v for k, v in flags.items())


def _build(*flags):
  args = train.parse_args(["--platform=cpu", *flags])
  return builders.build(args, jax.devices(), lambda decays=None: optax.sgd(0.0))


@pytest.mark.parametrize("flags,error,message", [
    (["--model=flux-dev", f"--model_overrides={json.dumps(FLUX)}", "--tensor_parallel=2"],
     NotImplementedError, "flux-dev has not run with TP"),
    (["--model=flux-dev", f"--model_overrides={json.dumps(FLUX)}", "--pipeline_parallel=2"],
     NotImplementedError, "flux-dev has no stages: no --pipeline_parallel and no --num_stages"),
    (["--model=flux-dev", f"--model_overrides={json.dumps(FLUX)}", "--stage_layers=2,2"],
     NotImplementedError, "flux-dev has no stages: no --stage_layers"),
    (["--model=ideogram4", f"--model_overrides={json.dumps(IDEOGRAM)}", "--pipeline_parallel=2"],
     NotImplementedError,
     "ideogram4 has not run with FSDP inside a pipeline: write --data_parallel=4"),
    (["--model=command-a-plus", f"--model_overrides={json.dumps(COMMAND_A)}", "--freeze=embed",
      "--pipeline_parallel=2", "--data_parallel=4", "--reduce_grads=step"],
     NotImplementedError,
     "command-a-plus has not run with gradients reduced once per step: "
     "--reduce_grads=microbatch"),
    (["--model=llama3-test", f"--model_overrides={json.dumps(LLAMA)}", "--tensor_parallel=4"],
     ValueError, "--tensor_parallel=4 does not divide the 2 kv_heads of llama3-test"),
], ids=["flux-tp", "flux-pipeline", "flux-stage-layers", "ideogram-fsdp-pipeline",
        "command-a-reduce-per-step", "llama-kv-heads"])
def test_a_builder_refuses_what_its_model_has_not_run_with(flags, error, message):
  with pytest.raises(error, match=re.escape(message)):
    _build(*flags)


def test_reduce_grads_defaults_by_the_model():
  def reduce_grads(model, overrides, *flags):
    layout, _ = _build(f"--model={model}", f"--model_overrides={json.dumps(overrides)}",
                       "--microbatch_size=8", "--data=synthetic", *flags)
    return layout.parallelism.reduce_grads

  assert reduce_grads("llama3-test", LLAMA, "--pipeline_parallel=2") == "step"
  assert reduce_grads("llama3-test", LLAMA) is None
  assert reduce_grads("ideogram4", IDEOGRAM, "--pipeline_parallel=2", "--data_parallel=4",
                      "--resolution=64", "--text_tokens=8") == "microbatch"


def test_tensor_parallelism_must_divide_the_dimension_named_for_it():
  mesh = {"data": 2, "tensor": 4}
  tree = {"layers": {"wk": jax.ShapeDtypeStruct((2, 8, 6), jnp.float32)}}
  with pytest.raises(ValueError, match=re.escape(
      "the tensor axis of 4 devices does not divide the dimension of 6 named 'kv_heads' of "
      "layers/wk")):
    parallel.tree_specs(tree, llama.logical_axes, mesh, fsdp=True)
  # FSDP passes over a dimension that its degree does not divide, for the next one.
  assert parallel.spec(("embed", "mlp"), (6, 8), {"data": 4, "tensor": 1}, fsdp=True) == P(
      None, "data")
  assert parallel.spec(("layers", "embed"), (4, 6), {"data": 4, "tensor": 1}, fsdp=True) == P()
  # The rule is a table: TP, then FSDP.
  assert [(row.mesh_axis, row.must_divide) for row in parallel.RULE] == [
      ("tensor", True), ("data", False)]


def test_unsharded_lists_what_fsdp_left_on_every_device():
  mesh = parallel.resolve(jax.devices(), tensor_parallel=2).meshes[0]

  def leaf(shape, spec):
    return jax.ShapeDtypeStruct(shape, jnp.float32, sharding=jax.sharding.NamedSharding(mesh, spec))

  tree = {"a": leaf((8, 4), P("data")), "b": {"c": leaf((3, 4), P(None, "tensor"))},
          "d": leaf((5,), P()), "e": leaf((8, 4), P(("data", "tensor")))}
  assert parallel.unsharded(tree) == [("b/c", (3, 4), 48), ("d", (5,), 20)]


def _assert_equal(a, b):
  assert jax.tree.structure(a) == jax.tree.structure(b)
  for (path, x), y in zip(jax.tree_util.tree_flatten_with_path(a)[0], jax.tree.leaves(b)):
    np.testing.assert_array_equal(x, y, err_msg=jax.tree_util.keystr(path))


CUTS = [(2, None), (3, (1, 2, 1))]


@pytest.mark.parametrize("num_stages,layers", CUTS, ids=["even", "uneven"])
def test_llama_draws_the_same_weights_for_every_cut(num_stages, layers):
  cfg = dataclasses.replace(llama.CONFIGS["llama3-test"], **LLAMA)
  (whole,) = llama.Model(cfg).init(0)
  model = llama.Model(cfg, num_stages=num_stages, layers=layers)
  stages = model.init(0)
  assert [len(s["layers"]["wq"]) for s in stages] == list(model.layers)
  _assert_equal(model.merge(stages), whole)


@pytest.mark.parametrize("num_stages,blocks", CUTS, ids=["even", "uneven"])
def test_ideogram_draws_the_same_weights_for_every_cut(num_stages, blocks):
  cfg = ideogram.IdeogramConfig(**{**IDEOGRAM, "mrope_section": tuple(IDEOGRAM["mrope_section"])})
  (whole,) = ideogram.Model(cfg, num_stages=1).init(0)
  model = ideogram.Model(cfg, num_stages=num_stages, blocks=blocks)
  _assert_equal(model.merge(model.init(0)), whole)


@pytest.mark.parametrize("num_stages,layers", CUTS, ids=["even", "uneven"])
def test_command_a_draws_the_same_weights_for_every_cut(num_stages, layers):
  cfg = command_a.CommandAConfig(**COMMAND_A)
  (whole,) = command_a.Model(cfg, images=True).init(0)
  model = command_a.Model(cfg, num_stages=num_stages, layers=layers, images=True,
                          freeze=("embed",))
  stages = model.init(0)
  # The first stage and the last hold the embedding, which is also the output head.
  np.testing.assert_array_equal(stages[0]["embed"], stages[-1]["embed"])
  _assert_equal(model.merge(stages), whole)


def test_a_run_names_the_parameters_that_fsdp_left_unsharded():
  # 260 is no multiple of the 8 devices, so the norms, of that one size, stay whole.
  result = subprocess.run(
      [sys.executable, "-m", "jax_titan.trainer.train", "--platform=cpu", "--model=llama3-test",
       "--model_overrides=" + json.dumps(LLAMA | {"emb_dim": 260}), "--data=synthetic",
       "--seq_len=32", "--microbatches=2", "--microbatch_size=8", "--show_placement"],
      capture_output=True, text=True, check=False, cwd=REPO, env=dict(os.environ))
  assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
  (line,) = [l for l in result.stdout.splitlines() if l.startswith("FSDP left")]
  assert line.startswith("FSDP left 3 parameters unsharded")
  assert line.endswith("final_norm, layers/attn_norm, layers/mlp_norm")


def test_show_placement_prints_the_device_meshes_and_every_parameter_and_stops(tmp_path):
  log = tmp_path / "train.jsonl"
  result = subprocess.run(
      [sys.executable, "-m", "jax_titan.trainer.train", "--platform=cpu", "--model=llama3-test",
       f"--model_overrides={json.dumps(LLAMA)}", "--data=synthetic", "--seq_len=32",
       "--microbatches=2", "--microbatch_size=8", "--pipeline_parallel=2", "--tensor_parallel=2",
       "--show_placement", f"--log_file={log}"],
      # os.environ, not the process environment: see conftest's ROCPROFILER note.
      capture_output=True, text=True, check=False, cwd=REPO, env=dict(os.environ))
  assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
  lines = result.stdout.splitlines()
  start = lines.index("device meshes:")
  assert lines[start + 1:start + 3] == [
      "  mesh0: devices [0, 1, 2, 3], 2 along data x 2 along tensor",
      "  mesh1: devices [4, 5, 6, 7], 2 along data x 2 along tensor"]

  cfg = dataclasses.replace(llama.CONFIGS["llama3-test"], **LLAMA)
  shapes = llama.Model(cfg, num_stages=2).abstract()
  rows, stage = {}, None
  for line in lines[start + 3:]:
    if line.startswith("stage "):
      stage = line
      rows[stage] = {}
    elif line.startswith("  ") and stage:
      name, rest = line.split(maxsplit=1)
      rows[stage][name] = rest
  assert list(rows) == ["stage 0 on mesh0:", "stage 1 on mesh1:"]
  for (header, printed), params in zip(rows.items(), shapes):
    names = ["/".join(k.key for k in path)
             for path, _ in jax.tree_util.tree_flatten_with_path(params)[0]]
    assert sorted(printed) == sorted(names), header
  # TP shards the heads, and FSDP the first other dimension, never the layers.
  wq = rows["stage 0 on mesh0:"]["layers/wq"]
  assert wq.startswith("[2, 256, 256]") and wq.endswith(str(P(None, "data", "tensor")))
  assert rows["stage 0 on mesh0:"]["embed"].endswith(str(P("data")))
  assert rows["stage 1 on mesh1:"]["lm_head"].endswith(str(P("data", "tensor")))
  # It stops before the training state is made, and is no attempt of a run: no record.
  assert "initialized params" not in result.stdout and "step    0" not in result.stdout
  assert not log.exists()
