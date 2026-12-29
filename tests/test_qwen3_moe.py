"""JAX-Titan's Qwen3 with a mixture of experts gives transformers' logits and
gradients, reads and writes the published checkpoint layout, routes each token
to its experts, and trains through the trainer: under FSDP as under data
parallelism, from published weights, and resumed exactly."""

import dataclasses
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jax_titan import parallel
from jax_titan.models import losses
from jax_titan.models import qwen3_moe
from jax_titan.models import weights
from jax_titan.observability import records
from jax_titan.trainer import builders, train

REPO = pathlib.Path(__file__).resolve().parents[1]
CONFIG = {
    "vocab_size": 128, "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 16, "moe_intermediate_size": 32, "num_experts": 8,
    "num_experts_per_tok": 2,
}
FLAGS = [
    "--platform=cpu", "--model=qwen3-30b-a3b", "--data=synthetic", "--seq_len=16",
    "--microbatches=2", "--microbatch_size=8", "--steps=4", "--warmup_steps=1",
    "--model_overrides=" + json.dumps(CONFIG), "--dtype=float32",
]


def _params(cfg=None) -> dict:
  """Parameters whose norm weights are not one and whose kernels are large
  enough for a router to prefer some experts."""
  cfg = cfg or qwen3_moe.Qwen3MoeConfig(**CONFIG)
  rng = np.random.default_rng(0)

  def leaf(path, w):
    if not qwen3_moe.decays(path, w):
      return (1 + 0.1 * rng.standard_normal(w.shape)).astype(np.float32)
    return np.asarray(w) * 10

  return jax.tree_util.tree_map_with_path(
      leaf, jax.device_get(qwen3_moe.init_params(cfg, jax.random.key(0))))


def _tokens(cfg) -> np.ndarray:
  return np.random.default_rng(1).integers(0, cfg.vocab_size, (2, 12), dtype=np.int32)


def _loss(cfg, params, tokens):
  """The mean loss of the next tokens, and the logits, in fp32."""
  logits = qwen3_moe.forward(cfg, params, tokens, dtype=jnp.float32)
  return losses.cross_entropy(logits[:, :-1], tokens[:, 1:]), logits


def _has_reference() -> bool:
  """Whether torch and a transformers with Qwen3 MoE are installed, without importing them."""
  spec = importlib.util.find_spec("transformers")
  return importlib.util.find_spec("torch") is not None and spec is not None and any(
      (pathlib.Path(root) / "models/qwen3_moe").is_dir()
      for root in spec.submodule_search_locations or ())


@pytest.mark.skipif(not _has_reference(), reason="needs torch and transformers with Qwen3 MoE")
def test_matches_transformers(tmp_path):
  import torch  # pylint: disable=g-import-not-at-top
  from transformers import Qwen3MoeForCausalLM  # pylint: disable=g-import-not-at-top

  cfg = qwen3_moe.Qwen3MoeConfig(**CONFIG)
  params, tokens = _params(cfg), _tokens(cfg)
  # transformers reads the checkpoint as the model wrote it, in the published layout.
  qwen3_moe.save(tmp_path, cfg, params)
  model = Qwen3MoeForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
  ids = torch.from_numpy(tokens).long()
  reference = model(input_ids=ids, labels=ids)
  reference.loss.backward()

  (loss, logits), grads = jax.value_and_grad(_loss, argnums=1, has_aux=True)(cfg, params, tokens)
  np.testing.assert_allclose(logits, reference.logits.detach().numpy(), rtol=1e-4, atol=1e-4)
  assert float(loss) == pytest.approx(reference.loss.item(), rel=1e-5)

  # transformers' gradients under the published names, every expert on its own.
  named, f = {}, cfg.moe_intermediate_size
  for name, p in model.named_parameters():
    g = p.grad.numpy()
    if name.endswith("mlp.experts.gate_up_proj"):
      for x, w in enumerate(g):
        named[f"{name[:-len('gate_up_proj')]}{x}.gate_proj.weight"] = w[:f]
        named[f"{name[:-len('gate_up_proj')]}{x}.up_proj.weight"] = w[f:]
    elif name.endswith("mlp.experts.down_proj"):
      for x, w in enumerate(g):
        named[f"{name[:-len('down_proj')]}{x}.down_proj.weight"] = w
    else:
      named[name] = g
  expected = qwen3_moe.params_from_tensors(named, cfg)
  for (path, ours), theirs in zip(jax.tree_util.tree_flatten_with_path(grads)[0],
                                  jax.tree.leaves(expected)):
    np.testing.assert_allclose(ours, theirs, rtol=1e-3, atol=1e-5 * np.abs(theirs).max(),
                               err_msg=jax.tree_util.keystr(path))


# What `_loss` and its gradient's norm are on CPU, where the model matches transformers.
RECORDED = (5.763358, 8.649567)


def _loss_and_gradient_norm():
  cfg = qwen3_moe.Qwen3MoeConfig(**CONFIG)
  (loss, _), grads = jax.value_and_grad(_loss, argnums=1, has_aux=True)(
      cfg, _params(cfg), _tokens(cfg))
  return float(loss), float(optax.tree.norm(grads))


def test_loss_and_gradient_are_the_recorded_ones():
  assert _loss_and_gradient_norm() == pytest.approx(RECORDED, rel=1e-5)


@pytest.mark.gpu
def test_loss_and_gradient_are_the_recorded_ones_on_gpu():
  assert _loss_and_gradient_norm() == pytest.approx(RECORDED, rel=1e-4)


def test_a_token_takes_the_experts_its_router_scores_highest():
  cfg = qwen3_moe.Qwen3MoeConfig(**CONFIG)
  p = {k: v[0] for k, v in _params(cfg)["layers"].items()}
  x = np.random.default_rng(2).standard_normal((2, 5, cfg.hidden_size)).astype(np.float32)

  def expected(cfg):
    """Each token's experts one by one, as the checkpoint's model runs them."""
    logits = x @ p["w_router"]
    scores = np.exp(logits - logits.max(-1, keepdims=True))
    scores /= scores.sum(-1, keepdims=True)
    out = np.zeros_like(x)
    for index in np.ndindex(*x.shape[:2]):
      picked = np.argsort(-scores[index])[:cfg.num_experts_per_tok]
      shares = scores[index][picked]
      if cfg.norm_topk_prob:
        shares = shares / shares.sum()
      for expert, share in zip(picked, shares):
        gate, up = x[index] @ p["w_gate"][expert], x[index] @ p["w_up"][expert]
        out[index] += share * ((gate / (1 + np.exp(-gate)) * up) @ p["w_down"][expert])
    return out

  for changed in ({}, {"norm_topk_prob": False}, {"num_experts_per_tok": cfg.num_experts}):
    other = dataclasses.replace(cfg, **changed)
    out = qwen3_moe._experts(other, jnp.asarray(x), p)  # pylint: disable=protected-access
    np.testing.assert_allclose(out, expected(other), rtol=1e-4, atol=1e-5, err_msg=str(changed))


def test_the_checkpoint_layout_is_the_recorded_one():
  # The names, shapes and bytes of the published layout, recorded while transformers read it
  # (`test_matches_transformers`): an error made alike in the writer and in the reader leaves
  # every other test without transformers passing.
  cfg = qwen3_moe.Qwen3MoeConfig(**CONFIG)
  shapes, tree = jax.tree.flatten(
      jax.eval_shape(lambda: qwen3_moe.init_params(cfg, jax.random.key(0))))
  values = [((np.arange(s.size) * (7 + 2 * n)) % 251 - 125).astype(np.float32).reshape(s.shape) / 64
            for n, s in enumerate(shapes)]
  params = jax.tree.unflatten(tree, values)
  tensors = qwen3_moe.tensors_from_params(params, cfg)
  digest = hashlib.sha256()
  for name, value in sorted(tensors.items()):
    digest.update(f"{name} {value.shape} {value.dtype} ".encode() + value.tobytes())
  assert digest.hexdigest() == RECORDED_LAYOUT
  back = qwen3_moe.params_from_tensors(tensors, cfg)
  for ours, theirs in zip(jax.tree.leaves(back), values, strict=True):
    np.testing.assert_array_equal(ours, theirs)


RECORDED_LAYOUT = "4d7edb5dd8ece1c6b4cf8d07b30ab0707b1b4d1cd1d39e49fd12c1ca294bd51f"


def test_a_config_of_another_variant_is_refused(tmp_path):
  cfg = qwen3_moe.Qwen3MoeConfig(**CONFIG)
  qwen3_moe.save(tmp_path, cfg, _params(cfg))
  assert qwen3_moe.pretrained_config(tmp_path) == cfg
  config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))

  def read(**fields):
    changed = {k: v for k, v in (config | fields).items() if v != "absent"}
    (tmp_path / "config.json").write_text(json.dumps(changed), encoding="utf-8")
    return qwen3_moe.pretrained_config(tmp_path)

  for what, fields in {
      "model_type": {"model_type": "qwen3"}, "hidden_act": {"hidden_act": "gelu"},
      "attention_bias": {"attention_bias": True}, "use_sliding_window": {"use_sliding_window": True},
      "decoder_sparse_step": {"decoder_sparse_step": 2}, "mlp_only_layers": {"mlp_only_layers": [0]},
      "tie_word_embeddings": {"tie_word_embeddings": True},
      "rope_type": {"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e7}},
  }.items():
    with pytest.raises(NotImplementedError, match=what):
      read(**fields)
  with pytest.raises(ValueError, match="rope_theta"):
    read(rope_theta="absent")
  # A file without a field means transformers' default, and the newer place of the base.
  assert read(norm_topk_prob="absent") == dataclasses.replace(cfg, norm_topk_prob=False)
  assert read(head_dim="absent").head_dim == cfg.hidden_size // cfg.num_attention_heads
  assert read(rope_theta="absent", rope_parameters={"rope_theta": 500.0}).rope_theta == 500.0


def test_weights_that_are_not_their_stored_values_are_refused():
  cfg = qwen3_moe.Qwen3MoeConfig(**CONFIG)
  tensors = qwen3_moe.tensors_from_params(_params(cfg), cfg)
  name = "model.layers.0.mlp.experts.0.gate_proj.weight"
  tensors[name] = tensors[name].astype(np.int8)
  with pytest.raises(NotImplementedError, match="w_gate is stored as int8"):
    qwen3_moe.params_from_tensors(tensors, cfg)


def test_every_parameter_is_sharded_and_only_norms_do_not_decay():
  cfg = qwen3_moe.CONFIGS["qwen3-30b-a3b"]
  params = jax.eval_shape(lambda: qwen3_moe.init_params(cfg, jax.random.key(0)))
  specs = parallel.tree_specs(params, qwen3_moe.logical_axes, {"data": 8, "tensor": 1}, fsdp=True)
  for path, spec in jax.tree_util.tree_flatten_with_path(specs)[0]:
    assert "data" in spec, path
    if path[0].key == "layers":
      assert spec[0] is None, path
  kept = {path[-1].key for path, leaf in jax.tree_util.tree_flatten_with_path(params)[0]
          if not qwen3_moe.decays(path, leaf)}
  assert kept == {"attn_norm", "q_norm", "k_norm", "mlp_norm", "final_norm"}
  # The parameter count of the published Qwen3-30B-A3B, 30.53B.
  assert sum(x.size for x in jax.tree.leaves(params)) == cfg.num_params() == 30_532_122_624


def _run(log, *flags):
  # os.environ, not the process environment: see conftest's ROCPROFILER note.
  result = subprocess.run(
      [sys.executable, "-m", "jax_titan.trainer.train", *FLAGS, f"--log_file={log}", *flags],
      capture_output=True, text=True, check=False, cwd=REPO, env=dict(os.environ),
  )
  assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
  return {r["step"]: r for r in records.steps(records.read(log))}, result.stdout


def _validation(log) -> list[float]:
  return [r["loss"] for r in records.events(records.read(log), "eval")]


@pytest.mark.parametrize("flags", [[], ["--no-remat"]], ids=["remat", "without-remat"])
def test_fsdp_matches_data_parallel(flags, tmp_path):
  dp, fsdp = tmp_path / "dp.jsonl", tmp_path / "fsdp.jsonl"
  reference, _ = _run(dp, *flags, "--data_parallel=8", "--eval_every=4", "--eval_batches=1")
  trained, _ = _run(fsdp, *flags, "--eval_every=4", "--eval_batches=1")
  # FSDP sums the gradients in another order than data parallelism, and how a float32 sum
  # rounds depends on the CPU: on some machines the two runs' losses come 1e-5 apart.
  for step in range(4):
    assert trained[step]["loss"] == pytest.approx(reference[step]["loss"], rel=5e-5), step
    assert trained[step]["grad_norm"] == pytest.approx(reference[step]["grad_norm"], rel=1e-4), step
  assert _validation(fsdp) == pytest.approx(_validation(dp), rel=5e-5)


@pytest.mark.parametrize("layout", [["--data_parallel=8"], []], ids=["dp", "fsdp"])
def test_resume_is_exact(layout, tmp_path):
  flags = [*layout, "--checkpoint_every=2"]
  full, _ = _run(tmp_path / "full.jsonl", *flags, f"--checkpoint_dir={tmp_path / 'full'}")
  (tmp_path / "resumed").mkdir()
  shutil.copytree(tmp_path / "full" / "2", tmp_path / "resumed" / "2")
  resumed, out = _run(
      tmp_path / "resumed.jsonl", *flags, f"--checkpoint_dir={tmp_path / 'resumed'}")
  assert "restored step 2" in out
  assert sorted(resumed) == [2, 3]
  for step in (2, 3):
    assert resumed[step]["loss"] == full[step]["loss"], step


def test_starts_from_published_weights_and_from_what_it_saved(tmp_path):
  toy, saved = tmp_path / "checkpoint", tmp_path / "saved"
  cfg = qwen3_moe.Qwen3MoeConfig(**CONFIG)
  params = _params(cfg)
  qwen3_moe.save(toy, cfg, params)
  log = tmp_path / "trained.jsonl"
  trained, _ = _run(log, f"--init_from={toy}", "--eval_every=4", "--eval_batches=1",
                    f"--save_params={saved}")

  # The first step's loss is the checkpoint's on the trainer's first batch.
  windows = np.random.default_rng((0, 0)).integers(0, cfg.vocab_size, (16, 17), dtype=np.int32)
  logits = qwen3_moe.forward(cfg, params, windows[:, :-1], dtype=jnp.float32)
  loss = float(losses.cross_entropy(logits, windows[:, 1:]))
  assert trained[0]["loss"] == pytest.approx(loss, rel=1e-5)

  # --save_params wrote the parameters after the last step: a run from them validates alike.
  again = tmp_path / "again.jsonl"
  _run(again, "--data_parallel=8", f"--init_from={saved}", "--steps=1", "--lr=0",
       "--eval_every=1", "--eval_batches=1")
  assert _validation(again) == pytest.approx(_validation(log), rel=1e-5)
  after = weights.restore_saved(saved)
  assert sorted(after) == ["embed", "final_norm", "layers", "lm_head"]
  assert not np.array_equal(after["embed"], params["embed"])


@pytest.mark.parametrize("flags,error", [
    (["--pipeline_parallel=2"], "qwen3-30b-a3b has no stages"),
    (["--num_stages=2"], "qwen3-30b-a3b has no stages"),
    (["--tensor_parallel=2"], "qwen3-30b-a3b has not run with TP"),
    (["--freeze=embed"], "takes no --freeze"),
    (["--synthetic_warmup=1"], "takes no --synthetic_warmup"),
])
def test_refuses(flags, error):
  args = train.parse_args(["--model=qwen3-30b-a3b", "--data=synthetic", *flags])
  with pytest.raises(NotImplementedError, match=error):
    builders.build(args, jax.devices(), lambda decays=None: optax.sgd(0.0))


def test_refuses_the_tokens_of_another_tokenizer():
  args = train.parse_args(["--model=qwen3-30b-a3b"])
  with pytest.raises(ValueError, match="does not read Llama 3's tokens"):
    builders.build(args, jax.devices(), lambda decays=None: optax.sgd(0.0))
