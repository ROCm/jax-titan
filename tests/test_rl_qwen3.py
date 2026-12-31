"""jax_titan.models.qwen3, the AtomRL actor's own Qwen3: MaxText's and
transformers' model over packed rows, read from and written to the layout
Hugging Face publishes, with first and last layers that stay unquantized."""

import importlib.util

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_titan import ops
from jax_titan.models import qwen3

P = jax.sharding.PartitionSpec

# The model of tests/test_rl_hf.py: two layers and grouped-query attention.
CONFIG = {
    "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "vocab_size": 256,
    "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000.0, "max_position_embeddings": 4096, "attention_bias": False,
    "tie_word_embeddings": False, "torch_dtype": "float32",
}
MAXTEXT_SMALL = {
    "base_emb_dim": 64, "base_mlp_dim": 128, "base_num_query_heads": 4, "base_num_kv_heads": 2,
    "head_dim": 16, "base_num_decoder_layers": 2, "vocab_size": 256, "max_target_length": 32,
    "per_device_batch_size": 1, "dtype": "float32", "weight_dtype": "float32",
    "matmul_precision": "highest",
}


def _packed(lengths, width, seed=0):
  """A row of sequences of `lengths`, then padding; and the sequences."""
  rng = np.random.default_rng(seed)
  sequences = [rng.integers(1, 256, n).astype(np.int32) for n in lengths]
  tokens, positions, segments = (np.zeros((1, width), np.int32) for _ in range(3))
  offset = 0
  for i, seq in enumerate(sequences):
    tokens[0, offset:offset + len(seq)] = seq
    positions[0, offset:offset + len(seq)] = np.arange(len(seq))
    segments[0, offset:offset + len(seq)] = i + 1
    offset += len(seq)
  return (tokens, positions, segments), sequences


@pytest.mark.skipif(importlib.util.find_spec("maxtext") is None, reason="needs the maxtext extra")
@pytest.mark.parametrize("name", ["qwen3-8b", "qwen3-0.6b"])
def test_it_is_maxtexts_qwen3(name):
  from jax_titan.models.adapters import maxtext as mt  # pylint: disable=g-import-not-at-top
  from jax_titan.models.config import AdapterConfig  # pylint: disable=g-import-not-at-top
  from jax_titan.rl import hf  # pylint: disable=g-import-not-at-top

  cfg = mt.config(name, **MAXTEXT_SMALL)
  model = mt.AdapterModel(AdapterConfig("maxtext", name), cfg, mt.mesh(cfg, jax.devices()[:1]))
  (params,) = model.init(0)
  # MaxText's shared output head reads the embedding in bf16 whatever the dtype.
  params = jax.tree_util.tree_map_with_path(
      lambda path, x: (x.astype(jnp.bfloat16).astype(x.dtype)
                       if "token_embedder" in jax.tree_util.keystr(path) else x), params)
  config = {**CONFIG, "tie_word_embeddings": bool(cfg.logits_via_embedding),
            "rms_norm_eps": cfg.normalization_layer_epsilon,
            "rope_theta": float(cfg.rope_max_timescale)}
  native = qwen3.Model(qwen3.config_from_hf(config), dtype=jnp.float32)
  assert native.config.tie_word_embeddings == (name == "qwen3-0.6b")
  ours = qwen3.params_from_hf(native.config,
                              dict(hf.Export(cfg, config).tensors(params, dtype="float32")))

  row, _ = _packed([7, 11, 5], 32)
  want, _ = model.logits(params, *row)
  got, _ = native.logits(ours, *row)
  np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tied", [False, True])
def test_it_is_transformers_qwen3(tied):
  torch = pytest.importorskip("torch")
  transformers = pytest.importorskip("transformers")

  config = {**CONFIG, "tie_word_embeddings": tied}
  model = qwen3.Model(qwen3.config_from_hf(config), dtype=jnp.float32)
  params = model.init(0)
  tensors = dict(model.hf_tensors(params, "float32"))
  assert sorted(tensors) == sorted(qwen3.hf_names(model.config))

  hf_model = transformers.AutoModelForCausalLM.from_config(
      transformers.AutoConfig.for_model(**config), torch_dtype=torch.float32)
  missing, unexpected = hf_model.load_state_dict(
      {k: torch.from_numpy(v.copy()) for k, v in tensors.items()}, strict=False)
  assert not unexpected and missing == (["lm_head.weight"] if tied else [])
  assert (hf_model.lm_head.weight is hf_model.model.embed_tokens.weight) == tied

  tokens = np.random.default_rng(0).integers(1, 256, (2, 12)).astype(np.int32)
  with torch.no_grad():
    want = hf_model(torch.from_numpy(tokens.astype(np.int64))).logits.numpy()
  got, _ = model.logits(params, tokens, np.broadcast_to(np.arange(12), (2, 12)),
                        np.ones((2, 12), np.int32))
  np.testing.assert_allclose(np.asarray(got), want, rtol=1e-4, atol=1e-4)


def test_packed_rows_give_each_sequence_its_own_logits():
  model = qwen3.Model(qwen3.config_from_hf(CONFIG), dtype=jnp.float32)
  params = model.init(0)
  row, sequences = _packed([7, 11, 5], 32)
  logits = jax.jit(model.logits)
  packed, aux = logits(params, *row)
  assert aux is None and packed.dtype == jnp.float32
  offset = 0
  for seq in sequences:
    n = len(seq)
    alone, _ = logits(params, seq[None], np.arange(n)[None], np.ones((1, n), np.int32))
    np.testing.assert_allclose(np.asarray(packed[0, offset:offset + n]), np.asarray(alone[0]),
                               rtol=1e-5, atol=1e-5)
    offset += n


def test_the_heads_gradient_is_that_of_logits_cast_from_the_compute_dtype():
  """The logits are fp32 products of the bf16 activations and head, and their
  gradient goes back in bf16, as that of bf16 logits cast to fp32 does."""
  rng = np.random.default_rng(0)
  h = jnp.asarray(rng.standard_normal((2, 8, 64)), jnp.bfloat16)
  head = jnp.asarray(rng.standard_normal((64, 256)) * 0.1, jnp.bfloat16)
  weights = jnp.asarray(rng.standard_normal((2, 8, 256)), jnp.float32)
  product = jnp.einsum("bse,ev->bsv", h, head, preferred_element_type=jnp.float32)
  np.testing.assert_array_equal(qwen3._head(h, head), product)

  def gradients(logits):
    return jax.grad(lambda h, w: jnp.sum(logits(h, w) * weights), argnums=(0, 1))(h, head)

  got = gradients(qwen3._head)
  want = gradients(lambda h, w: jnp.einsum("bse,ev->bsv", h, w).astype(jnp.float32))
  for g, w in zip(got, want):
    assert g.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(g, np.float32), np.asarray(w, np.float32))


def test_under_fsdp_the_gradient_gathers_weights_and_not_activations():
  """With the activations kept on the batch's devices after the embedding and
  after each layer, FSDP's gradient moves no activations between devices."""
  devices = jax.devices()
  if len(devices) < 2:
    pytest.skip("needs more than one device")
  mesh = jax.sharding.Mesh(np.asarray(devices), ("data",))
  rows = jax.sharding.NamedSharding(mesh, P("data"))
  model = qwen3.Model(qwen3.config_from_hf(CONFIG),
                      constrain=lambda h: jax.lax.with_sharding_constraint(h, rows))
  params = model.init(0, model.shardings(mesh, fsdp=True))
  rng = np.random.default_rng(0)
  n, width = 2 * len(devices), 64
  inputs = [jax.device_put(x, rows) for x in (
      rng.integers(1, 256, (n, width)).astype(np.int32),
      np.tile(np.arange(width, dtype=np.int32), (n, 1)), np.ones((n, width), np.int32))]
  hlo = jax.jit(jax.grad(lambda p: model.logits(p, *inputs)[0].mean())).lower(
      params).compile().as_text()
  assert " all-to-all(" not in hlo


def test_a_checkpoint_round_trips_through_the_published_layout(tmp_path):
  from jax_titan.rl import hf  # pylint: disable=g-import-not-at-top

  model = qwen3.Model(qwen3.config_from_hf(CONFIG))
  shardings = model.shardings(jax.sharding.Mesh(np.asarray(jax.devices()), ("data",)))
  # FSDP over the 8 devices, never along the stacked layers.
  assert shardings["layers"]["w_gate"].spec == P(None, "data")
  assert shardings["embed"].spec == P("data")
  params = model.init(0, shardings)

  hf.write_safetensors(tmp_path, model.hf_tensors(params, "float32"), max_shard_bytes=64 << 10)
  loaded = model.load(tmp_path, shardings)
  for want, got, sharding in zip(jax.tree.leaves(params), jax.tree.leaves(loaded),
                                 jax.tree.leaves(shardings)):
    assert got.dtype == jnp.float32 and got.sharding == sharding
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

  # In bf16, the fp32 weights rounded to nearest even, as the host rounds them.
  bf16 = dict(model.hf_tensors(params))
  for name, value in model.hf_tensors(params, "float32"):
    assert str(bf16[name].dtype) == "bfloat16"
    np.testing.assert_array_equal(bf16[name].view(np.uint16),
                                  value.astype(bf16[name].dtype).view(np.uint16))

  # A tensor the model has no parameter for is refused.
  tensors = dict(model.hf_tensors(params, "float32"))
  tensors["model.layers.0.mlp.experts.0.down_proj.weight"] = tensors["model.norm.weight"]
  with pytest.raises(ValueError, match="unexpected .*experts"):
    qwen3.params_from_hf(model.config, tensors)


@pytest.mark.parametrize("change, refused", [
    ({"model_type": "qwen3_moe"}, "model_type 'qwen3_moe'"),
    ({"use_sliding_window": True}, "use_sliding_window"),
    ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rope_type 'yarn'"),
    ({"attention_bias": True}, "attention_bias"),
])
def test_a_config_it_does_not_compute_is_refused(change, refused):
  with pytest.raises(NotImplementedError, match=refused):
    qwen3.config_from_hf({**CONFIG, **change})


def test_rope_parameters_give_the_rope_theta():
  config = {k: v for k, v in CONFIG.items() if k != "rope_theta"}
  config["rope_parameters"] = {"rope_type": "default", "rope_theta": 5e5}
  assert qwen3.config_from_hf(config).rope_theta == 5e5


def test_the_unquantized_layers_stay_out_of_the_region():
  """With the first and the last of three layers kept, the middle one alone
  takes the recipe, though all three have the same shapes."""
  cfg = qwen3.config_from_hf({**CONFIG, "hidden_size": 128, "intermediate_size": 256,
                              "num_hidden_layers": 3, "num_attention_heads": 2,
                              "num_key_value_heads": 1, "head_dim": 128})
  params = qwen3.Model(cfg).init(0)
  tokens = np.random.default_rng(0).integers(1, 256, (1, 128)).astype(np.int32)
  row = (tokens, np.arange(128)[None], np.ones((1, 128), np.int32))

  def run(recipe=None, unquantized_layers=(0, 0)):
    model = qwen3.Model(cfg, unquantized_layers=unquantized_layers)
    ops.reset_selections()
    with ops.policy(ops.Policy(recipe=recipe, default_region=model.default_region)):
      logits, _ = jax.jit(lambda p, *r: model.logits(p, *r))(params, *row)
    return np.asarray(logits), {(s.op, s.name, s.recipe) for s in ops.selections()
                                if s.op in ("linear", "swiglu")}

  plain, _ = run()
  every, _ = run("fp8_block")
  kept, calls = run("fp8_block", (1, 1))
  assert calls == {("linear", None, None), ("swiglu", None, None),
                   ("swiglu", "mlp", "fp8_block")} | {
                       ("linear", f"attn.{n}", "fp8_block") for n in "qkvo"}
  assert not np.array_equal(kept, plain) and not np.array_equal(kept, every)
  np.testing.assert_array_equal(run("fp8_block", (3, 0))[0], plain)
  with pytest.raises(ValueError, match="unquantized_layers"):
    qwen3.Model(cfg, unquantized_layers=(2, 2))
