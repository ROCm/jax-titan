"""The MaxText adapter's forward of packed rows, the one RL training takes: each
sequence of a row gets the logits it gets alone."""

import importlib.util

import numpy as np
import pytest

from jax_titan.models.config import AdapterConfig

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("maxtext") is None, reason="needs the maxtext extra"
)

SMALL = {
    "base_emb_dim": 64, "base_mlp_dim": 128, "base_num_query_heads": 4, "base_num_kv_heads": 2,
    "head_dim": 16, "base_num_decoder_layers": 2, "vocab_size": 256, "max_target_length": 32,
    "per_device_batch_size": 1, "dtype": "float32", "weight_dtype": "float32",
    "matmul_precision": "highest",
}
MODELS = {
    "llama3.1-8b": {},
    "qwen3-8b": {},
    "qwen3-30b-a3b": {"base_moe_mlp_dim": 96, "num_experts": 8, "num_experts_per_tok": 2,
                      "load_balance_loss_weight": 0.01},
}


def _model(name):
  import jax  # pylint: disable=g-import-not-at-top
  from jax_titan.models.adapters import maxtext as mt  # pylint: disable=g-import-not-at-top

  cfg = mt.config(name, **{**SMALL, **MODELS[name]})
  return mt.AdapterModel(AdapterConfig("maxtext", name), cfg, mt.mesh(cfg, jax.devices()[:1]))


@pytest.mark.parametrize("name", list(MODELS))
def test_packed_rows_give_each_sequence_its_own_logits(name):
  import jax  # pylint: disable=g-import-not-at-top
  import jax.numpy as jnp  # pylint: disable=g-import-not-at-top

  model = _model(name)
  (params,) = model.init(0)
  rng = np.random.default_rng(0)
  lengths, width = [7, 11, 5], 32
  sequences = [rng.integers(1, 256, n) for n in lengths]
  tokens = np.zeros(width, np.int32)
  positions = np.zeros(width, np.int32)
  segments = np.zeros(width, np.int32)
  offset = 0
  for i, seq in enumerate(sequences):
    tokens[offset:offset + len(seq)] = seq
    positions[offset:offset + len(seq)] = np.arange(len(seq))
    segments[offset:offset + len(seq)] = i + 1
    offset += len(seq)

  logits = jax.jit(model.logits)
  packed, balance = logits(params, tokens[None], positions[None], segments[None])
  assert (balance is None) == ("moe" not in name and "a3b" not in name)
  offset = 0
  for seq in sequences:
    n = len(seq)
    alone, _ = logits(params, seq[None].astype(np.int32), np.arange(n)[None], np.ones((1, n)))
    np.testing.assert_allclose(np.asarray(packed[0, offset:offset + n]), np.asarray(alone[0]),
                               rtol=1e-5, atol=1e-5)
    offset += n

  # The training loss is still the mean cross-entropy of these logits, and the load balance.
  (loss_fn,) = model.stage_fns()
  batch = rng.integers(1, 256, (2, 16)).astype(np.int32)
  full, balance = logits(params, batch[:, :-1], np.broadcast_to(np.arange(15), (2, 15)),
                         np.ones((2, 15)))
  ce = -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(full.astype(jnp.float32)),
                                     batch[:, 1:, None], axis=-1))
  want = ce + (0.0 if balance is None else balance)
  np.testing.assert_allclose(float(loss_fn(params, batch[:, :-1], batch[:, 1:])), float(want),
                             rtol=1e-5)
