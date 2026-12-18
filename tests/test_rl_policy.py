"""jax_titan.rl.policy on a small model of packed rows, over 8 CPU devices.

The model mixes each token with those before it in its own segment, so any
leak between the sequences of a row, or misplaced position, changes its
log-probs.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_titan.rl import losses
from jax_titan.rl import optim
from jax_titan.rl import packing
from jax_titan.rl import policy as policy_lib

VOCAB, DIM, WIDTH = 32, 16, 24


def toy_logits(params, tokens, positions, segments):
  x = params["embed"][tokens] + params["pos"][positions]
  length = tokens.shape[1]
  causal = jnp.arange(length)[:, None] >= jnp.arange(length)[None, :]
  same = (segments[:, :, None] == segments[:, None, :]) & causal[None]
  weights = same / jnp.sum(same, axis=-1, keepdims=True)
  h = jnp.tanh(jnp.einsum("rqk,rkd->rqd", weights, x) @ params["w"])
  return h @ params["out"], None


def _params(mesh, seed=0):
  rng = np.random.default_rng(seed)
  params = {"embed": rng.standard_normal((VOCAB, DIM)), "pos": rng.standard_normal((WIDTH, DIM)),
            "w": rng.standard_normal((DIM, DIM)) / 4, "out": rng.standard_normal((DIM, VOCAB)) / 4}
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  return {k: jax.device_put(np.asarray(v, np.float32), replicated) for k, v in params.items()}


def _mesh():
  return jax.sharding.Mesh(np.asarray(jax.devices()), ("data",))


def _policy(mesh, budget=64, **kwargs):
  config = {"learning_rate": 1e-2, "weight_decay": 0.01, "max_grad_norm": 1.0,
            "lr_warmup_steps": 2}
  n = mesh.shape["data"]
  buckets = packing.ladder(WIDTH, budget, n_devices=n, align=8)
  return policy_lib.Policy(toy_logits, _params(mesh), mesh, optimizer_config=config,
                           buckets=buckets, budget=budget, **kwargs)


def _batch(seed=1, batch=10):
  rng = np.random.default_rng(seed)
  lengths = rng.integers(3, WIDTH + 1, batch)
  prompt = np.minimum(lengths - 1, rng.integers(1, 6, batch))
  ids = rng.integers(1, VOCAB, (batch, WIDTH))
  mask = (np.arange(WIDTH)[None, :] >= (WIDTH - lengths)[:, None]).astype(np.int64)
  ids = np.where(mask == 1, ids, 0)
  # Index j predicts token j + 1: a response token after the prompt.
  response = (np.arange(1, WIDTH)[None, :] >= (WIDTH - lengths + prompt)[:, None]).astype(np.float32)
  return ids, mask, response, lengths


def _alone(params, ids, lengths, temperature):
  """Each sequence's log-probs from a forward of it alone, in the batch layout."""
  out = np.zeros((ids.shape[0], WIDTH - 1), np.float32)
  for b, n in enumerate(lengths):
    seq = ids[b, WIDTH - n:]
    logits, _ = toy_logits(params, seq[None], np.arange(n)[None], np.ones((1, n), np.int32))
    lp = losses.token_log_probs(logits[0, :-1], seq[1:], temperature)
    out[b, WIDTH - n:] = np.asarray(lp)
  return out


def test_log_probs_are_each_sequence_alone():
  mesh = _mesh()
  policy = _policy(mesh)
  ids, mask, _, lengths = _batch()
  got = policy.log_probs(ids, mask, temperature=0.9, entropy=True)
  np.testing.assert_allclose(got["log_probs"], _alone(policy.params, ids, lengths, 0.9),
                             rtol=1e-5, atol=1e-6)
  predicted = np.arange(WIDTH - 1)[None, :] >= (WIDTH - lengths)[:, None]
  assert (got["entropy"][predicted] > 0).all() and (got["entropy"][~predicted] == 0).all()


def _train_batch(policy, ids, mask, response, seed=2):
  rng = np.random.default_rng(seed)
  old = policy.log_probs(ids, mask)["log_probs"]
  return {"input_ids": ids, "attention_mask": mask, "response_mask": response,
          "old_log_probs": old, "advantages": rng.standard_normal(ids.shape[0]).astype(np.float32),
          "ref_log_probs": old + 0.1 * rng.standard_normal(old.shape).astype(np.float32)}


@pytest.mark.parametrize("algorithm,cfg", [
    ("grpo", {"loss_agg_mode": "token-mean", "grpo": {"kl_coeff": 0.01}, "kl_penalty": "low_var_kl"}),
    ("grpo", {"loss_agg_mode": "seq-mean-token-mean"}),
    ("dapo", {"dapo": {"clip_ratio_c": 3.0}}),
])
def test_a_step_does_not_depend_on_the_micro_batches(algorithm, cfg):
  """With the batch's own token and sequence counts, the summed micro-batch
  gradients are the whole batch's."""
  mesh = _mesh()
  ids, mask, response, _ = _batch()
  loss_fn = losses.PolicyLoss.from_algo_config(algorithm, cfg)
  results = []
  for budget in (24, 64, 400):
    policy = _policy(mesh, budget=budget)
    batch = _train_batch(policy, ids, mask, response)
    metrics = policy.train_step(batch, loss_fn, batch_num_tokens=response.sum(),
                                global_batch_size=ids.shape[0])
    results.append((metrics, jax.device_get(policy.params)))
  assert results[0][0]["micro_batches"] > results[1][0]["micro_batches"] > 1
  assert results[2][0]["micro_batches"] == 1
  for metrics, params in results[:2]:
    np.testing.assert_allclose(metrics["loss"], results[2][0]["loss"], rtol=1e-5)
    np.testing.assert_allclose(metrics["grad_norm"], results[2][0]["grad_norm"], rtol=1e-5)
    for name in ("ppo_kl_tok", "ppo_kl_sum"):
      np.testing.assert_allclose(metrics[name], results[2][0][name], rtol=1e-5, atol=1e-6)
    for name, value in params.items():
      np.testing.assert_allclose(value, results[2][1][name], rtol=1e-5, atol=1e-6)


def test_the_step_is_the_whole_batch_loss_and_adamw():
  """One step equals AdamW, clipped, on the gradient of the loss of the whole
  batch laid out a sequence per row."""
  mesh = _mesh()
  policy = _policy(mesh, budget=48)
  ids, mask, response, lengths = _batch()
  batch = _train_batch(policy, ids, mask, response)
  loss_fn = losses.PolicyLoss.from_algo_config("grpo", {"loss_agg_mode": "token-mean"})
  start = jax.device_get(policy.params)
  metrics = policy.train_step(batch, loss_fn, temperature=0.9, batch_num_tokens=response.sum())

  def whole(params):
    lp = jnp.zeros((ids.shape[0], WIDTH - 1))
    for b, n in enumerate(lengths):
      seq = ids[b, WIDTH - n:]
      logits, _ = toy_logits(params, seq[None], np.arange(n)[None], np.ones((1, n), np.int32))
      lp = lp.at[b, WIDTH - n:].set(losses.token_log_probs(logits[0, :-1], seq[1:], 0.9))
    arrays = {"mask": response, "old_log_probs": batch["old_log_probs"],
              "advantages": batch["advantages"][:, None], "ref_log_probs": batch["ref_log_probs"],
              "batch_num_tokens": response.sum()}
    return loss_fn(lp, arrays)

  (loss, _), grads = jax.value_and_grad(whole, has_aux=True)(start)
  optimizer = optim.adamw({"learning_rate": 1e-2, "weight_decay": 0.01})
  want, _, norm = optim.apply_update(optimizer, start, optimizer.init(start), grads,
                                     policy.schedule(0), 1.0)
  np.testing.assert_allclose(metrics["loss"], float(loss), rtol=1e-5)
  np.testing.assert_allclose(metrics["grad_norm"], float(norm), rtol=1e-5)
  for name, value in jax.device_get(policy.params).items():
    np.testing.assert_allclose(value, want[name], rtol=1e-5, atol=1e-6)
  # The rate reported is the next step's, as AtomRL reports it.
  assert metrics["lr"] == policy.schedule(1) and policy.step == 1


def test_reference_stays_and_a_non_finite_step_is_skipped():
  mesh = _mesh()
  policy = _policy(mesh)
  ids, mask, response, _ = _batch()
  start = policy.log_probs(ids, mask)["log_probs"]
  loss_fn = losses.PolicyLoss.from_algo_config("grpo", {})
  batch = _train_batch(policy, ids, mask, response)
  policy.train_step(batch, loss_fn)
  assert not np.allclose(policy.log_probs(ids, mask)["log_probs"], start)
  np.testing.assert_array_equal(policy.log_probs(ids, mask, reference=True)["log_probs"], start)

  before = jax.device_get(policy.params)
  count = int(policy.opt_state.count)
  batch["advantages"] = batch["advantages"].copy()
  batch["advantages"][0] = np.inf
  metrics = policy.train_step(batch, loss_fn)
  assert not np.isfinite(metrics["grad_norm"])
  for name, value in jax.device_get(policy.params).items():
    np.testing.assert_array_equal(value, before[name])
  assert int(policy.opt_state.count) == count and policy.step == 2


def test_save_and_restore(tmp_path):
  mesh = _mesh()
  ids, mask, response, _ = _batch()
  loss_fn = losses.PolicyLoss.from_algo_config("dapo", {})
  policy = _policy(mesh)
  batch = _train_batch(policy, ids, mask, response)
  policy.train_step(batch, loss_fn)
  policy.save(tmp_path / "step_1")

  restored = _policy(mesh)
  restored.restore(tmp_path / "step_1")
  assert restored.step == 1
  for a, b in zip(jax.tree.leaves(jax.device_get(restored.opt_state)),
                  jax.tree.leaves(jax.device_get(policy.opt_state))):
    np.testing.assert_array_equal(a, b)
  want, got = policy.train_step(batch, loss_fn), restored.train_step(batch, loss_fn)
  assert got == want


def test_refuses_a_batch_out_of_layout():
  mesh = _mesh()
  policy = _policy(mesh)
  ids, mask, response, _ = _batch()
  batch = _train_batch(policy, ids, mask, response)
  with pytest.raises(ValueError, match="response_mask is"):
    policy.train_step({**batch, "response_mask": np.pad(response, ((0, 0), (1, 0)))},
                      losses.PolicyLoss.from_algo_config("grpo", {}))
  with pytest.raises(ValueError, match="split over the 8 devices"):
    policy_lib.Policy(toy_logits, _params(mesh), mesh, optimizer_config={},
                      buckets=[packing.Bucket(4, 8)], budget=32)
