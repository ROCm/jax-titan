"""The policy losses of jax_titan.rl.losses against AtomRL's, which they port.

Each case runs AtomRL's `AtomActorWorker._policy_loss_fn` on a micro-batch in
fp32 on CPU, and `PolicyLoss` on the same arrays, and compares the loss, its
gradient in the token log-probs and the metrics the driver reduces. Those cases
need torch and AtomRL and are skipped without them; the packed layout is checked
against the per-sequence one without either.
"""

import copy
import types
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_titan.rl import losses

ROWS, LENGTH = 6, 12

# name -> (algorithm, AtomRL's algorithm config): every reduction and clip the actor has.
ALGORITHMS = {
    "grpo-token-mean": ("grpo", {"grpo": {"clip_ratio": 0.2}, "loss_agg_mode": "token-mean"}),
    "grpo-seq-mean-token-sum": (
        "grpo", {"loss_agg_mode": "seq-mean-token-sum", "clip_ratio_high": 0.3}),
    "grpo-seq-mean-token-sum-norm": ("grpo", {"grpo": {"loss_agg_mode": "seq-mean-token-sum-norm"}}),
    "grpo-seq-mean-token-mean": ("grpo", {"loss_agg_mode": "seq-mean-token-mean"}),
    "dapo": ("dapo", {"dapo": {"clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "clip_ratio_c": 3.0}}),
    "dapo-without-dual-clip": ("dapo", {"dapo": {"clip_ratio_c": 0.0}, "loss_agg_mode": "seq-mean-token-sum"}),
    "ppo": ("ppo", {"ppo": {"clip_ratio": 0.15}, "loss_agg_mode": "seq-mean-token-mean"}),
}
# name -> algorithm.kl_penalty, for a reference KL in the loss.
KL = {"no-kl": None, "k1": "kl", "k2": "mse", "k3": "low_var_kl"}


def _batch(seed, per_token_advantages=False):
  """A micro-batch in AtomRL's layout: log-probs and the arrays the loss reads."""
  rng = np.random.default_rng(seed)
  lp = (-np.abs(rng.standard_normal((ROWS, LENGTH))) - 0.05).astype(np.float32)
  mask = (rng.random((ROWS, LENGTH)) < 0.7).astype(np.float32)
  mask[0] = 0  # a sequence without response tokens
  mask[1] = 1
  ref = lp + 0.5 * rng.standard_normal(lp.shape)
  # Log-ratios where the clamps of the reference KL bind: at 10 for each estimator, at 20.
  ref[2, :3] += 12.0
  ref[3, 0] += 25.0
  arrays = {
      "mask": mask,
      # Ratios on both sides of the clip range.
      "old_log_probs": lp + 0.3 * rng.standard_normal(lp.shape),
      "advantages": rng.standard_normal((ROWS, LENGTH) if per_token_advantages else (ROWS,)),
      "ref_log_probs": ref,
      "rollout_log_probs": lp + 0.2 * rng.standard_normal(lp.shape),
      "rollout_is_weights": np.exp(0.2 * rng.standard_normal(lp.shape)),
  }
  return lp, {k: np.asarray(v, np.float32) for k, v in arrays.items()}


def _config(case, kl):
  algorithm, cfg = ALGORITHMS[case]
  cfg = copy.deepcopy(cfg)
  if KL[kl] is not None:
    cfg.setdefault(algorithm, {})["kl_coeff"] = 0.05
    cfg["kl_penalty"] = KL[kl]
  return algorithm, cfg


def _atomrl_loss(lp, arrays, meta):
  """AtomRL's loss, its gradient in `lp` and its metrics."""
  torch = pytest.importorskip("torch")
  actor_worker = pytest.importorskip("atomrl.workers.actor_worker")
  score_centering = pytest.importorskip("atomrl.algorithms.score_centering")
  token_lp = torch.tensor(lp, requires_grad=True)
  data = {("response_mask" if k == "mask" else k): torch.tensor(v) for k, v in arrays.items()}
  worker = types.SimpleNamespace(
      _pol_meta=meta, _sc=score_centering.NO_SCORE_CENTERING, _engine=None,
      _mismatch_metrics=actor_worker.AtomActorWorker._mismatch_metrics)
  loss, metrics = actor_worker.AtomActorWorker._policy_loss_fn(worker, {"log_probs": token_lp}, data)
  loss.backward()
  return float(loss.detach()), token_lp.grad.numpy(), metrics


def _jax_batch(arrays, **scalars):
  batch = {k: jnp.asarray(v) for k, v in arrays.items()}
  if batch["advantages"].ndim == 1:
    batch["advantages"] = batch["advantages"][:, None]
  batch.update({k: jnp.asarray(v, jnp.float32) for k, v in scalars.items()})
  return batch


@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("kl", list(KL))
@pytest.mark.parametrize("case", list(ALGORITHMS))
def test_policy_loss_matches_atomrl(case, kl, dp_size):
  lp, arrays = _batch(seed=zlib.crc32(f"{case}/{kl}/{dp_size}".encode()),
                      per_token_advantages=dp_size == 2)
  algorithm, cfg = _config(case, kl)
  # A micro-batch of a larger batch: the global counts exceed its own.
  bnt = int(arrays["mask"].sum() * 1.5) * dp_size
  gbs = 2 * ROWS * dp_size
  meta = {"algorithm": algorithm, "algo_config": cfg, "batch_num_tokens": bnt,
          "dp_size": dp_size, "global_batch_size": gbs}
  want_loss, want_grad, want_metrics = _atomrl_loss(lp, arrays, meta)

  loss_fn = losses.PolicyLoss.from_algo_config(algorithm, cfg, dp_size=dp_size)
  batch = _jax_batch(arrays, batch_num_tokens=bnt, global_batch_size=gbs)
  (loss, metrics), grad = jax.value_and_grad(loss_fn, has_aux=True)(jnp.asarray(lp), batch)

  np.testing.assert_allclose(float(loss), want_loss, rtol=2e-6, atol=1e-7)
  np.testing.assert_allclose(np.asarray(grad), want_grad, rtol=1e-5, atol=1e-8)
  assert set(metrics) == set(want_metrics)
  for name, want in want_metrics.items():
    np.testing.assert_allclose(float(metrics[name]), want, rtol=1e-5, atol=1e-6, err_msg=name)


@pytest.mark.parametrize("case", ["grpo-token-mean", "grpo-seq-mean-token-mean", "dapo", "ppo"])
def test_policy_loss_matches_atomrl_with_local_counts(case):
  """Without the controller's global counts, both reduce over the micro-batch."""
  lp, arrays = _batch(seed=7)
  del arrays["rollout_is_weights"], arrays["rollout_log_probs"]
  algorithm, cfg = _config(case, "k3")
  want_loss, want_grad, want_metrics = _atomrl_loss(lp, arrays, {"algorithm": algorithm,
                                                                 "algo_config": cfg})
  loss_fn = losses.PolicyLoss.from_algo_config(algorithm, cfg)
  (loss, metrics), grad = jax.value_and_grad(loss_fn, has_aux=True)(
      jnp.asarray(lp), _jax_batch(arrays))
  np.testing.assert_allclose(float(loss), want_loss, rtol=2e-6, atol=1e-7)
  np.testing.assert_allclose(np.asarray(grad), want_grad, rtol=1e-5, atol=1e-8)
  assert set(metrics) == set(want_metrics) == {"loss", "ppo_kl_sum", "ppo_kl_tok"}


def _pack(arrays, lp, rows, length, rng):
  """The sequences of a per-sequence batch laid out in `rows` rows of `length`,
  several to a row in a random order, with the sequence of each position. The
  positions between them hold finite junk under a zero mask."""
  order = rng.permutation(ROWS)
  ids = np.zeros((rows, length), np.int32)
  index = np.full((rows, length), -1)
  row, offset = 0, 0
  for b in order:
    if offset + LENGTH > length:
      row, offset = row + 1, 0
    ids[row, offset:offset + LENGTH] = b
    index[row, offset:offset + LENGTH] = b * LENGTH + np.arange(LENGTH)
    offset += LENGTH + int(rng.integers(0, 3))
  assert row < rows
  taken = index >= 0

  def lay(x):
    flat = np.broadcast_to(x, (ROWS, LENGTH)).reshape(-1)
    junk = rng.standard_normal((rows, length)).astype(x.dtype)
    return np.where(taken, flat[np.maximum(index, 0)], junk)

  packed = {k: lay(v if v.ndim == 2 else v[:, None]) for k, v in arrays.items()}
  packed["mask"] = np.where(taken, packed["mask"], 0).astype(np.float32)
  return lay(lp), packed, ids, index


@pytest.mark.parametrize("kl", ["no-kl", "k3"])
@pytest.mark.parametrize("case", list(ALGORITHMS))
def test_packed_layout_matches_per_sequence_layout(case, kl):
  rng = np.random.default_rng(3)
  lp, arrays = _batch(seed=11)
  algorithm, cfg = _config(case, kl)
  scalars = {"batch_num_tokens": arrays["mask"].sum() * 2, "global_batch_size": 3 * ROWS}
  loss_fn = losses.PolicyLoss.from_algo_config(algorithm, cfg)
  value_and_grad = jax.value_and_grad(loss_fn, has_aux=True)
  (want_loss, want_metrics), want_grad = value_and_grad(jnp.asarray(lp),
                                                        _jax_batch(arrays, **scalars))

  packed_lp, packed, ids, index = _pack(arrays, lp, rows=3, length=3 * LENGTH + 4, rng=rng)
  (loss, metrics), grad = value_and_grad(
      jnp.asarray(packed_lp), _jax_batch(packed, **scalars), rows=(jnp.asarray(ids), ROWS),
      seq_len=LENGTH)

  np.testing.assert_allclose(float(loss), float(want_loss), rtol=1e-6, atol=1e-8)
  grad = np.asarray(grad)
  np.testing.assert_allclose(grad[index >= 0], np.asarray(want_grad).reshape(-1)[index[index >= 0]],
                             rtol=1e-5, atol=1e-9)
  np.testing.assert_array_equal(grad[index < 0], 0)
  for name, want in want_metrics.items():
    np.testing.assert_allclose(float(metrics[name]), float(want), rtol=1e-5, atol=1e-6,
                               err_msg=name)


def test_token_log_probs_and_entropy_match_atomrl():
  torch = pytest.importorskip("torch")
  packing = pytest.importorskip("atomrl.engine.training.packing")
  rng = np.random.default_rng(0)
  lengths = [5, 9, 3]
  logits = rng.standard_normal((sum(lengths), 32)).astype(np.float32) * 3
  ids = rng.integers(0, 32, sum(lengths))
  cu = np.concatenate([[0], np.cumsum(lengths)])
  want_lp = packing.packed_token_log_probs(torch.tensor(logits), torch.tensor(ids),
                                           torch.tensor(cu), temperature=0.7).numpy()
  want_ent = packing.packed_token_entropy(torch.tensor(logits), torch.tensor(cu),
                                          temperature=0.7).numpy()
  # Position j of a sequence predicts token j + 1; a sequence's last position predicts none.
  last = cu[1:] - 1
  keep = np.setdiff1d(np.arange(sum(lengths)), last)
  targets = np.roll(ids, -1)
  got_lp = losses.token_log_probs(jnp.asarray(logits), jnp.asarray(targets), 0.7)
  got_ent = losses.token_entropy(jnp.asarray(logits), jnp.asarray(0.7))
  np.testing.assert_allclose(np.asarray(got_lp)[keep], want_lp, rtol=1e-6, atol=1e-6)
  # Both compute the entropy as the difference of two terms near max|z|, about 17 here,
  # where a float32 ulp is about 2e-6; each library's rounding of them varies by CPU.
  np.testing.assert_allclose(np.asarray(got_ent)[keep], want_ent, rtol=1e-6, atol=1e-5)


def test_token_log_probs_over_atoms_vocabulary_match_atomrl(monkeypatch):
  """With AtomRL's sampled_logprob_vocab_size, as for an ATOM rollout, both score
  over the tokenizer's columns alone."""
  torch = pytest.importorskip("torch")
  packing = pytest.importorskip("atomrl.engine.training.packing")
  rng = np.random.default_rng(1)
  lengths = [5, 9, 3]
  logits = rng.standard_normal((sum(lengths), 32)).astype(np.float32) * 3
  ids = rng.integers(0, 24, sum(lengths))
  cu = np.concatenate([[0], np.cumsum(lengths)])
  monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "24")
  packing.reset_env_cache()
  try:
    want = packing.packed_token_log_probs(torch.tensor(logits), torch.tensor(ids),
                                          torch.tensor(cu), temperature=0.7).numpy()
  finally:
    monkeypatch.delenv("ATOMRL_TRAIN_VOCAB_MASK")
    packing.reset_env_cache()
  keep = np.setdiff1d(np.arange(sum(lengths)), cu[1:] - 1)
  targets = jnp.asarray(np.roll(ids, -1))
  got = losses.token_log_probs(jnp.asarray(logits), targets, 0.7, vocab_size=24)
  np.testing.assert_allclose(np.asarray(got)[keep], want, rtol=1e-6, atol=1e-6)
  every_column = losses.token_log_probs(jnp.asarray(logits), targets, 0.7)
  assert not np.allclose(np.asarray(every_column)[keep], want)
  with pytest.raises(ValueError, match="exceeds the logits' width 32"):
    losses.token_log_probs(jnp.asarray(logits), targets, vocab_size=33)


def test_refusals():
  with pytest.raises(NotImplementedError, match="score_centering"):
    losses.PolicyLoss.from_algo_config("grpo", {"score_centering": {"enabled": True}})
  with pytest.raises(ValueError, match="loss_agg_mode"):
    losses.PolicyLoss.from_algo_config("grpo", {"loss_agg_mode": "seq-sum"})
  with pytest.raises(ValueError, match="kl_penalty"):
    losses.PolicyLoss.from_algo_config("grpo", {"grpo": {"kl_coeff": 0.1}, "kl_penalty": "full"})
  lp, arrays = _batch(seed=0)
  loss_fn = losses.PolicyLoss.from_algo_config("dapo", {}, dp_size=2)
  with pytest.raises(ValueError, match="batch_num_tokens is required"):
    loss_fn(jnp.asarray(lp), _jax_batch(arrays))


def test_settings_resolve_as_the_actor_resolves_them():
  cfg = {"grpo": {"clip_ratio": 0.1, "clip_ratio_high": None}, "clip_ratio_high": 0.4,
         "loss_agg_mode": "seq-mean-token-mean", "kl_penalty": "k3",
         "dapo": {"clip_ratio_c": 2.0, "kl_coeff": 0.3}}
  grpo = losses.PolicyLoss.from_algo_config("GRPO", cfg)
  # A key the algorithm's section sets to None falls to the actor's default, not the shared key.
  assert (grpo.clip_low, grpo.clip_high, grpo.clip_ratio_c) == (0.1, 0.28, 0.0)
  assert (grpo.loss_agg_mode, grpo.kl_coeff) == ("seq-mean-token-mean", 0.0)
  dapo = losses.PolicyLoss.from_algo_config("dapo", cfg)
  assert (dapo.clip_low, dapo.clip_high, dapo.clip_ratio_c) == (0.2, 0.4, 2.0)
  assert (dapo.kl_coeff, dapo.kl_type) == (0.3, "k3")
