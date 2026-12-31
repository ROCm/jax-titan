"""The policy losses of AtomRL's actor, in `jnp`.

What `AtomActorWorker._policy_loss_fn` (atomrl/workers/actor_worker.py) computes
with its helpers (atomrl/algorithms/loss_functions.py) at ROCm/ATOM fd34c4eba:
GRPO's and DAPO's asymmetric dual clip, the clipped policy gradient of every
other algorithm, the `agg_loss` reductions over the global token and sequence
counts, the reference KL of the k1, k2 and k3 estimators, the rollout importance
weights the driver computes, and the diagnostics the driver reduces, returned as
sums with their counts. tests/test_rl_losses.py holds the two to the same values
and gradients in fp32.

Every function takes AtomRL's layout, `[rows, tokens]` with a row per sequence.
A packed layout, several sequences in a row (`jax_titan.rl.packing`), passes
`rows=(ids, count)` instead: the sequence of each token, numbered below the
static `count`, over which the per-sequence reductions sum in place of the last
axis. Such a layout no longer has the padded length less one that
`seq-mean-token-sum-norm` divides by, so it passes it as `seq_len`.

The same AtomRL function also serves score centering, SFT and a cross-entropy
fallback; `PolicyLoss` refuses the first and has no form for the others.
"""

from collections.abc import Mapping
import dataclasses
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

LOSS_AGG_MODES = (
    "token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm", "seq-mean-token-mean")
# algorithm.kl_penalty -> the estimator of the reference KL in the loss.
_REFERENCE_KL_TYPES = {
    "kl": "k1", "k1": "k1", "mse": "k2", "k2": "k2", "low_var_kl": "k3", "k3": "k3"}
# The algorithms whose loss is the asymmetric dual clip; any other takes the clipped
# policy gradient.
DUAL_CLIP = ("grpo", "dapo")


def masked_sum(values, mask, axis=None):
  """The sum of `values` where `mask` is set; values outside it, NaN among them,
  count as 0."""
  return jnp.sum(jnp.where(mask.astype(bool), values, 0) * mask, axis=axis)


def _row_sum(x, rows):
  """`x` summed per sequence: along the last axis, or by `rows`' ids."""
  if rows is None:
    return jnp.sum(x, axis=-1)
  ids, count = rows
  return jax.ops.segment_sum(x.reshape(-1), ids.reshape(-1), num_segments=count)


def agg_loss(loss_mat, loss_mask, loss_agg_mode: str, dp_size: int = 1, batch_num_tokens=None,
             global_batch_size=None, *, rows=None, seq_len=None):
  """Token losses reduced as `loss_agg_mode` says, over the global token count
  (`token-mean`) or sequence count (the `seq-mean-*` modes), times `dp_size`
  for the average a data-parallel gradient takes. Without a global count, the
  local one, which only `dp_size == 1` allows."""
  if loss_agg_mode == "token-mean":
    if batch_num_tokens is None:
      if dp_size > 1:
        raise ValueError("batch_num_tokens is required when dp_size > 1")
      batch_num_tokens = jnp.sum(loss_mask)
    return masked_sum(loss_mat, loss_mask) / jnp.maximum(batch_num_tokens, 1) * dp_size

  if loss_agg_mode in ("seq-mean-token-sum", "seq-mean-token-sum-norm"):
    seq_losses = _row_sum(loss_mat * loss_mask, rows)
    seq_mask = (_row_sum(loss_mask, rows) > 0).astype(loss_mat.dtype)
    if global_batch_size is None:
      if dp_size > 1:
        raise ValueError("global_batch_size is required when dp_size > 1")
      global_batch_size = jnp.sum(seq_mask)
    loss = masked_sum(seq_losses, seq_mask) / jnp.maximum(global_batch_size, 1) * dp_size
    if loss_agg_mode == "seq-mean-token-sum-norm":
      loss = loss / (loss_mask.shape[-1] if seq_len is None else seq_len)
    return loss

  if loss_agg_mode == "seq-mean-token-mean":
    seq_count = _row_sum(loss_mask, rows)
    seq_losses = _row_sum(loss_mat * loss_mask, rows) / (seq_count + 1e-8)
    seq_mask = (seq_count > 0).astype(loss_mat.dtype)
    if global_batch_size is None:
      if dp_size > 1:
        raise ValueError("global_batch_size is required when dp_size > 1")
      global_batch_size = jnp.sum(seq_mask)
    return masked_sum(seq_losses, seq_mask) / jnp.maximum(global_batch_size, 1) * dp_size

  raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode!r}")


def asymmetric_clip_loss(logprobs, old_logprobs, advantages, clip_low: float, clip_high: float, *,
                         mask=None, clip_ratio_c: float = 0.0, batch_num_tokens=None,
                         dp_size: int = 1, rollout_is_weights=None,
                         loss_agg_mode: str = "token-mean", global_batch_size=None, rows=None,
                         seq_len=None):
  """The policy-gradient surrogate with the ratio clipped to
  `[1 - clip_low, 1 + clip_high]` and, with `clip_ratio_c > 0`, the loss of a
  negative advantage capped at `-advantages * clip_ratio_c` (DAPO's dual clip).
  `rollout_is_weights` scale the token losses before they are reduced."""
  neg_approx_kl = jnp.clip(logprobs - old_logprobs, -20.0, 20.0)
  ratio = jnp.exp(neg_approx_kl)
  clipped = jnp.clip(ratio, 1.0 - clip_low, 1.0 + clip_high)
  pg = jnp.maximum(-advantages * ratio, -advantages * clipped)
  if clip_ratio_c > 0.0:
    pg = jnp.where(advantages < 0, jnp.minimum(-advantages * clip_ratio_c, pg), pg)
  if rollout_is_weights is not None:
    pg = pg * rollout_is_weights.astype(pg.dtype)
  if mask is None and loss_agg_mode == "token-mean" and batch_num_tokens is None:
    return jnp.mean(pg)
  loss_mask = mask.astype(pg.dtype) if mask is not None else jnp.ones_like(pg)
  return agg_loss(pg, loss_mask, loss_agg_mode, dp_size, batch_num_tokens, global_batch_size,
                  rows=rows, seq_len=seq_len)


def policy_gradient_loss(logprobs, old_logprobs, advantages, clip_ratio: float, *, mask=None):
  """The PPO clipped surrogate as a loss, the mean over `mask`'s tokens of
  `-min(r * A, clip(r) * A)`. Its mean is over the tokens it is given, so a
  batch split into micro-batches sums their means."""
  ratio = jnp.exp(logprobs - old_logprobs)
  surr1 = ratio * advantages
  surr2 = jnp.clip(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
  pg = -jnp.minimum(surr1, surr2)
  if mask is not None:
    w = mask.astype(pg.dtype)
    return jnp.sum(pg * w) / jnp.maximum(jnp.sum(w), 1.0)
  return jnp.mean(pg)


def reference_kl_kind(kl_type: str) -> str:
  """The estimator, k1, k2 or k3, that `algorithm.kl_penalty` names."""
  kind = _REFERENCE_KL_TYPES.get(kl_type)
  if kind is None:
    raise ValueError(
        f"algorithm.kl_penalty={kl_type!r}: the reference KL in the loss supports "
        f"{sorted(_REFERENCE_KL_TYPES)}")
  return kind


def kl_penalty_forward(logprob, ref_logprob, kind: str):
  """The k1, k2 or k3 estimate of KL(pi || pi_ref) per token."""
  if kind == "k1":
    return logprob - ref_logprob
  if kind == "k2":
    return 0.5 * jnp.square(logprob - ref_logprob)
  if kind == "k3":
    kl = jnp.clip(ref_logprob - logprob, -20.0, 20.0)
    return jnp.clip(jnp.exp(kl) - kl - 1.0, -10.0, 10.0)
  raise ValueError(f"unknown KL estimator {kind!r}")


def reference_kl_tokens(logprobs, ref_logprobs, kl_type: str):
  """Per-token KL(pi || pi_ref) as AtomRL adds it to the loss.

  The estimate of the log-ratio clamped at 20 is weighted by
  `exp(logp - stop_gradient(logp))`, 1 in value, so its gradient also carries
  the score-function term `kl * grad(logp)`; then clamped at 10. Where a clamp
  binds, no gradient passes.
  """
  kind = reference_kl_kind(kl_type)
  logr = ref_logprobs - logprobs
  clamped = jnp.clip(logr, -20.0, 20.0)
  weight = jnp.exp(logprobs - jax.lax.stop_gradient(logprobs))
  weight = jnp.where(logr == clamped, weight, jax.lax.stop_gradient(weight))
  kl = weight * kl_penalty_forward(jnp.zeros_like(clamped), clamped, kind)
  return jnp.where(jnp.abs(kl) < 10.0, kl, jnp.clip(jax.lax.stop_gradient(kl), -10.0, 10.0))


def reference_kl_loss(logprobs, ref_logprobs, *, mask, kl_type: str,
                      loss_agg_mode: str = "token-mean", dp_size: int = 1, batch_num_tokens=None,
                      global_batch_size=None, rows=None, seq_len=None):
  """`reference_kl_tokens` reduced as the policy loss is."""
  kl = reference_kl_tokens(logprobs, ref_logprobs, kl_type)
  loss_mask = mask.astype(kl.dtype) if mask is not None else jnp.ones_like(kl)
  return agg_loss(kl, loss_mask, loss_agg_mode, dp_size, batch_num_tokens, global_batch_size,
                  rows=rows, seq_len=seq_len)


class ReferenceKL(NamedTuple):
  """The reference KL term of a loss: `coeff * value`."""

  coeff: float
  value: Any
  kl_type: str


def reference_kl_penalty(algo_name: str, kl_coeff: float, kl_type: str, logprobs, ref_logprobs, *,
                         mask, loss_agg_mode: str = "token-mean", dp_size: int = 1,
                         batch_num_tokens=None, global_batch_size=None, rows=None,
                         seq_len=None) -> ReferenceKL | None:
  """The reference KL that `algo_name`'s loss adds, or None without a positive
  `kl_coeff` or reference log-probs. It is reduced as that algorithm's policy
  loss is: GRPO's by `loss_agg_mode` over the global batch, DAPO's as a token
  mean over the global batch, any other's as a token mean over the tokens it is
  given."""
  if kl_coeff <= 0.0 or ref_logprobs is None:
    return None
  name = str(algo_name).lower()
  if name == "grpo":
    reduction = {"loss_agg_mode": loss_agg_mode, "dp_size": dp_size,
                 "batch_num_tokens": batch_num_tokens, "global_batch_size": global_batch_size}
  elif name == "dapo":
    reduction = {"dp_size": dp_size, "batch_num_tokens": batch_num_tokens}
  else:
    reduction = {}
  value = reference_kl_loss(logprobs, ref_logprobs, mask=mask, kl_type=kl_type, rows=rows,
                            seq_len=seq_len, **reduction)
  return ReferenceKL(float(kl_coeff), value, kl_type)


def _row_any(mask, rows):
  return _row_sum(mask.astype(jnp.float32), rows) > 0


def mismatch_metrics(delta, mask, tok, rows=None) -> dict:
  """The train-rollout mismatch beyond the signed mean, as sums with their
  counts: mean |delta|, the k3 estimate, the second moments of the token and
  sequence importance weights, and the share of tokens with |delta| > 0.1.
  `delta` is `(rollout_logp - logp) * mask`."""
  w = jnp.exp(jnp.clip(delta, -10.0, 10.0))
  valid_seq = _row_any(mask, rows)
  seq_delta = jnp.where(valid_seq, _row_sum(delta, rows), 0.0)
  w_seq = jnp.exp(jnp.clip(seq_delta, -10.0, 10.0))
  return {
      "mismatch_abs_sum": jnp.sum(jnp.abs(delta)),
      "mismatch_k3_sum": jnp.sum(((w - 1.0) - delta) * mask),
      "mismatch_chi2_tok_sum": jnp.sum(jnp.square(w - 1.0) * mask),
      "mismatch_chi2_seq_sum": jnp.sum(jnp.square(w_seq - 1.0)),
      "mismatch_seq_n": jnp.sum(valid_seq.astype(jnp.float32)),
      "mismatch_tail_sum": jnp.sum((jnp.abs(delta) > 0.1).astype(mask.dtype) * mask),
      "mismatch_tok": tok,
  }


@dataclasses.dataclass(frozen=True)
class PolicyLoss:
  """The policy loss of one algorithm, its settings resolved from AtomRL's
  `algorithm` config as the actor resolves them: an algorithm's own section
  first, then the shared keys, then the actor's defaults.

  Called as `loss_fn(log_probs, batch, rows=None, seq_len=None)` with the
  current policy's token log-probs and a dict of arrays in the same layout:
  `mask` (the response mask), `old_log_probs`, `advantages` (or a broadcastable
  shape), and when the batch has them `ref_log_probs`, `rollout_log_probs`,
  `rollout_is_weights`, `batch_num_tokens` and `global_batch_size`, the last two
  scalars. Returns the loss and the metrics AtomRL's driver reduces.
  """

  algorithm: str
  clip_low: float = 0.2
  clip_high: float = 0.28
  clip_ratio_c: float = 0.0
  clip_ratio: float = 0.2
  loss_agg_mode: str = "token-mean"
  kl_coeff: float = 0.0
  kl_type: str = "kl"
  dp_size: int = 1

  @classmethod
  def from_algo_config(cls, algorithm: str, algo_config: Mapping | None = None,
                       dp_size: int = 1) -> "PolicyLoss":
    name = str(algorithm).lower()
    full = dict(algo_config or {})
    sub = full.get(name)
    sub = sub if isinstance(sub, Mapping) else {}

    def cfg(key, default):
      value = sub.get(key, full.get(key, default))
      return default if value is None else value

    centering = full.get("score_centering")
    if isinstance(centering, Mapping) and centering.get("enabled"):
      raise NotImplementedError("algorithm.score_centering has no JAX port")
    loss_agg_mode = str(cfg("loss_agg_mode", "token-mean"))
    if loss_agg_mode not in LOSS_AGG_MODES:
      raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode!r}")
    kl_coeff = float(cfg("kl_coeff", 0.0))
    kl_type = str(cfg("kl_penalty", "kl"))
    if kl_coeff > 0.0:
      reference_kl_kind(kl_type)
    if name == "dapo":
      low, high, c = cfg("clip_ratio_low", 0.2), cfg("clip_ratio_high", 0.28), cfg("clip_ratio_c", 0.0)
    elif name == "grpo":
      low, high, c = cfg("clip_ratio", 0.2), cfg("clip_ratio_high", 0.28), 0.0
    else:
      low, high, c = 0.2, 0.28, 0.0
    return cls(name, clip_low=float(low), clip_high=float(high), clip_ratio_c=float(c),
               clip_ratio=float(cfg("clip_ratio", 0.2)), loss_agg_mode=loss_agg_mode,
               kl_coeff=kl_coeff, kl_type=kl_type, dp_size=int(dp_size))

  def __call__(self, log_probs, batch: Mapping, rows=None, seq_len=None):
    mask = batch["mask"].astype(log_probs.dtype)
    old, adv = batch["old_log_probs"], batch["advantages"]
    bnt = batch.get("batch_num_tokens")
    gbs = batch.get("global_batch_size")
    if gbs is None and rows is None:
      gbs = log_probs.shape[0] * self.dp_size
    if self.algorithm == "dapo":
      loss = asymmetric_clip_loss(
          log_probs, old, adv, self.clip_low, self.clip_high, mask=mask,
          clip_ratio_c=self.clip_ratio_c, batch_num_tokens=bnt, dp_size=self.dp_size,
          rollout_is_weights=batch.get("rollout_is_weights"), rows=rows, seq_len=seq_len)
    elif self.algorithm == "grpo":
      loss = asymmetric_clip_loss(
          log_probs, old, adv, self.clip_low, self.clip_high, mask=mask, batch_num_tokens=bnt,
          dp_size=self.dp_size, loss_agg_mode=self.loss_agg_mode, global_batch_size=gbs,
          rollout_is_weights=batch.get("rollout_is_weights"), rows=rows, seq_len=seq_len)
    else:
      loss = policy_gradient_loss(log_probs, old, adv, self.clip_ratio, mask=mask)
    kl = reference_kl_penalty(
        self.algorithm, self.kl_coeff, self.kl_type, log_probs, batch.get("ref_log_probs"),
        mask=mask, loss_agg_mode=self.loss_agg_mode, dp_size=self.dp_size, batch_num_tokens=bnt,
        global_batch_size=gbs, rows=rows, seq_len=seq_len)
    if kl is not None:
      loss = loss + kl.coeff * kl.value

    lp = jax.lax.stop_gradient(log_probs)
    tok = jnp.sum(mask)
    metrics = {"loss": jax.lax.stop_gradient(loss), "ppo_kl_sum": jnp.sum((old - lp) * mask),
               "ppo_kl_tok": tok}
    rollout = batch.get("rollout_log_probs")
    if rollout is not None:
      delta = (rollout - lp) * mask
      metrics["rollout_corr_kl_sum"] = jnp.sum(delta)
      metrics["rollout_corr_kl_tok"] = tok
      metrics.update(mismatch_metrics(delta, mask, tok, rows))
    return loss, metrics


def token_log_probs(logits, targets, temperature=1.0, vocab_size=0):
  """log softmax(logits / temperature) at `targets`, in fp32. The logits are
  divided in their own dtype and then upcast, as AtomRL's fused path does. A
  `vocab_size` below the logits' width scores over that many columns alone: the
  tokenizer's, which an ATOM rollout samples from (AtomRL's
  `policy.training.sampled_logprob_vocab_size`)."""
  if not isinstance(temperature, (int, float)) or temperature != 1.0:
    logits = logits / jnp.asarray(temperature, logits.dtype)
  z = logits.astype(jnp.float32)
  if vocab_size > z.shape[-1]:
    raise ValueError(f"a vocabulary of {vocab_size} exceeds the logits' width {z.shape[-1]}")
  if vocab_size:
    z = z[..., :vocab_size]
  gold = jnp.take_along_axis(z, targets[..., None].astype(jnp.int32), axis=-1)[..., 0]
  return gold - jax.nn.logsumexp(z, axis=-1)


def token_entropy(logits, temperature=1.0):
  """The entropy of softmax(logits / temperature) per token, upcast to fp32
  before the division, as AtomRL's entropy pass does."""
  z = logits.astype(jnp.float32)
  if not isinstance(temperature, (int, float)) or temperature != 1.0:
    z = z / jnp.asarray(temperature, jnp.float32)
  return jax.nn.logsumexp(z, axis=-1) - jnp.sum(jax.nn.softmax(z, axis=-1) * z, axis=-1)
