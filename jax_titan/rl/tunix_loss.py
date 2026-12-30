"""Tunix's policy losses, on the policy's own model.

Tunix (github.com/google/tunix) registers its RL losses by name in
`tunix.rl.algo.function_registry`. A policy loss is called as `loss(model,
train_example, algo_config, pad_id, eos_id)`: it runs the Flax NNX `model` on
the batch itself and returns the loss as a sum and a denominator, which Tunix's
trainer divides once the gradients of the micro-batches are summed. `TunixLoss`
hands such a loss the policy's model, `logits_fn(params, tokens, positions,
segments)`, in an NNX module, and each micro-batch in Tunix's packed layout;
`Policy.train_step` divides as Tunix's trainer does.

The algorithm is one of Tunix's configs, named in `ALGORITHMS`, with its
defaults but for the fields given; its `policy_loss_fn` names the loss. Only the
loss is Tunix's: the controller computes the rewards and the advantages and
picks the batch. Of the controller's batch, the loss takes

* the advantages, per token;
* as the old policy's log-probs, the rollout's when the config's
  `use_rollout_logps` is set, as by default, and the batch has them, as Tunix's
  GRPO learner takes them, and `old_log_probs` otherwise;
* the reference's log-probs, which GRPO's `beta` weighs;
* the controller's rollout importance weights, as Tunix's precomputed
  `sampler_is_weights`, with `old_log_probs` as the old policy's, as Tunix's
  learner pairs its own; the config then asks for no correction of its own.

Where Tunix's loss and the controller's differ for one config, it is Tunix's:
its reference KL, for one, has the gradient of the estimate as it is, without
the score-function term that AtomRL's adds (`losses.reference_kl_tokens`).

With the rollout's log-probs, a step also returns AtomRL's diagnostics of their
mismatch with the trainer's (`losses.mismatch_metrics`). Tunix's loss keeps the
log-probs of its forward to itself, so the trainer's are `old_log_probs`, of the
same weights when the step is the batch's only one; AtomRL's actor takes those
of its forward, which after the batch's first step include the policy's drift.

Refused: score centering, which needs the rollout's top-k log-probs; the
`sequence-mean-token-scale` aggregation, Dr. GRPO's, whose length Tunix's loss
does not pass for packed rows; and PPO's `beta`, which Tunix's learner, not its
loss, applies, to the rewards.

Tunix is imported on first use. Its sources at `TUNIX_COMMIT` are enough,
without its dependencies: these modules import nothing that JAX-Titan with
MaxText lacks, and Tunix's pin of JAX below 0.12 need not hold.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import json
from typing import ClassVar

import jax
import jax.numpy as jnp
from jax_titan.rl import losses
import numpy as np

# The commit of google/tunix that tests/test_rl_tunix_loss.py runs against.
TUNIX_COMMIT = "edfb3fec0678ded22012e1b3aec58f1911ef0f54"
# Tunix's algorithm configs (tunix.rl.algo.algorithm_config) by name.
ALGORITHMS = {"grpo": "GRPOConfig", "dapo": "DAPOConfig", "drgrpo": "DrGRPOConfig",
              "ppo": "PPOConfig"}
# A config's own correction of the rollout's log-probs against the trainer's.
_SAMPLER_FIELDS = ("sampler_is", "sampler_rs", "seq_logprob_error_threshold")


def _plain(value):
  if isinstance(value, Mapping):
    return {str(k): _plain(v) for k, v in value.items()}
  if isinstance(value, Sequence) and not isinstance(value, str):
    return [_plain(v) for v in value]
  return value


@functools.cache
def _config(algorithm: str, fields: str, temperature: float):
  from tunix.rl.algo import algorithm_config  # pylint: disable=g-import-not-at-top

  if algorithm not in ALGORITHMS:
    raise ValueError(f"Tunix has no {algorithm!r} algorithm config here; the choices are "
                     f"{sorted(ALGORITHMS)}")
  cls = getattr(algorithm_config, ALGORITHMS[algorithm])
  try:
    config = cls(**json.loads(fields))
  except TypeError as e:
    raise ValueError(f"{cls.__name__}: {e}") from e
  config.temperature = temperature
  if config.score_centering:
    raise NotImplementedError("score centering needs the rollout's top-k log-probs, which the "
                              "controller's batch does not carry")
  if getattr(config, "loss_agg_mode", None) == "sequence-mean-token-scale":
    raise NotImplementedError("loss_agg_mode 'sequence-mean-token-scale' divides by a length "
                              "that Tunix's loss does not pass for packed rows")
  if algorithm == "ppo" and config.beta:
    raise NotImplementedError(f"PPOConfig's beta={config.beta} weighs a KL that Tunix's learner "
                              "adds to the rewards, which the controller computes; set beta to 0")
  return config


@functools.cache
def _module(logits_fn: Callable):
  """The NNX module whose call is `logits_fn` of the parameters it holds, as
  Tunix's losses call a model."""
  from flax import nnx  # pylint: disable=g-import-not-at-top

  class Model(nnx.Module):

    def __init__(self, params):
      self.params = nnx.Variable(params)

    def __call__(self, input_tokens, positions=None, cache=None, attention_mask=None,
                 segment_ids=None):
      del cache, attention_mask  # packed rows: the segment ids keep sequences apart
      logits, _ = logits_fn(self.params.get_value(), input_tokens, positions, segment_ids)
      return logits, None

  return Model


@dataclasses.dataclass(frozen=True)
class TunixLoss:
  """A Tunix policy loss for `Policy.train_step`: `algorithm`, a key of
  `ALGORITHMS`, its config's `fields` set as JSON, and the rollout's
  `temperature`. Make it with `create`, which checks the config."""

  algorithm: str = "dapo"
  fields: str = "{}"
  temperature: float = 1.0

  # Called with the model, and its loss summed rather than divided.
  owns_forward: ClassVar[bool] = True

  @classmethod
  def create(cls, algorithm: str, fields: Mapping | None = None,
             temperature: float = 1.0) -> "TunixLoss":
    loss = cls(str(algorithm).lower(), json.dumps(_plain(fields or {}), sort_keys=True),
               float(temperature))
    loss.config()
    return loss

  def config(self):
    """Tunix's config of the algorithm, as the loss reads it."""
    return _config(self.algorithm, self.fields, self.temperature)

  def lay(self, micro, batch: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The arrays of one micro-batch (`jax_titan.rl.packing.Micro`) of `batch`,
    in the layout of `Policy.train_step`, as the loss reads them: a value at a
    packed position is about the token there, one past where `micro.lay` puts
    it. For the mismatch, the response mask and the trainer's and the rollout's
    log-probs keep their names and `micro.lay`'s layout."""
    config = self.config()

    def at_token(laid):
      return np.pad(laid[:, :-1], ((0, 0), (1, 0)))

    def per_token(name):
      return at_token(micro.lay(np.asarray(batch[name], np.float32)))

    advantages = np.asarray(batch["advantages"], np.float32)
    arrays = {"completion_mask": per_token("response_mask"),
              "advantages": at_token(micro.lay(advantages) if advantages.ndim == 2
                                     else micro.lay_rows(advantages))}
    own = [name for name in _SAMPLER_FIELDS if getattr(config, name, None) is not None]
    if "rollout_is_weights" in batch:
      if own:
        raise ValueError(f"the batch has the controller's rollout importance weights and the "
                         f"config asks for its own correction ({', '.join(own)}); keep one")
      arrays["sampler_is_weights"] = per_token("rollout_is_weights")
      old = "old_log_probs"
    elif config.use_rollout_logps and "rollout_log_probs" in batch:
      old = "rollout_log_probs"
    elif own:
      raise ValueError(f"{', '.join(own)} corrects the rollout's log-probs, which the batch lacks "
                       f"or use_rollout_logps=False leaves out")
    else:
      old = "old_log_probs"
    arrays["old_per_token_logps"] = per_token(old)
    if "ref_log_probs" in batch:
      arrays["ref_per_token_logps"] = per_token("ref_log_probs")
    elif self.algorithm != "ppo" and config.beta:
      raise ValueError(f"beta={config.beta} weighs a KL to the reference, whose log-probs the "
                       "batch lacks: the controller computes them for its own reference KL")
    if "rollout_log_probs" in batch:
      for name in ("response_mask", "old_log_probs", "rollout_log_probs"):
        arrays[name] = micro.lay(np.asarray(batch[name], np.float32))
    return arrays

  def __call__(self, logits_fn: Callable, params, rows: Mapping, arrays: Mapping):
    """The loss of a micro-batch, summed, and its metrics: `rows` are its packed
    rows (those of `Policy.train_step`) and `arrays` what `lay` made, on the
    devices. A metric of Tunix's is a sum and a denominator, `name/sum` and
    `name/den`, or `name/value`, one figure of the micro-batch; AtomRL's
    mismatch sums keep their names."""
    # pylint: disable=g-import-not-at-top
    from tunix.rl.algo import algo_core  # registers the losses
    from tunix.rl.algo import function_registry
    from tunix.rl.common import train_common
    from tunix.sft import utils as sft_utils
    del algo_core

    config = self.config()
    tokens = rows["tokens"]
    empty = jnp.zeros((tokens.shape[0], 0), tokens.dtype)
    example = train_common.TrainExample(
        prompt_ids=empty, prompt_mask=empty, completion_ids=tokens,
        completion_mask=arrays["completion_mask"], advantages=arrays["advantages"],
        ref_per_token_logps=arrays.get("ref_per_token_logps"),
        old_per_token_logps=arrays["old_per_token_logps"],
        segment_ids=rows["segments"], segment_positions=rows["positions"],
        # Segment 0 is padding; a row of T positions holds at most T sequences.
        num_segments=tokens.shape[1] + 1,
        sampler_is_weights=arrays.get("sampler_is_weights"),
        sampler_agreement_applied="sampler_is_weights" in arrays)
    loss = function_registry.get_policy_loss_fn(config.policy_loss_fn)
    out = loss(_module(logits_fn)(params), example, config, pad_id=0, eos_id=0)

    metrics = {"loss/sum": out.primary_loss.unreduced_sum,
               "loss/den": out.primary_loss.denominator}
    for name, value in out.aux_metrics.items():
      if type(value) is sft_utils.WeightedMetric:  # pylint: disable=unidiomatic-typecheck
        metrics[f"{name}/sum"], metrics[f"{name}/den"] = value.unreduced_sum, value.denominator
      elif isinstance(value, sft_utils.WeightedMetric):
        metrics[f"{name}/value"] = value.compute()  # a statistic of its own, such as Pearson's
      else:
        metrics[f"{name}/value"] = value
    if "rollout_log_probs" in arrays:
      mask = arrays["response_mask"]
      tok = jnp.sum(mask)
      delta = (arrays["rollout_log_probs"] - arrays["old_log_probs"]) * mask
      metrics.update(rollout_corr_kl_sum=jnp.sum(delta), rollout_corr_kl_tok=tok,
                     **losses.mismatch_metrics(delta, mask, tok, (rows["seq"], tokens.size)))
    metrics = {k: jax.lax.stop_gradient(jnp.asarray(v, jnp.float32)) for k, v in metrics.items()}
    return out.primary_loss.unreduced_sum, metrics

  @staticmethod
  def reduce(micros: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """The metrics of the micro-batches as AtomRL's driver reads them: the loss;
    the KL to the old policy, the entropy and the mismatch as the sums and
    counts it divides; and all of Tunix's under `tunix/`, a sum divided by its
    summed denominator, the largest and smallest figures of the micro-batches,
    the others averaged."""
    out = {}
    for key in micros[0]:
      values = [float(m[key]) for m in micros]
      if "/" not in key:  # one of AtomRL's sums or counts
        out[key] = sum(values)
        continue
      name, kind = key.rsplit("/", 1)
      if kind == "sum":
        den = sum(float(m[f"{name}/den"]) for m in micros)
        out[f"tunix/{name}"] = sum(values) / den if den else 0.0
      elif kind == "value":
        last = name.rsplit("/", 1)[-1]
        out[f"tunix/{name}"] = (max(values) if last.endswith("max") else
                                min(values) if last.endswith("min") else
                                sum(values) / len(values))
    out["loss"] = out.pop("tunix/loss")

    def pair(name, total, count):
      if f"{name}/sum" in micros[0]:
        out[total] = sum(float(m[f"{name}/sum"]) for m in micros)
        out[count] = sum(float(m[f"{name}/den"]) for m in micros)

    pair("ppo_kl", "ppo_kl_sum", "ppo_kl_tok")
    pair("entropy", "ent_sum", "ent_tok")
    pair("loss/entropy", "ent_sum", "ent_tok")
    return out
