"""The optimizer of an RL controller's torch trainer, in optax.

AtomRL's FSDP2 engine (atomrl/engine/training/fsdp_engine.py at ROCm/ATOM
fd34c4eba) steps `torch.optim.AdamW` over every trainable parameter, norms
included, after `clip_grad_norm_`; skips the update, Adam's step count with it,
when the norm is not finite; and steps its learning-rate scheduler after the
update either way, reporting the rate of the next step. Its scheduler is verl's
`LambdaLR` warmup, `(step + 1) / warmup`, then cosine to `min_lr_ratio` over
`total_training_steps`, which the Ray actor leaves at 1000 and `lr_decay_style`
does not change. AtomRL's Megatron engines step Megatron's
`OptimizerParamScheduler` instead, constant after a warmup from
`lr_warmup_init`. `Schedule` computes either by step, and `apply_update` makes
the step: `optax.adamw` with the rate passed in, its decoupled decay the same
update as torch's, and torch's clip coefficient.
"""

from collections.abc import Mapping
import dataclasses
import math

import jax
import jax.numpy as jnp
import optax

CONVENTIONS = ("fsdp2", "megatron")
_FSDP2_STYLES = ("cosine", "constant")
_MEGATRON_STYLES = ("constant", "linear", "cosine", "inverse-square-root", "WSD")
_WSD_STYLES = ("linear", "cosine", "exponential", "minus_sqrt")


@dataclasses.dataclass(frozen=True)
class Schedule:
  """The learning rate of each optimizer step, counted from 0.

  `convention="fsdp2"` is verl's warmup and cosine or constant schedule;
  `"megatron"` is Megatron's `OptimizerParamScheduler`, which takes the first
  step at `warmup_init` and reaches `lr` at the end of warmup, then decays to
  `min_lr` over `total_steps` by `style`.
  """

  lr: float
  warmup_steps: int = 10
  style: str = "cosine"
  convention: str = "fsdp2"
  total_steps: int = 1000
  min_lr_ratio: float = 0.0
  num_cycles: float = 0.5
  warmup_init: float = 0.0
  min_lr: float = 0.0
  wsd_decay_steps: int = 0
  wsd_decay_style: str = "cosine"

  def __post_init__(self):
    if self.convention not in CONVENTIONS:
      raise ValueError(f"convention={self.convention!r}: one of {CONVENTIONS}")
    styles = _FSDP2_STYLES if self.convention == "fsdp2" else _MEGATRON_STYLES
    if self.style not in styles:
      raise ValueError(f"style={self.style!r}: the {self.convention} convention has {styles}")
    if self.style == "WSD" and self.wsd_decay_style not in _WSD_STYLES:
      raise ValueError(f"wsd_decay_style={self.wsd_decay_style!r}: one of {_WSD_STYLES}")
    if self.convention == "fsdp2" and not 0.0 <= self.min_lr_ratio <= 1.0:
      raise ValueError(f"min_lr_ratio={self.min_lr_ratio} is not in [0, 1]")

  @classmethod
  def from_policy(cls, policy: Mapping, convention: str = "fsdp2") -> "Schedule":
    """From AtomRL's `policy` section, as its FSDP2 engine reads it or, with
    `convention="megatron"`, honouring `lr_decay_style`, `min_lr` and the WSD
    settings that its Megatron engines replace with a constant rate."""
    lr = float(policy.get("learning_rate", policy.get("lr", 1e-6)))
    warmup = int(policy.get("lr_warmup_steps", 10))
    total = int(policy.get("total_training_steps", 1000))
    if convention == "fsdp2":
      if warmup <= 0:
        warmup = int(float(policy.get("warmup_ratio", 0.0)) * total)
      return cls(lr, warmup, str(policy.get("lr_scheduler_type", "cosine")), convention, total,
                 float(policy.get("min_lr_ratio", 0.0)), float(policy.get("num_cycles", 0.5)))
    return cls(lr, warmup, str(policy.get("lr_decay_style", "constant")), convention,
               max(total, warmup + 1), warmup_init=float(policy.get("lr_warmup_init", 0.0)),
               min_lr=float(policy.get("min_lr", lr)),
               wsd_decay_steps=int(float(policy.get("wsd_decay_ratio", 0.2)) * total),
               wsd_decay_style=str(policy.get("wsd_decay_style", "cosine")))

  def __call__(self, step: int) -> float:
    if self.convention == "fsdp2":
      return self.lr * self._fsdp2_factor(step)
    return self._megatron(step)

  def _fsdp2_factor(self, step: int) -> float:
    if step < self.warmup_steps:
      return float(step + 1) / float(max(1, self.warmup_steps))
    if self.style == "constant":
      return 1.0
    progress = float(step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
    x = math.cos(math.pi * float(self.num_cycles) * 2.0 * progress)
    return max(self.min_lr_ratio, x * (1 - self.min_lr_ratio) * 0.5 + (1 + self.min_lr_ratio) * 0.5)

  def _megatron(self, step: int) -> float:
    lr, min_lr, warmup = self.lr, self.min_lr, self.warmup_steps
    if warmup > 0 and step <= warmup:
      return self.warmup_init + (lr - self.warmup_init) * float(step) / float(warmup)
    if self.style == "constant":
      return lr
    if step > self.total_steps:
      return min_lr
    if self.style == "inverse-square-root":
      return max(min_lr, lr * math.sqrt(max(warmup, 1)) / math.sqrt(max(step, 1)))
    decay_ratio = float(step - warmup) / float(self.total_steps - warmup)
    if self.style == "linear":
      coeff = 1.0 - decay_ratio
    elif self.style == "cosine":
      coeff = 0.5 * (math.cos(math.pi * decay_ratio) + 1.0)
    else:
      anneal_start = self.total_steps - self.wsd_decay_steps
      if step <= anneal_start:
        coeff = 1.0
      else:
        ratio = float(step - anneal_start) / float(self.wsd_decay_steps)
        coeff = {"linear": lambda: 1.0 - ratio,
                 "cosine": lambda: 0.5 * (math.cos(math.pi * ratio) + 1.0),
                 "exponential": lambda: 2.0 * math.pow(0.5, ratio) - 1.0,
                 "minus_sqrt": lambda: 1.0 - math.sqrt(ratio)}[self.wsd_decay_style]()
    return min_lr + coeff * (lr - min_lr)


def adamw(policy: Mapping, decay_mask=None) -> optax.GradientTransformation:
  """AdamW from AtomRL's `policy` section, its learning rate a hyperparameter
  that `apply_update` sets each step. Every parameter decays unless
  `decay_mask`, a tree of booleans or a function of the parameters to one, says
  otherwise."""
  if str(policy.get("optimizer_type", "adamw")).lower() != "adamw":
    raise NotImplementedError(f"optimizer_type={policy.get('optimizer_type')!r}: only adamw")
  return optax.inject_hyperparams(optax.adamw)(
      learning_rate=float(policy.get("learning_rate", policy.get("lr", 1e-6))),
      b1=float(policy.get("adam_beta1", 0.9)), b2=float(policy.get("adam_beta2", 0.95)),
      eps=float(policy.get("adam_eps", 1e-8)), weight_decay=float(policy.get("weight_decay", 0.01)),
      mask=decay_mask)


def clip_by_global_norm(grads, max_norm: float):
  """The gradients scaled by torch's `clip_grad_norm_` coefficient,
  `min(1, max_norm / (norm + 1e-6))`, and their norm before it. `max_norm <= 0`
  does not clip."""
  norm = jnp.sqrt(sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in jax.tree.leaves(grads)))
  if max_norm <= 0:
    return grads, norm
  coef = jnp.minimum(1.0, max_norm / (norm + 1e-6))
  return jax.tree.map(lambda g: g * coef.astype(g.dtype), grads), norm


def apply_update(optimizer: optax.GradientTransformation, params, opt_state, grads, lr,
                 max_norm: float):
  """One optimizer step at learning rate `lr` on clipped gradients; the
  parameters and the optimizer state unchanged when the gradient norm is not
  finite. Returns the parameters, the state and the norm before clipping."""
  grads, norm = clip_by_global_norm(grads, max_norm)
  hyperparams = dict(opt_state.hyperparams)
  hyperparams["learning_rate"] = jnp.asarray(lr, hyperparams["learning_rate"].dtype)
  updates, new_state = optimizer.update(grads, opt_state._replace(hyperparams=hyperparams), params)
  new_params = optax.apply_updates(params, updates)
  finite = jnp.isfinite(norm)
  keep = lambda new, old: jnp.where(finite, new, old)
  return jax.tree.map(keep, new_params, params), jax.tree.map(keep, new_state, opt_state), norm
