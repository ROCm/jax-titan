"""The policy under RL training, on the devices of one JAX process.

`Policy` holds the parameters, a frozen reference copy and the optimizer state
of a model given as a function of packed rows, `logits_fn(params, tokens,
positions, segments) -> (logits, aux)` such as `AdapterModel.logits`, and does
what an RL controller asks of its trainer, on host arrays in the controller's
left-padded layout (`jax_titan.rl.packing`):

* `log_probs`: the token log-probs, and entropies, of the policy or the reference;
* `train_step`: one optimizer step on a batch with a loss of `jax_titan.rl.losses`,
  its gradient summed over the packed micro-batches, or with one that runs the
  model itself and returns its loss summed (`jax_titan.rl.tunix_loss`), its
  summed gradient divided by the summed denominators; the step counted, and so
  the learning rate advanced, whether the update is taken or skipped;
* `save` and `restore`: the parameters, the optimizer state and the step count;
* `params`: what the weight exports read (`jax_titan.rl.hf`).

A function compiles once per bucket of the packing ladder. `aux`, a mixture of
experts' load-balance term, is not part of the loss: the controllers' torch
trainers take their loss from the logits alone.
"""

from collections.abc import Callable, Mapping, Sequence
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_titan.rl import losses
from jax_titan.rl import optim
from jax_titan.rl import packing

# The per-token arrays of a batch that the loss may read, `[B, S - 1]`.
PER_TOKEN = ("response_mask", "old_log_probs", "ref_log_probs", "rollout_log_probs",
             "rollout_is_weights")


class Policy:
  """A model's parameters under RL training, with their reference copy and
  optimizer.

  `params` are placed as the model wants them on `mesh`, whose `data_axis` the
  packed rows split over; `buckets` and `budget` are the packing ladder and the
  micro-batch token budget (`jax_titan.rl.packing`). `optimizer_config` is the
  controller's optimizer settings in AtomRL's `policy` names (learning rate,
  AdamW's, `max_grad_norm`, the warmup), and `schedule` the learning rate by
  step, by default AtomRL's FSDP2 schedule of those settings. Every parameter
  decays unless `decay_mask` says otherwise. The reference copy is kept in
  `reference_dtype`, the parameters' own by default; `reference=False` keeps
  none. A `vocab_size` scores the log-probs over that many of the logits'
  columns alone (`losses.token_log_probs`), as for an ATOM rollout.
  """

  def __init__(self, logits_fn: Callable, params, mesh: jax.sharding.Mesh, *,
               optimizer_config: Mapping, buckets: Sequence[packing.Bucket], budget: int,
               schedule: optim.Schedule | None = None, decay_mask=None, reference: bool = True,
               reference_dtype=None, data_axis: str = "data", vocab_size: int = 0):
    self.logits_fn = logits_fn
    self.vocab_size = int(vocab_size)
    self.mesh = mesh
    self.buckets = tuple(buckets)
    self.budget = int(budget)
    width = mesh.shape[data_axis]
    if any(b.rows % width for b in self.buckets):
      raise ValueError(f"every bucket's rows must split over the {width} devices of {data_axis!r}")
    self.schedule = schedule or optim.Schedule.from_policy(optimizer_config)
    self.max_grad_norm = float(optimizer_config.get("max_grad_norm", 1.0))
    self.optimizer = optim.adamw(optimizer_config, decay_mask)
    self._rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(data_axis))
    self._replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    shardings = jax.tree.map(lambda x: x.sharding, params)
    self.params = params
    # The moments where their parameters are; the step count and the injected
    # learning rate on every device, as jit leaves them on one.
    state_shardings = optax.tree_map_params(
        self.optimizer, lambda _, sharding: sharding, jax.eval_shape(self.optimizer.init, params),
        shardings, transform_non_params=lambda _: self._replicated)
    self.opt_state = jax.jit(self.optimizer.init, out_shardings=state_shardings)(params)
    self._copy = jax.jit(
        lambda p: jax.tree.map(lambda x: jnp.array(x, dtype=reference_dtype or x.dtype), p),
        out_shardings=shardings)
    self.reference = None
    if reference:
      self.snapshot_reference()
    self.step = 0

    self._forward = jax.jit(self._forward_impl, static_argnames=("entropy",))
    self._grad = jax.jit(self._grad_impl, static_argnames=("loss_fn", "count"))
    self._grad_owned = jax.jit(self._grad_owned_impl, static_argnames=("loss_fn",))
    self._add = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b), donate_argnums=0)
    self._divide = jax.jit(
        lambda grads, den: jax.tree.map(
            lambda g: g * jnp.where(den > 0, 1.0 / den, 0.0).astype(g.dtype), grads),
        donate_argnums=0)
    self._update = jax.jit(
        lambda params, state, grads, lr: optim.apply_update(
            self.optimizer, params, state, grads, lr, self.max_grad_norm),
        donate_argnums=(0, 1, 2))

  # -- compiled per bucket ---------------------------------------------------

  def _token_log_probs(self, params, rows, temperature):
    logits, _ = self.logits_fn(params, rows["tokens"], rows["positions"], rows["segments"])
    lp = losses.token_log_probs(logits, rows["targets"], temperature, self.vocab_size)
    return logits, jnp.where(rows["valid"], lp, 0.0)

  def _scored_logits_fn(self, params, tokens, positions, segments):
    """`logits_fn` with the columns past `vocab_size` at the dtype's lowest
    value, for a loss that takes the model whole, as Tunix's does; not -inf, so
    that a sum of p log p over the row stays finite."""
    logits, aux = self.logits_fn(params, tokens, positions, segments)
    if self.vocab_size:
      kept = jnp.arange(logits.shape[-1]) < self.vocab_size
      logits = jnp.where(kept, logits, jnp.finfo(logits.dtype).min)
    return logits, aux

  def _forward_impl(self, params, rows, temperature, *, entropy: bool):
    logits, lp = self._token_log_probs(params, rows, temperature)
    out = {"log_probs": lp}
    if entropy:
      out["entropy"] = jnp.where(rows["valid"], losses.token_entropy(logits, temperature), 0.0)
    return out

  def _grad_impl(self, params, rows, loss_arrays, temperature, seq_len, *,
                 loss_fn: losses.PolicyLoss, count: int):
    def loss_of(p):
      _, lp = self._token_log_probs(p, rows, temperature)
      return loss_fn(lp, loss_arrays, rows=(rows["seq"], count), seq_len=seq_len)

    (_, metrics), grads = jax.value_and_grad(loss_of, has_aux=True)(params)
    return grads, metrics

  def _grad_owned_impl(self, params, rows, loss_arrays, *, loss_fn):
    (_, metrics), grads = jax.value_and_grad(
        lambda p: loss_fn(self._scored_logits_fn, p, rows, loss_arrays), has_aux=True)(params)
    return grads, metrics

  # -- host side ---------------------------------------------------------------

  def snapshot_reference(self) -> None:
    """Makes the current parameters the reference policy."""
    self.reference = self._copy(self.params)

  def _place(self, tree):
    return jax.tree.map(
        lambda x: jax.device_put(x, self._rows if np.ndim(x) else self._replicated), tree)

  def _rows_of(self, micro: packing.Micro):
    return self._place({"tokens": micro.tokens, "positions": micro.positions,
                        "segments": micro.segments, "targets": micro.targets,
                        "valid": micro.valid, "seq": micro.seq})

  def log_probs(self, input_ids: np.ndarray, attention_mask: np.ndarray, *,
                temperature: float = 1.0, entropy: bool = False,
                reference: bool = False) -> dict[str, np.ndarray]:
    """The log-prob of each token given those before it, `[B, S - 1]` with 0
    where no token is predicted, of the policy or of its reference copy; with
    `entropy`, the entropy of each predictive distribution too."""
    params = self.reference if reference else self.params
    if params is None:
      raise ValueError("this policy keeps no reference copy")
    input_ids = np.asarray(input_ids)
    micros = packing.pack(input_ids, attention_mask, self.buckets, self.budget)
    temperature = jnp.float32(temperature)
    outs = [self._forward(params, self._rows_of(m), temperature, entropy=entropy) for m in micros]
    shape = (input_ids.shape[0], input_ids.shape[1] - 1)
    result = {"log_probs": packing.unpack(micros, [o["log_probs"] for o in outs], shape)}
    if entropy:
      result["entropy"] = packing.unpack(micros, [o["entropy"] for o in outs], shape)
    return result

  def train_step(self, batch: Mapping[str, np.ndarray], loss_fn: losses.PolicyLoss, *,
                 temperature: float = 1.0, batch_num_tokens: float | None = None,
                 global_batch_size: int | None = None) -> dict[str, float]:
    """One optimizer step on `batch`: `input_ids` and `attention_mask` `[B, S]`,
    `advantages` `[B]` or `[B, S - 1]`, and of `PER_TOKEN` the response mask,
    the old log-probs and what else the loss reads, `[B, S - 1]`.

    `batch_num_tokens` and `global_batch_size` are the counts the loss
    normalizes by, of the whole batch across the controller's trainers; without
    the first, each micro-batch's own tokens, as in AtomRL. Returns the loss
    metrics summed over the micro-batches, the gradient norm before clipping
    and, as AtomRL reports it, the learning rate of the next step.

    A loss with `owns_forward`, such as `tunix_loss.TunixLoss`, lays out each
    micro-batch's arrays itself (`loss_fn.lay`), is called with the model, and
    returns its loss as a sum, with the denominators among its metrics
    (`loss/den`); the summed gradient is divided by the summed denominators, and
    `loss_fn.reduce` makes the metrics. The two counts above go unused.
    """
    input_ids = np.asarray(batch["input_ids"])
    width = input_ids.shape[1]
    for name in ("response_mask", "old_log_probs", "advantages"):
      if name not in batch:
        raise KeyError(f"the batch has no {name}")
    for name in PER_TOKEN:
      if name in batch and np.shape(batch[name]) != (input_ids.shape[0], width - 1):
        raise ValueError(f"{name} is {np.shape(batch[name])}, not [B, S - 1] = "
                         f"{[input_ids.shape[0], width - 1]}")
    micros = packing.pack(input_ids, batch["attention_mask"], self.buckets, self.budget)
    temperature, seq_len = jnp.float32(temperature), jnp.float32(width - 1)
    advantages = np.asarray(batch["advantages"], np.float32)

    owns_forward = getattr(loss_fn, "owns_forward", False)
    grads, totals, per_micro = None, {}, []
    for m in micros:
      if owns_forward:
        g, metrics = self._grad_owned(self.params, self._rows_of(m),
                                      self._place(loss_fn.lay(m, batch)), loss_fn=loss_fn)
        per_micro.append(metrics)
        grads = g if grads is None else self._add(grads, g)
        continue
      arrays = {"mask": m.lay(np.asarray(batch["response_mask"], np.float32)),
                "old_log_probs": m.lay(np.asarray(batch["old_log_probs"], np.float32)),
                "advantages": m.lay(advantages) if advantages.ndim == 2 else m.lay_rows(advantages)}
      for name in PER_TOKEN[2:]:
        if name in batch:
          arrays[name] = m.lay(np.asarray(batch[name], np.float32))
      if batch_num_tokens is not None:
        arrays["batch_num_tokens"] = np.float32(batch_num_tokens)
      arrays["global_batch_size"] = np.float32(global_batch_size or len(m.index) * loss_fn.dp_size)
      g, metrics = self._grad(self.params, self._rows_of(m), self._place(arrays), temperature,
                              seq_len, loss_fn=loss_fn, count=m.bucket.tokens)
      grads = g if grads is None else self._add(grads, g)
      totals = metrics if not totals else jax.tree.map(jnp.add, totals, metrics)
    if owns_forward:
      grads = self._divide(grads, sum(m["loss/den"] for m in per_micro))

    self.params, self.opt_state, norm = self._update(
        self.params, self.opt_state, grads, jnp.float32(self.schedule(self.step)))
    self.step += 1
    out = (loss_fn.reduce(jax.device_get(per_micro)) if owns_forward else
           {k: float(v) for k, v in jax.device_get(totals).items()})
    out["grad_norm"] = float(norm)
    out["lr"] = self.schedule(self.step)
    out["micro_batches"] = len(micros)
    return out

  def save(self, path) -> None:
    """Writes the parameters, the optimizer state and the step count to the
    directory `path`. The reference copy is not saved: it is the model the
    policy started from."""
    import orbax.checkpoint as ocp  # pylint: disable=g-import-not-at-top

    path = pathlib.Path(path).absolute()
    path.mkdir(parents=True, exist_ok=True)
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(path / "state", {"params": self.params, "opt_state": self.opt_state},
                      force=True)
    checkpointer.wait_until_finished()
    checkpointer.close()
    (path / "policy.json").write_text(json.dumps({"step": self.step}))

  def restore(self, path) -> None:
    """Reads what `save` wrote, onto the shardings of the current state."""
    import orbax.checkpoint as ocp  # pylint: disable=g-import-not-at-top

    path = pathlib.Path(path).absolute()
    target = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding),
                          {"params": self.params, "opt_state": self.opt_state})
    checkpointer = ocp.StandardCheckpointer()
    state = checkpointer.restore(path / "state", target)
    checkpointer.close()
    # Orbax restores a scalar, such as Adam's step count, to one device.
    state = jax.tree.map(lambda x, t: jax.device_put(x, t.sharding), state, target)
    self.params, self.opt_state = state["params"], state["opt_state"]
    self.step = int(json.loads((path / "policy.json").read_text())["step"])
