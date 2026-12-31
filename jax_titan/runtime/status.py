"""The host values of the scalars a step returns, the same on every process.

A step's loss and gradient norm are float32 scalars replicated on one device
mesh, a pipeline's last. When every process drives a device of that mesh, each
reads its own replica. Otherwise the lowest process that drives one reads it and
broadcasts the values to every process, together with a count of the processes
that sent and the step: the broadcast sums what each process sends, so no sender
would give zeros and two would double the values, and neither would raise.
Every process calls `read` in the same order, with the same arrays.
"""

from collections.abc import Sequence

# A step travels as float32, which holds an integer exactly below this.
_STEP_MODULUS = 1 << 24


def _check(values) -> list[int]:
  """The processes that hold replicas of `values`; raises unless they are
  replicated float32 scalars on one device mesh."""
  from jax_titan.runtime import placement  # pylint: disable=g-import-not-at-top

  for v in values:
    if v.shape != () or v.dtype.name != "float32" or not v.sharding.is_fully_replicated:
      raise ValueError(f"a step's status is replicated float32 scalars, not {v.dtype.name}"
                       f"{list(v.shape)} placed by {v.sharding}")
  if len({frozenset(v.sharding.device_set) for v in values}) > 1:
    raise ValueError("a step's status scalars lie on different devices")
  return placement.owners(values[0].sharding)


def read(values: Sequence, step: int) -> list[float]:
  """The host values of `values`, jax.Arrays of float32 scalars replicated on
  one device mesh, on every process. `step` is checked to be the same on the
  processes."""
  import jax  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top

  if jax.process_count() == 1:
    return [float(v) for v in values]
  holders = _check(values)
  if len(holders) == jax.process_count():
    return [float(np.asarray(v.addressable_shards[0].data)) for v in values]
  from jax.experimental import multihost_utils  # pylint: disable=g-import-not-at-top

  source = jax.process_index() == holders[0]
  sent = np.zeros(len(values) + 2, np.float32)
  if source:
    sent[:-2] = [float(np.asarray(v.addressable_shards[0].data)) for v in values]
    sent[-2:] = (1.0, step % _STEP_MODULUS)
  got = multihost_utils.broadcast_one_to_all(sent, is_source=source)
  if got[-2] != 1.0 or got[-1] != step % _STEP_MODULUS:
    raise RuntimeError(f"step {step}: the status came from {got[-2]:g} processes, for step "
                       f"{got[-1]:g}: the processes do not read the same step")
  return [float(x) for x in got[:-2]]
