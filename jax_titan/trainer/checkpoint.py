"""Orbax checkpoints of the training state.

The state is one subtree of parameters and one of optimizer state per stage
of the model, each on its stage's device mesh. Restoring places every array
on the sharding of the target state, so a checkpoint is tied to the cut of the
model into stages and to nothing else of a run's parallelism: it is restored
with other degrees, and with or without a pipeline over the same stages.
`stage_sizes` is the record of the cut that a checkpoint carries. A run of
`--quantization=fp8_delayed` also saves the state of the recipe, its own item.
"""

import math
import pathlib

import jax
import orbax.checkpoint as ocp


def stage_sizes(stage_params) -> list[int]:
  """The number of parameters of each stage: the record of a model's cut. The
  leaves are arrays, ShapeDtypeStructs or Orbax's metadata of arrays."""
  return [sum(math.prod(x.shape) for x in jax.tree.leaves(stage)) for stage in stage_params]


class Checkpointer:
  """Saves every `save_every` steps, keeps the latest `keep` checkpoints.

  Steps count completed training steps, so restoring step `k` resumes with
  the `k`-th step. `meta` is a JSON-serializable dict saved alongside, such as
  the data loader position.
  """

  def __init__(self, directory: str, *, save_every: int = 0, keep: int = 2):
    self._manager = ocp.CheckpointManager(
        pathlib.Path(directory).absolute(),
        options=ocp.CheckpointManagerOptions(
            save_interval_steps=save_every or 1,
            max_to_keep=keep,
            create=True,
        ),
        item_names=("state", "meta", "delayed_state"),
    )
    self._save_every = save_every

  def latest_step(self) -> int | None:
    return self._manager.latest_step()

  def save(self, step: int, state, meta: dict, delayed_state=None, *,
           force: bool = False) -> bool:
    """Saves if `step` is on the interval, or if `force`; returns whether it did.

    Returns once the arrays are in host memory, so `state` and `delayed_state`
    may be donated right after; writing to storage continues in the background.
    """
    if not force and (not self._save_every or step % self._save_every):
      return False
    items = {"state": ocp.args.StandardSave(state), "meta": ocp.args.JsonSave(meta)}
    if delayed_state is not None:
      items["delayed_state"] = ocp.args.StandardSave(delayed_state)
    return self._manager.save(step, args=ocp.args.Composite(**items), force=True)

  def meta(self, step: int) -> dict:
    """The `meta` saved at `step`, without reading an array."""
    return self._manager.restore(
        step, args=ocp.args.Composite(meta=ocp.args.JsonRestore())).meta

  def restore(self, step: int, target):
    """Returns `(state, meta)`; `target` is a pytree of arrays or
    ShapeDtypeStructs giving the shapes, dtypes and shardings to restore to."""
    restored = self._manager.restore(
        step,
        args=ocp.args.Composite(
            state=ocp.args.StandardRestore(target), meta=ocp.args.JsonRestore()
        ),
    )
    return restored.state, restored.meta

  def restore_delayed_state(self, step: int, target):
    """The state of fp8_delayed saved at `step`, restored onto `target`."""
    return self._manager.restore(
        step, args=ocp.args.Composite(delayed_state=ocp.args.StandardRestore(target))
    ).delayed_state

  def close(self):
    """Waits for pending saves to finish."""
    self._manager.wait_until_finished()
    self._manager.close()
