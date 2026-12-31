"""Orbax checkpoints of the training state.

The state is one subtree of parameters and one of optimizer state per stage
of the model, each on its stage's device mesh. Restoring places every array
on the sharding of the target state, so a checkpoint is tied to the cut of the
model into stages and to nothing else of a run's parallelism: it is restored
with other degrees, and with or without a pipeline over the same stages.
`stage_sizes` is the record of the cut that a checkpoint carries. A run of
`--quantization=fp8_delayed` also saves the state of the recipe, its own item.

In a run of several processes (`jax_titan.runtime`) every process saves and
restores together. When every stage's device mesh spans every process, the
checkpoint is the one a single process writes. When a stage's device mesh lies
in some of the processes only, as when each stage of a pipeline has a host of
its own, Orbax can write its arrays neither from a process that holds none of
them nor from one that holds all of them, which it takes for pmap's host-local
arrays. Each stage is then a checkpoint of its own, `stages/<stage>/<step>`,
written by the processes of its device mesh alone, and the step's `meta` says
so (`"state": "stages"`). Either form restores into every layout of the same
stages, on any number of processes; a process reads only the stages it holds.
A step counts once every part of it is written, and a run of several processes
keeps the latest `keep` such steps itself.
"""

import math
import pathlib
import types

import jax
import numpy as np
import orbax.checkpoint as ocp
from orbax.checkpoint import type_handlers
from orbax.checkpoint._src.serialization import jax_array_handlers

from jax_titan.runtime import commits
from jax_titan.runtime import distributed
from jax_titan.runtime import placement

# meta["state"] of a checkpoint whose stages are checkpoints of their own.
STAGES = commits.STAGES


def stage_sizes(stage_params) -> list[int]:
  """The number of parameters of each stage: the record of a model's cut. The
  leaves are arrays, ShapeDtypeStructs or Orbax's metadata of arrays."""
  return [sum(math.prod(x.shape) for x in jax.tree.leaves(stage)) for stage in stage_params]


def stage_processes(state) -> list[list[int]]:
  """The processes that hold each stage of `state`, `(params, opt_states)` of
  arrays or ShapeDtypeStructs with shardings."""
  params, opt_states = state
  return [sorted({p for leaf in jax.tree.leaves(stage) if hasattr(leaf, "sharding")
                  for p in placement.owners(leaf.sharding)})
          for stage in zip(params, opt_states)]


class _OneProcess:
  """`jax` with a count of one process."""

  def __getattr__(self, name):
    return getattr(jax, name)

  @staticmethod
  def process_count():
    return 1


# ArrayHandler.serialize refuses, in a run of several processes, an array that one process holds
# whole, as pmap's host-local arrays are. A stage on one process is a global array instead, which
# every process holds with one sharding and its process alone writes: this copy of serialize reads
# the count of processes as one, and is otherwise Orbax's.
_serialize_whole = types.FunctionType(
    jax_array_handlers.ArrayHandler.serialize.__code__,
    {**vars(jax_array_handlers), "jax": _OneProcess()}, "serialize",
    jax_array_handlers.ArrayHandler.serialize.__defaults__)


class _WholeArrayHandler(jax_array_handlers.ArrayHandler):
  """Orbax's ArrayHandler for the arrays of a stage that one process holds."""

  async def serialize(self, values, infos, args=None):
    return await _serialize_whole(self, values, infos, args)


def _stage_handler(procs: list[int], options) -> ocp.PyTreeCheckpointHandler:
  """The handler of one stage's checkpoint, written by the processes `procs`,
  the first of which writes its metadata."""
  arrays = _WholeArrayHandler if len(procs) == 1 else jax_array_handlers.ArrayHandler
  registry = type_handlers.create_type_handler_registry(
      (int, type_handlers.ScalarHandler()), (float, type_handlers.ScalarHandler()),
      (np.number, type_handlers.ScalarHandler()), (np.ndarray, type_handlers.NumpyHandler()),
      (jax.Array, arrays(primary_host=procs[0])))
  return ocp.PyTreeCheckpointHandler(multiprocessing_options=options,
                                     type_handler_registry=registry)


class Checkpointer:
  """Saves every `save_every` steps, keeps the latest `keep` checkpoints, or
  every one with `keep=None`.

  Steps count completed training steps, so restoring step `k` resumes with
  the `k`-th step. `meta` is a JSON-serializable dict saved alongside, such as
  the data loader position. Every process of a run makes the same calls.
  """

  def __init__(self, directory: str, *, save_every: int = 0, keep: int | None = 2):
    self._directory = pathlib.Path(directory).absolute()
    self._keep = keep
    self._processes = jax.process_count()
    self._manager = ocp.CheckpointManager(
        self._directory,
        options=ocp.CheckpointManagerOptions(
            save_interval_steps=save_every or 1,
            # Several processes keep only steps that every one of them has written (_commit).
            max_to_keep=keep if self._processes == 1 else None,
            create=True,
        ),
        item_names=("state", "meta", "delayed_state"),
    )
    self._save_every = save_every
    self._stages = {}

  def _stage_manager(self, stage: int, procs: list[int]) -> ocp.CheckpointManager:
    """The manager of `stage`'s own checkpoints, over the processes `procs`."""
    key = (stage, tuple(procs))
    if key not in self._stages:
      path = self._directory / STAGES / str(stage)
      some = len(procs) < self._processes
      if some:
        # Orbax refuses to create the directory of a manager over some of the processes.
        path.mkdir(parents=True, exist_ok=True)
      options = ocp.options.MultiprocessingOptions(
          primary_host=procs[0], active_processes=set(procs) if some else None,
          barrier_sync_key_prefix=f"{STAGES}_{stage}_" + "_".join(map(str, procs)))
      self._stages[key] = ocp.CheckpointManager(
          path,
          options=ocp.CheckpointManagerOptions(max_to_keep=None, create=not some,
                                               multiprocessing_options=options),
          item_names=("state",),
          item_handlers={"state": _stage_handler(procs, options)},
      )
    return self._stages[key]

  def latest_step(self) -> int | None:
    """The latest step whose every part is written."""
    for step in sorted(self._manager.all_steps(read=True), reverse=True):
      if self._complete(step):
        return step
    return None

  def _complete(self, step: int) -> bool:
    return commits.complete(self._directory, step)

  def save(self, step: int, state, meta: dict, delayed_state=None, *,
           force: bool = False) -> bool:
    """Saves if `step` is on the interval, or if `force`; returns whether it did.

    Returns once the arrays are in host memory, so `state` and `delayed_state`
    may be donated right after; writing to storage continues in the background.
    """
    if not force and (not self._save_every or step % self._save_every):
      return False
    holders = None
    if self._processes > 1:
      self._commit()
      holders = stage_processes(state)
    if holders is None or all(len(procs) == self._processes for procs in holders):
      items = {"state": ocp.args.StandardSave(state), "meta": ocp.args.JsonSave(meta)}
      if delayed_state is not None:
        items["delayed_state"] = ocp.args.StandardSave(delayed_state)
      return self._manager.save(step, args=ocp.args.Composite(**items), force=True)
    if delayed_state is not None:
      raise NotImplementedError("the state of fp8_delayed is saved only with every stage on "
                                "every process")
    params, opt_states = state
    for stage, procs in enumerate(holders):
      if jax.process_index() in procs:
        part = ocp.args.PyTreeSave((params[stage], opt_states[stage]))
        self._stage_manager(stage, procs).save(step, args=ocp.args.Composite(state=part),
                                               force=True)
    meta = {**meta, "state": STAGES, "stage_processes": holders}
    return self._manager.save(step, args=ocp.args.Composite(meta=ocp.args.JsonSave(meta)),
                              force=True)

  def wait_until_finished(self) -> None:
    """Waits until this process has written its parts of the steps saved so far."""
    self._manager.wait_until_finished()
    for manager in self._stages.values():
      manager.wait_until_finished()

  def _commit(self) -> None:
    """Waits until every process has written its parts of the steps saved so
    far, and deletes all but the latest `keep` steps that are complete."""
    self.wait_until_finished()
    distributed.barrier("checkpoint")
    if not self._keep:
      return
    complete = [s for s in sorted(self._manager.all_steps(read=True)) if self._complete(s)]
    for step in complete[:-self._keep]:
      for manager in self._stages.values():
        if step in manager.all_steps(read=True):
          manager.delete(step)
      self._manager.delete(step)

  def meta(self, step: int) -> dict:
    """The `meta` saved at `step`, without reading an array."""
    return self._manager.restore(
        step, args=ocp.args.Composite(meta=ocp.args.JsonRestore())).meta

  def restore(self, step: int, target, *, discard_after: bool = True):
    """Returns `(state, meta)`; `target` is a pytree of arrays or
    ShapeDtypeStructs giving the shapes, dtypes and shardings to restore to.

    With `discard_after`, the parts of later steps that a failure cut off are
    deleted, as a run that resumes into this directory would write them again.
    """
    meta = self.meta(step)
    if meta.get("state") == STAGES:
      holders = stage_processes(target)
      if discard_after:
        self._discard_incomplete_after(step, holders)
      return self._restore_stages(step, target, holders), meta
    if self._processes == 1 or all(len(procs) == self._processes
                                   for procs in stage_processes(target)):
      restored = self._manager.restore(
          step,
          args=ocp.args.Composite(
              state=ocp.args.StandardRestore(target), meta=ocp.args.JsonRestore()
          ),
      )
      return restored.state, restored.meta
    return self._restore_held(step, target), meta

  def _restore_stages(self, step: int, target, holders):
    """The state of `target` from a checkpoint of one item per stage: each stage
    read by the processes that hold it in `target`."""
    params, opt_states = target
    out = []
    for stage, procs in enumerate(holders):
      part = (params[stage], opt_states[stage])
      if jax.process_index() in procs:
        args = ocp.args.PyTreeRestore(
            item=part, restore_args=ocp.checkpoint_utils.construct_restore_args(part))
        got = self._stage_manager(stage, procs).restore(
            step, args=ocp.args.Composite(state=args)).state
        if jax.tree.structure(got) != jax.tree.structure(part):
          raise ValueError(f"stage {stage} of the checkpoint of step {step} holds another tree")
        out.append(got)
      else:
        out.append(jax.tree.map(placement.empty, part))
    return tuple(p for p, _ in out), tuple(o for _, o in out)

  def _restore_held(self, step: int, target):
    """The state of `target` from a checkpoint of one tree, each process reading
    only the arrays whose devices it drives."""
    def held(leaf):
      return jax.process_index() in placement.owners(leaf.sharding)

    item = jax.tree.map(lambda t: t if held(t) else ocp.PLACEHOLDER, target)
    reader = ocp.CheckpointManager(
        self._directory, options=ocp.CheckpointManagerOptions(create=False),
        item_names=("state",), item_handlers={"state": ocp.PyTreeCheckpointHandler()})
    args = ocp.args.PyTreeRestore(
        item=item, restore_args=ocp.checkpoint_utils.construct_restore_args(item))
    got = reader.restore(step, args=ocp.args.Composite(state=args)).state
    reader.close()
    return jax.tree.map(lambda g, t: placement.empty(t) if g is ocp.PLACEHOLDER else g,
                        got, target)

  def _discard_incomplete_after(self, step: int, holders) -> None:
    """Deletes the parts of steps after `step` that a run cut off, which a run
    resumed from `step` would write again."""
    complete = {s for s in self._manager.all_steps(read=True) if self._complete(s)}
    for stage, procs in enumerate(holders):
      if jax.process_index() in procs:
        manager = self._stage_manager(stage, procs)
        for s in manager.all_steps(read=True):
          if s > step and s not in complete:
            manager.delete(s)
    for s in self._manager.all_steps(read=True):
      if s > step and s not in complete:
        self._manager.delete(s)

  def restore_delayed_state(self, step: int, target):
    """The state of fp8_delayed saved at `step`, restored onto `target`."""
    return self._manager.restore(
        step, args=ocp.args.Composite(delayed_state=ocp.args.StandardRestore(target))
    ).delayed_state

  def close(self):
    """Waits for pending saves to finish."""
    self._manager.wait_until_finished()
    for manager in self._stages.values():
      manager.wait_until_finished()
    if self._processes > 1:
      self._commit()
    for manager in self._stages.values():
      manager.close()
    self._manager.close()
