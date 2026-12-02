"""Shardings of model state inside one device mesh: DP, FSDP and TP.

A model names the logical axes of each parameter, such as `layers`, `embed`
or `heads`, and `RULE` says along which axis of the device mesh a dimension is
sharded, by its name. Tensor parallelism shards the first dimension with one
of the names of `TENSOR_PARALLEL_AXES` along the tensor axis. FSDP then shards
the first other dimension that splits evenly along the data axis, whatever its
name, but never `layers`, which `lax.scan` iterates over. Without either, state
is replicated (data parallelism).

These five names are the ones the rule reads; a model's other names say what a
dimension is and steer nothing.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses

import jax
import numpy as np

DATA_AXIS = "data"
TENSOR_AXIS = "tensor"
TENSOR_PARALLEL_AXES = frozenset({"heads", "kv_heads", "mlp", "vocab"})
SCANNED_AXIS = "layers"

P = jax.sharding.PartitionSpec
LogicalAxes = Callable[[tuple, jax.ShapeDtypeStruct], Sequence[str | None] | None]


@dataclasses.dataclass(frozen=True)
class Row:
  """One row of the rule: the dimension a strategy shards along `mesh_axis`.

  It is the first dimension not yet sharded whose logical axis is in `names`
  (any name when None) and not in `never`. With `must_divide`, a degree that
  does not divide that dimension is refused; without, the dimension is passed
  over for the next one.
  """

  mesh_axis: str
  names: frozenset | None
  never: frozenset = frozenset()
  must_divide: bool = False


# A further strategy is a further row.
RULE = (
    Row(TENSOR_AXIS, TENSOR_PARALLEL_AXES, must_divide=True),   # tensor parallelism
    Row(DATA_AXIS, None, never=frozenset({SCANNED_AXIS})),       # FSDP
)


def spec(
    axes: Sequence[str | None],
    shape: Sequence[int],
    mesh_shape: Mapping[str, int],
    *,
    fsdp: bool,
    name: str = "",
) -> jax.sharding.PartitionSpec:
  """The PartitionSpec of one array with logical `axes`, by `RULE`.

  `name` names the array in the refusal of a degree of tensor parallelism that
  does not divide the dimension named for it.
  """
  out = [None] * len(shape)
  for row in RULE:
    degree = mesh_shape.get(row.mesh_axis, 1)
    if degree == 1 or (row.mesh_axis == DATA_AXIS and not fsdp):
      continue
    for dim, axis in enumerate(axes):
      if out[dim] is not None or axis in row.never:
        continue
      if row.names is not None and axis not in row.names:
        continue
      if shape[dim] % degree:
        if row.must_divide:
          raise ValueError(
              f"the {row.mesh_axis} axis of {degree} devices does not divide the dimension of "
              f"{shape[dim]} named {axis!r}" + (f" of {name}" if name else ""))
        continue
      out[dim] = row.mesh_axis
      break
  # MPMD executables return shardings without trailing Nones, and a train
  # step's inputs must compare equal to its previous outputs.
  while out and out[-1] is None:
    out.pop()
  return P(*out)


def _path_name(path) -> str:
  return "/".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path)


def tree_specs(tree, logical_axes: LogicalAxes, mesh_shape, *, fsdp: bool):
  """PartitionSpecs for parameters, or optimizer state that mirrors them.

  `logical_axes(path, leaf)` names the axes of a leaf; leaves it returns None
  for, such as optimizer step counts, are replicated.
  """

  def leaf_spec(path, leaf):
    axes = logical_axes(path, leaf)
    if axes is None:
      return P()
    return spec(axes, leaf.shape, mesh_shape, fsdp=fsdp, name=_path_name(path))

  return jax.tree_util.tree_map_with_path(leaf_spec, tree)


def without_axis(
    s: jax.sharding.PartitionSpec, axis: str, ndim: int
) -> tuple[str | tuple[str, ...] | None, ...]:
  """The entries of `s` for `ndim` dimensions, with mesh axis `axis` removed."""

  def drop(entry):
    if entry == axis:
      return None
    if isinstance(entry, tuple):
      kept = tuple(a for a in entry if a != axis)
      return kept if len(kept) > 1 else (kept[0] if kept else None)
    return entry

  entries = tuple(s) + (None,) * (ndim - len(s))
  return tuple(drop(e) for e in entries)


def unsharded(tree) -> list[tuple[str, tuple, int]]:
  """The leaves of `tree` that are not sharded along the data axis, as (name,
  shape, bytes): what FSDP left a copy of on every device. `tree` holds arrays
  or ShapeDtypeStructs with their shardings.
  """
  found = []

  def look(path, leaf):
    entries = [e for entry in leaf.sharding.spec
               for e in (entry if isinstance(entry, tuple) else (entry,))]
    if DATA_AXIS not in entries:
      found.append((_path_name(path), tuple(leaf.shape),
                    int(np.prod(leaf.shape)) * np.dtype(leaf.dtype).itemsize))

  jax.tree_util.tree_map_with_path(look, tree)
  return found
