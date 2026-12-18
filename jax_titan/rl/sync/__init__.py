"""The trainer's half of each weight-sync backend, by name.

A weight-sync backend is a sender, in the trainer's process, and a receiver, in
the rollout engine, joined by transport configs that the controller delivers. A
sender is a `Sender`: `setup` returns one opaque, JSON-serializable transport
config per rollout replica, which the controller hands to that replica's
receiver; `connect` joins the transport while the replicas join theirs; for each
weight version, `prepare` returns what the receivers are told of the tensors and
`send` sends them, while the replicas receive; `close` tears the transport
down. After a failed sync the controller starts again from `setup`.

`load(name)` returns the sender class of a backend: one that ships with
jax-titan (`shared_folder`; `vllm_nccl`; AtomRL's `rdma`, which needs torch and
AtomRL in the trainer's process) or one that another package registers in the
entry-point group `jax_titan.weight_sync`. A backend is imported only once it is
loaded.
"""

import abc
from collections.abc import Sequence
import dataclasses
import importlib
import importlib.metadata
from typing import Any, NamedTuple

import numpy as np

GROUP = "jax_titan.weight_sync"
BUILTIN = {
    "shared_folder": "jax_titan.rl.sync.shared_folder:SharedFolderSender",
    "vllm_nccl": "jax_titan.rl.sync.vllm_nccl:VllmNcclSender",
    "rdma": "jax_titan.rl.atomrl_rdma:RdmaSender",
}


@dataclasses.dataclass(frozen=True)
class Replica:
  """A rollout replica as a sender sees it: the ranks that receive, its
  tensor-parallel size times its pipeline-parallel size."""

  ranks: int = 1


class TensorMeta(NamedTuple):
  name: str
  dtype: str
  shape: tuple[int, ...]


def meta_of(tensors: Sequence[tuple[str, Any]]) -> list[TensorMeta]:
  """The name, dtype and shape of each `(name, array)`."""
  return [TensorMeta(name, str(np.dtype(value.dtype)), tuple(value.shape))
          for name, value in tensors]


class Sender(abc.ABC):
  """The trainer's half of a weight-sync backend.

  `capabilities` names what the backend offers, such as `gpu_direct` and the
  engines it reaches (`engine:vllm`, `engine:atom`), for the controller to
  check a configuration against.
  """

  name: str = ""
  capabilities: frozenset[str] = frozenset()

  @abc.abstractmethod
  def setup(self, replicas: Sequence[Replica]) -> list[dict]:
    """One transport config per replica, for its receiver."""

  def connect(self) -> None:
    """Joins the transport, while the replicas join it with their configs."""

  @abc.abstractmethod
  def prepare(self, tensors: Sequence[TensorMeta], version: int) -> dict:
    """What the receivers are told of version `version`'s tensors."""

  @abc.abstractmethod
  def send(self, tensors: Sequence[tuple[str, Any]], version: int) -> dict:
    """Sends the tensors, in the order `prepare` was given them, while the
    receivers receive. Returns timings and sizes for the controller's logs."""

  def close(self) -> None:
    """Tears the transport down."""


def available() -> list[str]:
  """The names `load` accepts."""
  return sorted(set(BUILTIN) | {ep.name for ep in importlib.metadata.entry_points(group=GROUP)})


def load(name: str) -> type[Sender]:
  """The sender class of backend `name`. A backend that ships with jax-titan
  keeps its name: another package's entry point cannot take it."""
  target = BUILTIN.get(name)
  if target is None:
    found = [ep for ep in importlib.metadata.entry_points(group=GROUP) if ep.name == name]
    if not found:
      raise KeyError(f"no weight-sync sender named {name!r}; known: {', '.join(available())}")
    if len(found) > 1:
      raise KeyError(f"{len(found)} packages register a weight-sync sender named {name!r}: "
                     f"{', '.join(ep.value for ep in found)}")
    return found[0].load()
  module, attr = target.split(":")
  return getattr(importlib.import_module(module), attr)
