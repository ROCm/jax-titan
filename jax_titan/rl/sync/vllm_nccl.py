"""The `vllm_nccl` option: a torch-free sender for vLLM's `nccl` weight-transfer
backend.

vLLM (v0.31.0: vllm/distributed/weight_transfer/nccl_common.py and
nccl_engine.py) receives weights by NCCL broadcast from rank 0 of a group of the
trainer and every rollout worker. A trainer without torch mints the group's
unique id and hands it to the workers' `init_weight_transfer_engine` as
`nccl_unique_id_b64`, in standard base64, with the group's size and each
replica's first rank, `rank_offset`. There is no barrier: every rank enters
init at once, and each worker issues a one-element all-reduce right after
`ncclCommInitRank`, which the sender matches before anything else, or every rank
deadlocks. For each version the workers are given the tensors' names, dtypes
and shapes in `update_weights` and receive them in that order, one broadcast
each (`packed: false`), loading each through the model's own loader.

The sender broadcasts from one trainer GPU, out of JAX buffers: a tensor is
placed on that GPU and, once ready, RCCL reads it at its
`unsafe_buffer_pointer()`, on a stream of the sender's that is synchronized
before the buffer is let go.
"""

import base64
from collections.abc import Sequence
import time
from typing import Any

import numpy as np

from jax_titan.rl import sync
from jax_titan.rl.sync import rccl


class VllmNcclSender(sync.Sender):
  """Sends from `device`, by default the process's local device
  `device_index`, through the NCCL and GPU runtime libraries `library` and
  `runtime_library` (`jax_titan.rl.sync.rccl` finds them by default)."""

  name = "vllm_nccl"
  capabilities = frozenset({"gpu_direct", "engine:vllm"})

  def __init__(self, *, device=None, device_index: int = 0, library: str | None = None,
               runtime_library: str | None = None, nccl: rccl.Nccl | None = None,
               runtime: rccl.Runtime | None = None):
    import jax  # pylint: disable=g-import-not-at-top

    self.device = device if device is not None else jax.local_devices()[device_index]
    self._nccl = nccl or rccl.Nccl(library)
    self._runtime = runtime or rccl.Runtime(runtime_library)
    self._unique_id = None
    self._comm = None
    self._stream = None
    self.world_size = 0

  def _set_device(self) -> None:
    self._runtime.set_device(int(self.device.local_hardware_id or 0))

  def setup(self, replicas: Sequence[sync.Replica]) -> list[dict]:
    self.close()
    self._unique_id = self._nccl.unique_id()
    encoded = base64.b64encode(self._unique_id).decode("ascii")
    self.world_size = 1 + sum(r.ranks for r in replicas)
    configs, offset = [], 1
    for replica in replicas:
      configs.append({"nccl_unique_id_b64": encoded, "rank_offset": offset,
                      "world_size": self.world_size, "packed": False})
      offset += replica.ranks
    return configs

  def connect(self) -> None:
    import jax  # pylint: disable=g-import-not-at-top

    if self._unique_id is None:
      raise RuntimeError("setup() comes before connect()")
    self._set_device()
    self._stream = self._runtime.stream_create()
    self._comm = self._nccl.comm_init_rank(self.world_size, self._unique_id, 0)
    warm = jax.device_put(np.zeros(1, np.float32), self.device)
    warm.block_until_ready()
    pointer = warm.unsafe_buffer_pointer()
    self._nccl.all_reduce(pointer, pointer, 1, rccl.DTYPES[np.dtype(np.float32)], rccl.SUM,
                          self._comm, self._stream)
    self._runtime.stream_synchronize(self._stream)

  def prepare(self, tensors: Sequence[sync.TensorMeta], version: int) -> dict:
    for meta in tensors:
      if np.dtype(meta.dtype) not in rccl.DTYPES:
        raise ValueError(f"{meta.name} is {meta.dtype}, which NCCL does not send")
    return {"names": [m.name for m in tensors], "dtype_names": [str(m.dtype) for m in tensors],
            "shapes": [list(m.shape) for m in tensors]}

  def send(self, tensors: Sequence[tuple[str, Any]], version: int) -> dict:
    import jax  # pylint: disable=g-import-not-at-top

    if self._comm is None:
      raise RuntimeError("connect() comes before send()")
    self._set_device()
    start, total = time.perf_counter(), 0
    for _, value in tensors:
      array = jax.device_put(value, self.device)
      array.block_until_ready()
      pointer = array.unsafe_buffer_pointer()
      self._nccl.broadcast(pointer, pointer, int(array.size), rccl.DTYPES[np.dtype(array.dtype)],
                           0, self._comm, self._stream)
      self._runtime.stream_synchronize(self._stream)
      total += array.nbytes
      del array
    seconds = time.perf_counter() - start
    return {"bytes": total, "tensors": len(tensors), "seconds": seconds,
            "gbps": total * 8 / max(seconds, 1e-9) / 1e9, "version": int(version)}

  def close(self) -> None:
    if self._comm is not None:
      self._nccl.comm_destroy(self._comm)
      self._comm = None
    if self._stream is not None:
      self._runtime.stream_destroy(self._stream)
      self._stream = None
