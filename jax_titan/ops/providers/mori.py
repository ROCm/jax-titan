"""MORI CCO runtime and the Gluon FSDP gate-weight gradient provider."""

from __future__ import annotations

from collections.abc import Sequence
import concurrent.futures
import contextlib
import contextvars
import ctypes
import dataclasses
import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan.ops import native
from jax_titan.ops import registry
from jax_titan.ops.registry import Impl

_PACKET_WORDS = 8
_PER_RANK_VMM_BYTES = 256 * 1024 * 1024
_CURRENT_PACKET = contextvars.ContextVar("jax_titan_mori_packet", default=None)
_ROWS = 65536
_M = 4096
_N = 14336


class _Hip:
  def __init__(self):
    self.lib = ctypes.CDLL("libamdhip64.so")
    self.lib.hipSetDevice.argtypes = [ctypes.c_int]
    self.lib.hipSetDevice.restype = ctypes.c_int
    self.lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    self.lib.hipMemset.restype = ctypes.c_int

  @staticmethod
  def _check(status: int, name: str):
    if status:
      raise RuntimeError(f"{name} failed with HIP status {status}")

  def set_device(self, device: int):
    self._check(self.lib.hipSetDevice(device), "hipSetDevice")

  def zero(self, ptr: int, size: int):
    self._check(self.lib.hipMemset(ptr, 0, size), "hipMemset")


@dataclasses.dataclass
class _Rank:
  comm: Any
  memory: Any
  window: Any
  dev_comm: Any


def _words(*values: int) -> np.ndarray:
  words = []
  for value in values:
    words.extend((value & 0xFFFFFFFF, (value >> 32) & 0xFFFFFFFF))
  return np.asarray(words, dtype=np.uint32)


class Runtime:
  """One CCO communicator, SDMA queue and symmetric arena per local device.

  `packet` is a `[world, 8]` uint32 array sharded over the data axis. Each
  rank's row holds its device communicator, window handle and arena pointer
  as 64-bit pairs, then its rank and the world size.
  """

  def __init__(self, ranks, packet):
    self._ranks = ranks
    self.packet = packet
    self._closed = False

  @classmethod
  def create(
      cls,
      devices: Sequence[jax.Device],
      mesh: jax.sharding.Mesh,
      arena_bytes: int | None = None,
  ) -> Runtime:
    """Creates one-process CCO resources and their sharded device packets.

    The arena defaults to the size `wgrad.GATE_UP` lays out.
    """
    from jax_titan import parallel  # pylint: disable=g-import-not-at-top

    if os.environ.get("MORI_ENABLE_SDMA", "1").lower() not in ("1", "true", "on"):
      raise RuntimeError("mori_gluon requires MORI_ENABLE_SDMA=1")
    os.environ.setdefault("MORI_ENABLE_SDMA", "1")
    world = len(devices)
    if world != 8:
      raise ValueError(f"mori_gluon currently requires 8 local devices, got {world}")
    if mesh.shape[parallel.DATA_AXIS] != world or mesh.shape[parallel.TENSOR_AXIS] != 1:
      raise ValueError(
          "mori_gluon requires an 8-way data mesh with tensor_parallel=1, "
          f"got {mesh.shape}"
      )
    if arena_bytes is None:
      from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top

      arena_bytes = wgrad.GATE_UP.arena_bytes
    if arena_bytes <= 0 or arena_bytes > _PER_RANK_VMM_BYTES:
      raise ValueError(
          f"CCO arena must be in (0, {_PER_RANK_VMM_BYTES}], got {arena_bytes}"
      )

    from mori.cco import CCODevCommRequirements  # pylint: disable=g-import-not-at-top
    from mori.cco import Communicator  # pylint: disable=g-import-not-at-top
    from mori.cco import GDA_CONNECTION_NONE  # pylint: disable=g-import-not-at-top

    hip = _Hip()
    uid = Communicator.get_unique_id()

    def create_rank(rank):
      hip.set_device(rank)
      comm = Communicator.init(
          world, rank, uid, per_rank_vmm=_PER_RANK_VMM_BYTES
      )
      memory = comm.alloc_mem(arena_bytes)
      window = comm.register_window(memory.ptr, memory.size)
      requirements = CCODevCommRequirements()
      requirements.gda_connection_type = GDA_CONNECTION_NONE
      requirements.gda_context_count = 0
      requirements.gda_signal_count = 0
      requirements.gda_counter_count = 0
      requirements.sdma_queue_count = 1
      dev_comm = comm.create_dev_comm(requirements)
      hip.zero(window.local_ptr, window.size)
      return _Rank(comm, memory, window, dev_comm)

    with concurrent.futures.ThreadPoolExecutor(max_workers=world) as pool:
      ranks = list(pool.map(create_rank, range(world)))

    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
    )
    local = []
    for device, rank, resource in zip(devices, range(world), ranks):
      packet = _words(resource.dev_comm.ptr, resource.window.handle,
                      resource.window.local_ptr)
      packet = np.concatenate(
          [packet, np.asarray([rank, world], dtype=np.uint32)]
      ).reshape(1, _PACKET_WORDS)
      local.append(jax.device_put(packet, device))
    packet = jax.make_array_from_single_device_arrays(
        (world, _PACKET_WORDS), sharding, local
    )
    return cls(ranks, packet)

  def close(self) -> None:
    """Releases the packet, arenas, device communicators and communicators."""
    if self._closed:
      return
    self._closed = True
    self.packet.delete()
    hip = _Hip()

    def destroy(item):
      rank, resource = item
      hip.set_device(rank)
      resource.comm.destroy()

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(self._ranks)) as pool:
      list(pool.map(destroy, enumerate(self._ranks)))
    self._ranks.clear()


@contextlib.contextmanager
def bind_resources(packet: jax.Array):
  """Makes a traced CCO packet visible to `swiglu` while a step is traced."""
  token = _CURRENT_PACKET.set(packet)
  try:
    yield
  finally:
    _CURRENT_PACKET.reset(token)


@jax.custom_vjp
def _swiglu(x, w_gate, w_up, w_down, packet):
  del packet
  return native.swiglu(x, w_gate, w_up, w_down)


def _swiglu_fwd(x, w_gate, w_up, w_down, packet):
  return native.swiglu(x, w_gate, w_up, w_down), (
      x, w_gate, w_up, w_down, packet
  )


def _swiglu_bwd(residuals, dy):
  from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top

  x, w_gate, w_up, w_down, packet = residuals
  x2 = x.reshape(-1, x.shape[-1])
  dy2 = dy.reshape(-1, dy.shape[-1])
  gate = x2 @ w_gate
  up = x2 @ w_up
  activated = jax.nn.silu(gate)
  hidden = activated * up
  d_hidden = dy2 @ w_down.T
  d_up = d_hidden * activated
  _, silu_vjp = jax.vjp(jax.nn.silu, gate)
  d_gate = silu_vjp(d_hidden * up)[0]
  d_w_gate = wgrad.reduce_scatter(x2, d_gate, packet)
  d_w_up = x2.T @ d_up
  d_w_down = hidden.T @ dy2
  d_x = d_gate @ w_gate.T + d_up @ w_up.T
  return (
      d_x.reshape(x.shape),
      d_w_gate,
      d_w_up,
      d_w_down,
      None,
  )


_swiglu.defvjp(_swiglu_fwd, _swiglu_bwd)


def swiglu(x, w_gate, w_up, w_down):
  packet = _CURRENT_PACKET.get()
  if packet is None:
    return native.swiglu(x, w_gate, w_up, w_down)
  return _swiglu(x, w_gate, w_up, w_down, packet)


def _swiglu_supports(x, w_gate, w_up, w_down):
  if _CURRENT_PACKET.get() is None:
    return "needs an FSDP Layout CCO runtime"
  if registry.under_vmap(x, w_gate, w_up, w_down):
    return "does not run under jax.vmap"
  if x.dtype != jnp.bfloat16:
    return f"needs bf16 activations, not {x.dtype}"
  rows = x.size // x.shape[-1]
  if rows != _ROWS:
    return f"needs {_ROWS} rows, not {rows}"
  expected = ((_M, _N), (_M, _N), (_N, _M))
  if (w_gate.shape, w_up.shape, w_down.shape) != expected:
    return (
        "needs Llama 3.1 8B SwiGLU weights "
        f"{expected}, got {(w_gate.shape, w_up.shape, w_down.shape)}"
    )
  return None


def gluon():
  """The shape-gated Gluon gate dW plus MORI SDMA reduce-scatter provider."""
  if jax.devices()[0].platform != "gpu":
    raise RuntimeError("mori_gluon requires the ROCm backend")
  from jax_triton import triton_lib  # pylint: disable=g-import-not-at-top

  arch = triton_lib.triton_kernel_call_lib.get_arch_details(0).split(":")[0]
  if arch != "gfx950":
    raise RuntimeError(f"mori_gluon requires gfx950, got {arch}")
  core_count = getattr(jax.devices()[0], "core_count", None)
  if core_count not in (None, 256):
    raise RuntimeError(
        f"mori_gluon requires 256 CUs per device, got {core_count}"
    )
  return {
      "swiglu": Impl(
          swiglu,
          "Gluon KM,KN gate dW + MORI CCO SDMA reduce-scatter",
          _swiglu_supports,
      )
  }
