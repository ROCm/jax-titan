"""MORI CCO runtime resources for Gluon FSDP operators."""

from __future__ import annotations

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
_DEFAULT_ARENA_BYTES = 128 * 1024 * 1024
_PER_RANK_VMM_BYTES = 256 * 1024 * 1024
_CURRENT_PACKET = contextvars.ContextVar("jax_titan_mori_packet", default=None)
_CURRENT_PLAN = contextvars.ContextVar("jax_titan_mori_plan", default=None)


@dataclasses.dataclass(frozen=True)
class Plan:
  """A precompiled persistent compute/communication allocation."""

  name: str
  workers: int
  reducers: int
  reduce_block: int
  role_switch: bool
  implementation: str = "one_launch"


PLANS = {
    "b2": Plan("b2", 248, 0, 1024, False, implementation="b2"),
    "v9_fused": Plan(
        "v9_fused",
        248,
        56,
        32,
        False,
        implementation="v9_fused",
    ),
    "v9_async": Plan(
        "v9_async",
        248,
        56,
        32,
        False,
        implementation="v9_fused",
    ),
    "v9_async_2call": Plan(
        "v9_async_2call",
        248,
        256,
        1024,
        False,
        implementation="v9_two_launch",
    ),
    "v9_split_stream": Plan(
        "v9_split_stream",
        248,
        56,
        32,
        False,
        implementation="v9_split_stream",
    ),
    "v9_epilogue": Plan(
        "v9_epilogue",
        256,
        256,
        1024,
        False,
        implementation="v9_epilogue",
    ),
    "v9_epilogue_drain": Plan(
        "v9_epilogue_drain",
        256,
        256,
        1024,
        False,
        implementation="v9_epilogue_drain",
    ),
    "v9_epilogue_r128": Plan(
        "v9_epilogue_r128",
        256,
        128,
        1024,
        False,
        implementation="v9_epilogue_r128",
    ),
    "aggressive": Plan("aggressive", 248, 0, 8192, True),
    "balanced": Plan("balanced", 224, 24, 2048, True),
    "eco": Plan("eco", 192, 56, 4096, True),
    "fixed": Plan("fixed", 192, 56, 16384, False),
    "oracle": Plan("oracle", 0, 0, 0, False, implementation="oracle"),
}


def _power_cap_ratio() -> float | None:
  """Returns the lowest local GPU power-cap/max-cap ratio."""
  try:
    from jax_titan.observability import env as env_lib  # pylint: disable=g-import-not-at-top

    amdsmi = env_lib._amdsmi()  # pylint: disable=protected-access
    if amdsmi is None:
      return None

    amdsmi.amdsmi_init()
    try:
      ratios = []
      for handle in amdsmi.amdsmi_get_processor_handles():
        info = amdsmi.amdsmi_get_power_cap_info(handle)
        cap, maximum = info.get("power_cap"), info.get("max_power_cap")
        if isinstance(cap, (int, float)) and isinstance(maximum, (int, float)) and maximum:
          ratios.append(cap / maximum)
      return min(ratios) if ratios else None
    finally:
      amdsmi.amdsmi_shut_down()
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def resolve_plan(name: str = "auto") -> Plan:
  """Resolves a static plan once, before JAX traces the training step."""
  name = os.environ.get("JAX_TITAN_MORI_PLAN", name)
  if name != "auto":
    if name not in PLANS:
      raise ValueError(
          f"unknown MORI plan {name!r}; choose auto or {', '.join(PLANS)}"
      )
    return PLANS[name]
  return PLANS["b2"]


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
  """One CCO communicator, SDMA queue and symmetric arena per local device."""

  def __init__(self, ranks, packet):
    self._ranks = ranks
    self.packet = packet
    self._closed = False

  @classmethod
  def create(cls, devices, mesh, arena_bytes: int = _DEFAULT_ARENA_BYTES):
    """Creates one-process CCO resources and their sharded device packets."""
    if os.environ.get("MORI_ENABLE_SDMA", "1").lower() not in ("1", "true", "on"):
      raise RuntimeError("mori_gluon requires MORI_ENABLE_SDMA=1")
    os.environ.setdefault("MORI_ENABLE_SDMA", "1")
    if len(devices) != 8:
      raise ValueError(f"mori_gluon currently requires 8 local devices, got {len(devices)}")
    if arena_bytes <= 0 or arena_bytes > _PER_RANK_VMM_BYTES:
      raise ValueError(
          f"CCO arena must be in (0, {_PER_RANK_VMM_BYTES}], got {arena_bytes}"
      )

    from mori.cco import CCODevCommRequirements  # pylint: disable=g-import-not-at-top
    from mori.cco import Communicator  # pylint: disable=g-import-not-at-top
    from mori.cco import GDA_CONNECTION_NONE  # pylint: disable=g-import-not-at-top

    hip = _Hip()
    uid = Communicator.get_unique_id()
    world = len(devices)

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

    import jax  # pylint: disable=g-import-not-at-top
    from jax_titan import parallel  # pylint: disable=g-import-not-at-top

    if mesh.shape[parallel.DATA_AXIS] != world or mesh.shape[parallel.TENSOR_AXIS] != 1:
      for rank in ranks:
        rank.comm.destroy()
      raise ValueError(
          "mori_gluon requires an 8-way data mesh with tensor_parallel=1, "
          f"got {mesh.shape}"
      )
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

  def close(self):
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
def bind_resources(packet, plan: Plan | None = None):
  """Makes a traced CCO packet visible to semantic provider calls."""
  packet_token = _CURRENT_PACKET.set(packet)
  plan_token = _CURRENT_PLAN.set(plan or resolve_plan())
  try:
    yield
  finally:
    _CURRENT_PLAN.reset(plan_token)
    _CURRENT_PACKET.reset(packet_token)


def current_packet():
  """Returns the packet bound by the trainer while it traces a training step."""
  packet = _CURRENT_PACKET.get()
  if packet is None:
    raise RuntimeError("mori_gluon is not bound to a Layout CCO runtime")
  return packet


def current_plan() -> Plan:
  """Returns the persistent plan selected before tracing."""
  plan = _CURRENT_PLAN.get()
  if plan is None:
    raise RuntimeError("mori_gluon has no selected persistent plan")
  return plan


def runtime_arena_bytes(plan: Plan | None = None) -> int:
  """Symmetric bytes per rank required by the selected dW implementation."""
  plan = plan or resolve_plan()
  if plan.implementation == "b2":
    from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top

    return wgrad.GATE_UP_B2.problem.arena_bytes
  if plan.implementation == "v9_fused":
    from jax_titan.ops.kernels.gluon_mori.experimental import b2_intra_v9  # pylint: disable=g-import-not-at-top

    return b2_intra_v9.ONE_ARENA_BYTES
  if plan.implementation in (
      "v9_two_launch",
      "v9_split_stream",
      "v9_epilogue",
      "v9_epilogue_drain",
      "v9_epilogue_r128",
  ):
    from jax_titan.ops.kernels.gluon_mori.experimental import b2_intra_v9  # pylint: disable=g-import-not-at-top

    return b2_intra_v9.PROBLEM.arena_bytes
  from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top

  return _mori_gluon._PATHB_ARENA_BYTES


def resource_query(packet):
  """Queries each packet through a Gluon kernel linked with MORI CCO bitcode."""
  from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top

  return _mori_gluon.resource_query(packet)


def sdma_ring(packet, source, epoch: int):
  """Returns rows received from the previous rank through MORI SDMA."""
  from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top

  return _mori_gluon.sdma_ring(packet, source, epoch)


def gluon_sdma_ring(
    packet,
    source,
    epoch: int,
    *,
    coop=None,
    signal_per_copy: bool = False,
    num_warps: int = 1,
):
  """The same ring with the CCO calls emitted directly by Gluon."""
  from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top

  kwargs = {
      "signal_per_copy": signal_per_copy,
      "num_warps": num_warps,
  }
  if coop is not None:
    kwargs["coop"] = coop
  return _mori_gluon.gluon_sdma_ring(
      packet, source, epoch, **kwargs
  )


def gluon_signal_count(packet):
  """Returns the signal count produced by the previous rank."""
  from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top

  return _mori_gluon.gluon_signal_count(packet)


@jax.custom_vjp
def _swiglu(x, w_gate, w_up, w_down, packet):
  del packet
  return native.swiglu(x, w_gate, w_up, w_down)


def _swiglu_fwd(x, w_gate, w_up, w_down, packet):
  return native.swiglu(x, w_gate, w_up, w_down), (
      x, w_gate, w_up, w_down, packet
  )


def _swiglu_bwd(residuals, dy):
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

  plan = current_plan()
  if plan.implementation == "oracle":
    from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top

    d_w_gate = _mori_gluon.dw_reduce_scatter(x2, d_gate, packet)
  elif plan.implementation == "v9_fused":
    from jax_titan.ops.kernels.gluon_mori.experimental import b2_intra_v9  # pylint: disable=g-import-not-at-top

    gate_wgrad = b2_intra_v9.reduce_scatter_one_launch
    stream = os.environ.get("JAX_TITAN_MORI_STREAM")
    if plan.name == "v9_async":
      stream = stream or "1"
    if stream:
      from jax.experimental.compute_on import compute_on  # pylint: disable=g-import-not-at-top

      gate_wgrad = compute_on(
          gate_wgrad,
          compute_type=f"gpu_stream:{stream}",
          out_memory_spaces=jax.memory.Space.Device,
      )
    d_w_gate = gate_wgrad(x2, d_gate, packet)
  elif plan.implementation == "v9_two_launch":
    from jax.experimental.compute_on import compute_on  # pylint: disable=g-import-not-at-top
    from jax_titan.ops.kernels.gluon_mori.experimental import b2_intra_v9  # pylint: disable=g-import-not-at-top

    stream = os.environ.get("JAX_TITAN_MORI_STREAM", "1")
    gate_wgrad = compute_on(
        b2_intra_v9.reduce_scatter_two_launch,
        compute_type=f"gpu_stream:{stream}",
        out_memory_spaces=jax.memory.Space.Device,
    )
    d_w_gate = gate_wgrad(x2, d_gate, packet)
  elif plan.implementation == "v9_split_stream":
    from jax.experimental.compute_on import compute_on  # pylint: disable=g-import-not-at-top
    from jax_titan.ops.kernels.gluon_mori.experimental import b2_intra_v9  # pylint: disable=g-import-not-at-top

    partials = b2_intra_v9.split_partial_wgrad(x2, d_gate)
    stream = os.environ.get("JAX_TITAN_MORI_STREAM", "1")
    reduce_partials = compute_on(
        b2_intra_v9.split_reduce_partials,
        compute_type=f"gpu_stream:{stream}",
        out_memory_spaces=jax.memory.Space.Device,
    )
    d_w_gate = reduce_partials(partials, packet)
  elif plan.implementation in (
      "v9_epilogue",
      "v9_epilogue_drain",
      "v9_epilogue_r128",
  ):
    from jax.experimental.compute_on import compute_on  # pylint: disable=g-import-not-at-top
    from jax_titan.ops.kernels.gluon_mori.experimental import b2_intra_v9  # pylint: disable=g-import-not-at-top

    if plan.implementation == "v9_epilogue_drain":
      implementation = b2_intra_v9.reduce_scatter_epilogue_drain
    elif plan.implementation == "v9_epilogue_r128":
      implementation = b2_intra_v9.reduce_scatter_epilogue_r128
    else:
      implementation = b2_intra_v9.reduce_scatter_epilogue_sdma
    stream = os.environ.get("JAX_TITAN_MORI_STREAM", "1")
    gate_wgrad = compute_on(
        implementation,
        compute_type=f"gpu_stream:{stream}",
        out_memory_spaces=jax.memory.Space.Device,
    )
    d_w_gate = gate_wgrad(x2, d_gate, packet)
  elif plan.implementation == "b2":
    from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top

    d_w_gate = wgrad.reduce_scatter(x2, d_gate, packet)
  else:
    from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top

    d_w_gate = _mori_gluon.dw_reduce_scatter_one_launch(
        x2,
        d_gate,
        packet,
        workers=plan.workers,
        reducers=plan.reducers,
        reduce_block=plan.reduce_block,
        role_switch=plan.role_switch,
    )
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
  if rows != _DW_GLOBAL_ROWS:
    return f"needs {_DW_GLOBAL_ROWS} rows, not {rows}"
  expected = (
      (_DW_M, _DW_N),
      (_DW_M, _DW_N),
      (_DW_N, _DW_M),
  )
  if (w_gate.shape, w_up.shape, w_down.shape) != expected:
    return (
        "needs Llama 3.1 8B SwiGLU weights "
        f"{expected}, got {(w_gate.shape, w_up.shape, w_down.shape)}"
    )
  return None


_DW_GLOBAL_ROWS = 65536
_DW_M = 4096
_DW_N = 14336


def gluon():
  """The shape-gated Gluon dW plus MORI SDMA reduce-scatter provider."""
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
