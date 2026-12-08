"""Production BF16 ``KM,KN`` weight-gradient plus MORI reduce-scatter."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import jax_triton as jt
from jax.experimental.custom_partitioning import custom_partitioning
import triton
import triton.language as tl
from mori.ir.gluon import cco as gluon_cco
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn
from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn_async
from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn_intra_full
from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn_intra
from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn_intra_readable
from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn_intra_wide
from jax_titan.ops.kernels.gluon_mori import cco


@dataclasses.dataclass(frozen=True)
class Problem:
  """An exact distributed ``A[K,M].T @ B[K,N]`` category."""

  name: str
  global_k: int
  m: int
  n: int
  world: int = cco.WORLD
  block_m: int = a16w16_km_kn.BLOCK_M
  block_n: int = a16w16_km_kn.BLOCK_N
  block_k: int = a16w16_km_kn.BLOCK_K

  def __post_init__(self):
    values = (
        self.global_k,
        self.m,
        self.n,
        self.world,
        self.block_m,
        self.block_n,
        self.block_k,
    )
    if any(value <= 0 for value in values):
      raise ValueError(f"{self.name}: dimensions must be positive")
    if self.global_k % self.world:
      raise ValueError(f"{self.name}: global K must divide world")
    if self.m % self.world:
      raise ValueError(f"{self.name}: M must divide world")
    if self.m % self.block_m or self.n % self.block_n:
      raise ValueError(f"{self.name}: M/N must divide output tiles")
    if self.local_k % self.block_k:
      raise ValueError(f"{self.name}: local K must divide BLOCK_K")
    if self.rows_per_rank % self.block_m:
      raise ValueError(f"{self.name}: each FSDP band must divide BLOCK_M")

  @property
  def local_k(self) -> int:
    return self.global_k // self.world

  @property
  def rows_per_rank(self) -> int:
    return self.m // self.world

  @property
  def grid_mn(self) -> int:
    return (self.m // self.block_m) * (self.n // self.block_n)

  @property
  def m_tiles_per_band(self) -> int:
    return self.rows_per_rank // self.block_m

  @property
  def tiles_per_band(self) -> int:
    return self.m_tiles_per_band * (self.n // self.block_n)

  @property
  def band_elements(self) -> int:
    return self.rows_per_rank * self.n

  @property
  def band_bytes(self) -> int:
    return self.band_elements * 2

  @property
  def staging_bytes(self) -> int:
    return self.world * self.band_bytes

  @property
  def done_offset(self) -> int:
    return self.staging_bytes + 256

  @property
  def epoch_offset(self) -> int:
    return self.done_offset + 64

  @property
  def arena_bytes(self) -> int:
    return 128 * 1024 * 1024

  @property
  def required_arena_bytes(self) -> int:
    return self.epoch_offset + 64

  @property
  def output_shape(self) -> tuple[int, int]:
    return (self.rows_per_rank, self.n)

  @property
  def fingerprint(self) -> str:
    return (
        f"bf16-km-kn:{self.name}:gk{self.global_k}:m{self.m}:n{self.n}:"
        f"w{self.world}:b{self.block_m}x{self.block_n}x{self.block_k}"
    )


@dataclasses.dataclass(frozen=True)
class Plan:
  """Compile-time execution policy for one wgrad category."""

  name: str
  workers: int
  movers: int = cco.WORLD
  reduce_block: int = 1024
  reduce_programs: int = 256
  group_size_m: int = 4
  mfma_schedule: bool = False
  forbid_agpr: bool = True

  def validate(self, problem: Problem) -> None:
    if self.workers <= 0 or self.workers + self.movers > 256:
      raise ValueError(
          f"{self.name}: workers + movers must fit 256 CUs"
      )
    if self.movers != problem.world:
      raise ValueError(f"{self.name}: one mover is required per rank")
    if self.reduce_block <= 0 or self.reduce_programs <= 0:
      raise ValueError(f"{self.name}: reduction geometry must be positive")

  @property
  def fingerprint(self) -> str:
    return (
        f"{self.name}:w{self.workers}:mv{self.movers}:"
        f"r{self.reduce_programs}x{self.reduce_block}:gm{self.group_size_m}:"
        f"mfmas{int(self.mfma_schedule)}:noagpr{int(self.forbid_agpr)}"
    )


@dataclasses.dataclass(frozen=True)
class Category:
  """One immutable production dispatch and its compiled execution plan."""

  problem: Problem
  plan: Plan

  def __post_init__(self):
    self.plan.validate(self.problem)
    if self.problem.required_arena_bytes > self.problem.arena_bytes:
      raise ValueError(
          f"{self.problem.name}: arena ABI exceeds its allocation"
      )

  @property
  def fingerprint(self) -> str:
    return f"{self.problem.fingerprint}:{self.plan.fingerprint}"


GATE_UP = Problem(
    name="llama31_8b_gate_up",
    global_k=65536,
    m=4096,
    n=14336,
)
B2 = Plan(name="b2", workers=248)
GATE_UP_B2 = Category(problem=GATE_UP, plan=B2)


def _compile_options(plan: Plan) -> dict:
  backend = {}
  if plan.forbid_agpr:
    backend["llvm_fn_attrs"] = (("amdgpu-agpr-alloc", "0,0"),)
  if plan.mfma_schedule:
    backend["schedule_hint"] = "mfma-schedule"
  return {"num_warps": a16w16_km_kn.NUM_WARPS, "backend_options": backend}


def _compile_intra_options() -> dict:
  return {
      "num_warps": a16w16_km_kn_intra.NUM_WARPS,
      "backend_options": {"schedule_hint": "mfma-schedule"},
  }


def _compile_intra_wide_options() -> dict:
  return {
      "num_warps": a16w16_km_kn_intra_wide.NUM_WARPS,
      "backend_options": {"schedule_hint": "mfma-schedule"},
  }


def _compile_intra_readable_options() -> dict:
  return {
      "num_warps": a16w16_km_kn_intra_readable.NUM_WARPS,
      "backend_options": {"schedule_hint": "mfma-schedule"},
  }


def _compile_intra_full_options() -> dict:
  return {
      "num_warps": a16w16_km_kn_intra_full.NUM_WARPS,
      "backend_options": {"schedule_hint": "mfma-schedule"},
  }


@gluon.jit
def _persistent_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
    workers: gl.constexpr,
):
  tile_id = gl.program_id(0)
  while tile_id < grid_mn:
    a16w16_km_kn.tile(
        a_ptr,
        b_ptr,
        output_ptr,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        warps_m,
        warps_n,
        grid_mn,
        num_xcds,
        group_size_m,
        tile_id,
    )
    tile_id += workers


@gluon.jit
def _persistent_async_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
    workers: gl.constexpr,
):
  tile_id = gl.program_id(0)
  while tl.condition(tile_id < grid_mn, disable_licm=True):
    a16w16_km_kn_async.tile(
        a_ptr,
        b_ptr,
        output_ptr,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        grid_mn,
        num_xcds,
        group_size_m,
        tile_id,
    )
    tile_id += workers


@gluon.jit
def _flat_async_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
):
  a16w16_km_kn_async.tile(
      a_ptr,
      b_ptr,
      output_ptr,
      m,
      n,
      k,
      block_m,
      block_n,
      block_k,
      grid_mn,
      num_xcds,
      group_size_m,
      gl.program_id(0),
  )


@gluon.jit
def _flat_intra_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
):
  a16w16_km_kn_intra.tile(
      a_ptr,
      b_ptr,
      output_ptr,
      m,
      n,
      k,
      block_m,
      block_n,
      block_k,
      grid_mn,
      num_xcds,
      group_size_m,
      gl.program_id(0),
  )


@gluon.jit
def _flat_intra_full_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
):
  a16w16_km_kn_intra_full.tile(
      a_ptr,
      b_ptr,
      output_ptr,
      m,
      n,
      k,
      block_m,
      block_n,
      block_k,
      grid_mn,
      num_xcds,
      group_size_m,
      gl.program_id(0),
  )


@gluon.jit
def _persistent_intra_full_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
    workers: gl.constexpr,
):
  tile_id = gl.program_id(0)
  while tl.condition(tile_id < grid_mn, disable_licm=True):
    a16w16_km_kn_intra_full.tile(
        a_ptr,
        b_ptr,
        output_ptr,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        grid_mn,
        num_xcds,
        group_size_m,
        tile_id,
    )
    tile_id += workers


@gluon.jit
def _persistent_intra_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
    workers: gl.constexpr,
):
  tile_id = gl.program_id(0)
  while tl.condition(tile_id < grid_mn, disable_licm=True):
    a16w16_km_kn_intra.tile(
        a_ptr,
        b_ptr,
        output_ptr,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        grid_mn,
        num_xcds,
        group_size_m,
        tile_id,
    )
    tile_id += workers


@gluon.jit
def _persistent_sdma_kernel(
    a_ptr,
    b_ptr,
    packet,
    output_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
    workers: gl.constexpr,
    movers: gl.constexpr,
    done_offset: gl.constexpr,
    epoch_offset: gl.constexpr,
    tiles_per_band: gl.constexpr,
    m_tiles_per_band: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
):
  program = gl.program_id(0)
  local_ptr = cco.gluon_packet_u64(packet, 4)
  done = (local_ptr + done_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  epochs = (local_ptr + epoch_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  if program < workers:
    tile_id = program
    while tile_id < grid_mn:
      a16w16_km_kn.tile(
          a_ptr,
          b_ptr,
          output_ptr,
          m,
          n,
          k,
          block_m,
          block_n,
          block_k,
          warps_m,
          warps_n,
          grid_mn,
          num_xcds,
          group_size_m,
          tile_id,
      )
      gl.barrier()
      pid_m, _ = a16w16_km_kn.get_pids(
          m,
          n,
          block_m,
          block_n,
          grid_mn,
          num_xcds,
          group_size_m,
          tile_id,
      )
      band = pid_m // m_tiles_per_band
      gl.atomic_add(done + band, 1, sem="release", scope="sys")
      tile_id += workers
  else:
    band = program - workers
    if band < movers:
      epoch = (
          gl.atomic_add(epochs + band, 1, sem="acq_rel", scope="sys")
          + 1
      )
      expected = epoch * tiles_per_band
      while gl.atomic_add(
          done + band, 0, sem="acquire", scope="sys"
      ) < expected:
        pass
      dev_comm = cco.gluon_packet_u64(packet, 0)
      window = cco.gluon_packet_u64(packet, 2)
      rank = gluon_cco.DevComm.rank(dev_comm)
      if band != rank:
        destination = gluon_cco.Window.lsa_ptr(
            window, band, rank * band_bytes
        )
        source = (output_ptr + band * band_elements).to(
            gl.uint64, bitcast=True
        )
        nbytes = source - source + band_bytes
        gluon_cco.Sdma.put_ptr(
            dev_comm,
            band,
            destination,
            source,
            nbytes,
            0,
            coop=gluon_cco.CoopScope.BLOCK,
            remote_signal=True,
        )
        gluon_cco.Sdma.quiet_queue(dev_comm, band, 0)


@triton.jit
def _wait_kernel(
    packet,
    partial,
    ready_out,
    world: tl.constexpr,
    epoch_offset: tl.constexpr,
):
  dev_comm = cco.packet_u64(packet, 0)
  local_ptr = cco.packet_u64(packet, 4)
  rank = tl.load(packet + 6).to(tl.int32)
  epochs = (local_ptr + epoch_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  epoch = tl.load(epochs + rank).to(tl.uint64)
  for source in tl.static_range(0, world):
    if source != rank:
      cco.wait_sdma_acquire(dev_comm, source, epoch)
  tl.store(ready_out, epoch.to(tl.uint32))


@triton.jit
def _reduce_kernel(
    packet,
    partial,
    ready,
    output,
    world: tl.constexpr,
    band_elements: tl.constexpr,
    band_bytes: tl.constexpr,
    block: tl.constexpr,
    num_programs: tl.constexpr,
):
  pid = tl.program_id(0)
  dev_comm = cco.packet_u64(packet, 0)
  rank = tl.load(packet + 6).to(tl.int32)
  window = cco.packet_u64(packet, 2)
  local_base = cco.window_lsa_ptr(window, rank, 0)
  dependency = tl.load(ready).to(tl.uint64)
  for source in tl.static_range(0, world):
    if source != rank:
      cco.wait_sdma_acquire(dev_comm, source, dependency)
  tiles = tl.cdiv(band_elements, num_programs * block)
  for tile_id in tl.range(0, tiles):
    offsets = (
        (tile_id * num_programs + pid) * block
        + tl.arange(0, block)
    )
    mask = offsets < band_elements
    own_offsets = rank * band_elements + offsets
    acc = tl.load(
        partial + own_offsets, mask=mask, other=0.0
    ).to(tl.float32)
    for source in tl.static_range(0, world):
      remote_base = local_base + source * band_bytes
      source_ptr = remote_base.to(
          tl.pointer_type(tl.bfloat16), bitcast=True
      )
      value = tl.load(
          source_ptr + offsets, mask=mask, other=0.0
      ).to(tl.float32)
      acc += tl.where(source == rank, 0.0, value)
    output_offset = offsets + (dependency - dependency).to(tl.int32)
    tl.store(output + output_offset, acc.to(tl.bfloat16), mask=mask)


def partial_local(
    a,
    b,
    category: Category = GATE_UP_B2,
):
  """Returns one rank's full native-layout partial wgrad."""
  problem, plan = category.problem, category.plan
  if a.shape != (problem.local_k, problem.m):
    raise ValueError(f"{problem.name}: unsupported A shape {a.shape}")
  if b.shape != (problem.local_k, problem.n):
    raise ValueError(f"{problem.name}: unsupported B shape {b.shape}")
  return jt.triton_call(
      a,
      b,
      kernel=_persistent_kernel,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      warps_m=a16w16_km_kn.WARPS_M,
      warps_n=a16w16_km_kn.WARPS_N,
      num_xcds=a16w16_km_kn.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      workers=plan.workers,
      grid=(plan.workers,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_options(plan),
  )


def partial_async_local(
    a,
    b,
    category: Category = GATE_UP_B2,
):
  """Returns one rank's experimental direct-to-LDS partial wgrad."""
  problem, plan = category.problem, category.plan
  if a.shape != (problem.local_k, problem.m):
    raise ValueError(f"{problem.name}: unsupported A shape {a.shape}")
  if b.shape != (problem.local_k, problem.n):
    raise ValueError(f"{problem.name}: unsupported B shape {b.shape}")
  return jt.triton_call(
      a,
      b,
      kernel=_persistent_async_kernel,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      num_xcds=a16w16_km_kn_async.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      workers=plan.workers,
      grid=(plan.workers,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_options(plan),
  )


def partial_async_flat_local(
    a,
    b,
    category: Category = GATE_UP_B2,
):
  """Returns one rank's flat-grid direct-to-LDS partial wgrad."""
  problem, plan = category.problem, category.plan
  if a.shape != (problem.local_k, problem.m):
    raise ValueError(f"{problem.name}: unsupported A shape {a.shape}")
  if b.shape != (problem.local_k, problem.n):
    raise ValueError(f"{problem.name}: unsupported B shape {b.shape}")
  return jt.triton_call(
      a,
      b,
      kernel=_flat_async_kernel,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      num_xcds=a16w16_km_kn_async.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      grid=(problem.grid_mn,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_options(plan),
  )


def partial_intra_flat_local(
    a,
    b,
    category: Category = GATE_UP_B2,
):
  """Returns one rank's flat-grid intra-wave v9 partial wgrad."""
  problem, plan = category.problem, category.plan
  if a.shape != (problem.local_k, problem.m):
    raise ValueError(f"{problem.name}: unsupported A shape {a.shape}")
  if b.shape != (problem.local_k, problem.n):
    raise ValueError(f"{problem.name}: unsupported B shape {b.shape}")
  return jt.triton_call(
      a,
      b,
      kernel=_flat_intra_kernel,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      num_xcds=a16w16_km_kn_intra.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      grid=(problem.grid_mn,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_intra_options(),
  )


def partial_intra_wide_local(
    a,
    b,
    category: Category = GATE_UP_B2,
    layout_variant: int = 0,
):
  """Returns one rank's experimental wide-LDS partial wgrad."""
  problem, plan = category.problem, category.plan
  if a.shape != (problem.local_k, problem.m):
    raise ValueError(f"{problem.name}: unsupported A shape {a.shape}")
  if b.shape != (problem.local_k, problem.n):
    raise ValueError(f"{problem.name}: unsupported B shape {b.shape}")
  return jt.triton_call(
      a,
      b,
      kernel=a16w16_km_kn_intra_wide.tile_full,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      num_xcds=a16w16_km_kn_intra_wide.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      layout_variant=layout_variant,
      grid=(problem.grid_mn,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_intra_wide_options(),
  )


def partial_intra_readable_local(
    a,
    b,
    category: Category = GATE_UP_B2,
):
  """Returns one rank's readable split-quadrant partial wgrad."""
  problem, plan = category.problem, category.plan
  if a.shape != (problem.local_k, problem.m):
    raise ValueError(f"{problem.name}: unsupported A shape {a.shape}")
  if b.shape != (problem.local_k, problem.n):
    raise ValueError(f"{problem.name}: unsupported B shape {b.shape}")
  return jt.triton_call(
      a,
      b,
      kernel=a16w16_km_kn_intra_readable.tile,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      num_xcds=a16w16_km_kn_intra_readable.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      grid=(problem.grid_mn,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_intra_readable_options(),
  )


def partial_intra_full_local(
    a,
    b,
    category: Category = GATE_UP_B2,
):
  """Returns one rank's structured full-panel partial wgrad."""
  problem, plan = category.problem, category.plan
  if a.shape != (problem.local_k, problem.m):
    raise ValueError(f"{problem.name}: unsupported A shape {a.shape}")
  if b.shape != (problem.local_k, problem.n):
    raise ValueError(f"{problem.name}: unsupported B shape {b.shape}")
  return jt.triton_call(
      a,
      b,
      kernel=_flat_intra_full_kernel,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      num_xcds=a16w16_km_kn_intra_full.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      grid=(problem.grid_mn,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_intra_full_options(),
  )


def partial_intra_full_persistent_local(
    a,
    b,
    category: Category = GATE_UP_B2,
):
  """Returns one rank's persistent structured full-panel partial wgrad."""
  problem, plan = category.problem, category.plan
  if a.shape != (problem.local_k, problem.m):
    raise ValueError(f"{problem.name}: unsupported A shape {a.shape}")
  if b.shape != (problem.local_k, problem.n):
    raise ValueError(f"{problem.name}: unsupported B shape {b.shape}")
  return jt.triton_call(
      a,
      b,
      kernel=_persistent_intra_full_kernel,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      num_xcds=a16w16_km_kn_intra_full.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      workers=plan.workers,
      grid=(plan.workers,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_intra_full_options(),
  )


def partial_intra_local(
    a,
    b,
    category: Category = GATE_UP_B2,
):
  """Returns one rank's persistent intra-wave v9 partial wgrad."""
  problem, plan = category.problem, category.plan
  if a.shape != (problem.local_k, problem.m):
    raise ValueError(f"{problem.name}: unsupported A shape {a.shape}")
  if b.shape != (problem.local_k, problem.n):
    raise ValueError(f"{problem.name}: unsupported B shape {b.shape}")
  return jt.triton_call(
      a,
      b,
      kernel=_persistent_intra_kernel,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      num_xcds=a16w16_km_kn_intra.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      workers=plan.workers,
      grid=(plan.workers,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_intra_options(),
  )


def _local_reduce_scatter(a, b, packet):
  problem, plan = GATE_UP, B2
  partial = jt.triton_call(
      a,
      b,
      packet,
      kernel=_persistent_sdma_kernel,
      m=problem.m,
      n=problem.n,
      k=problem.local_k,
      block_m=problem.block_m,
      block_n=problem.block_n,
      block_k=problem.block_k,
      warps_m=a16w16_km_kn.WARPS_M,
      warps_n=a16w16_km_kn.WARPS_N,
      num_xcds=a16w16_km_kn.NUM_XCDS,
      grid_mn=problem.grid_mn,
      group_size_m=plan.group_size_m,
      workers=plan.workers,
      movers=plan.movers,
      done_offset=problem.done_offset,
      epoch_offset=problem.epoch_offset,
      tiles_per_band=problem.tiles_per_band,
      m_tiles_per_band=problem.m_tiles_per_band,
      band_elements=problem.band_elements,
      band_bytes=problem.band_bytes,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      grid=(plan.workers + plan.movers,),
      out_type=jax.ShapeDtypeStruct((problem.m, problem.n), a.dtype),
      **_compile_options(plan),
  )
  ready = jt.triton_call(
      packet,
      partial,
      kernel=_wait_kernel,
      world=problem.world,
      epoch_offset=problem.epoch_offset,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=1,
      grid=(1,),
      out_type=jax.ShapeDtypeStruct((1,), jnp.uint32),
  )
  return jt.triton_call(
      packet,
      partial,
      ready,
      kernel=_reduce_kernel,
      world=problem.world,
      band_elements=problem.band_elements,
      band_bytes=problem.band_bytes,
      block=plan.reduce_block,
      num_programs=plan.reduce_programs,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(plan.reduce_programs,),
      out_type=jax.ShapeDtypeStruct(problem.output_shape, a.dtype),
  )


@custom_partitioning
def _gate_up_reduce_scatter(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _infer_sharding(mesh, arg_shapes, result_shapes):
  del result_shapes
  a = arg_shapes[0]
  a_spec = tuple(a.sharding.spec) + (None,) * (
      a.ndim - len(a.sharding.spec)
  )
  return jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(a_spec[0], None)
  )


def _partition(mesh, arg_shapes, result_shapes):
  del result_shapes
  a, b, packet = arg_shapes
  a_spec = tuple(a.sharding.spec) + (None,) * (
      a.ndim - len(a.sharding.spec)
  )
  b_spec = tuple(b.sharding.spec) + (None,) * (
      b.ndim - len(b.sharding.spec)
  )
  if a_spec[0] is None or a_spec[0] != b_spec[0]:
    raise ValueError(
        "KM,KN wgrad requires matching row shardings, got "
        f"{a.sharding} and {b.sharding}"
    )
  output = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(a_spec[0], None)
  )
  return (
      mesh,
      _local_reduce_scatter,
      output,
      (a.sharding, b.sharding, packet.sharding),
  )


_gate_up_reduce_scatter.def_partition(
    _partition,
    infer_sharding_from_operands=_infer_sharding,
    sharding_rule=(
        "(device local_rows) input_feature, "
        "(device local_rows) output_feature, device word -> "
        "(device local_feature) output_feature"
    ),
    reduction_factors=("local_rows",),
    need_replication_factors=("input_feature", "word"),
    local_rows=GATE_UP.local_k,
    local_feature=GATE_UP.rows_per_rank,
)


def reduce_scatter(
    a,
    b,
    packet,
    category: Category = GATE_UP_B2,
):
  """Returns the gate/up wgrad reduced and sharded over its M dimension."""
  if category != GATE_UP_B2:
    raise ValueError(f"unsupported production category {category.fingerprint}")
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError(f"{GATE_UP.name}: operands must be BF16")
  if a.shape != (GATE_UP.global_k, GATE_UP.m):
    raise ValueError(f"{GATE_UP.name}: unsupported A shape {a.shape}")
  if b.shape != (GATE_UP.global_k, GATE_UP.n):
    raise ValueError(f"{GATE_UP.name}: unsupported B shape {b.shape}")
  if packet.shape != (GATE_UP.world, cco.PACKET_WORDS):
    raise ValueError(f"{GATE_UP.name}: unsupported CCO packet {packet.shape}")
  return _gate_up_reduce_scatter(a, b, packet)
