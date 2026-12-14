"""Gluon BF16 ``KM,KN`` weight gradient with a MORI SDMA reduce-scatter.

Computes the FSDP gate-weight gradient of Llama 3.1 8B's SwiGLU,
``x[K,M].T @ dy[K,N]`` with K sharded over eight ranks, summed over the ranks
and scattered over M, in two launches on XLA's GPU stream 1:

1. 256 persistent CTAs compute the 896 v9 tiles of the local partial product.
   The CTA that retires the last tile of a 256-row chunk submits that chunk to
   the rank owning it as one SDMA put into that rank's arena, and returns
   without waiting for the copy.
2. 128 CTAs wait for both chunks from every peer, then add the local band and
   the seven received bands in FP32 into the BF16 output band.

Calls alternate between two slots of receive bands. A peer writes a slot
again two calls later, only after its own reduction of the call in between,
which waits for this rank's puts of that call; this rank issues those only
after its reduction of the earlier call has read the slot.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import jax_triton as jt
from jax.experimental.compute_on import compute_on
from jax.experimental.custom_partitioning import custom_partitioning
import triton
import triton.language as tl
from mori.ir.gluon import cco as gluon_cco
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from jax_titan.ops.kernels.gluon_mori import cco
from jax_titan.ops.kernels.gluon_mori import v9


@dataclasses.dataclass(frozen=True)
class Problem:
  """An exact distributed ``A[K,M].T @ B[K,N]`` and its CCO arena layout.

  From offset 0, each rank's arena holds two slots, used by alternate calls,
  of the band of its output rows received from each source rank; then one row
  counter per M tile, the count of finished calls, one SDMA lock per rank and
  the count of reduction CTAs that finished the current call.
  """

  name: str
  global_k: int
  m: int
  n: int
  world: int = cco.WORLD
  block_m: int = v9.BLOCK_M
  block_n: int = v9.BLOCK_N
  block_k: int = v9.BLOCK_K
  arena_bytes: int = 256 * 1024 * 1024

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
    if self.m_tiles * 4 > self.calls_offset - self.done_offset:
      raise ValueError(f"{self.name}: row counters overlap the call count")
    if self.required_arena_bytes > self.arena_bytes:
      raise ValueError(f"{self.name}: arena layout exceeds its allocation")

  @property
  def local_k(self) -> int:
    return self.global_k // self.world

  @property
  def rows_per_rank(self) -> int:
    return self.m // self.world

  @property
  def m_tiles(self) -> int:
    return self.m // self.block_m

  @property
  def n_tiles(self) -> int:
    return self.n // self.block_n

  @property
  def grid_mn(self) -> int:
    return self.m_tiles * self.n_tiles

  @property
  def chunks_per_band(self) -> int:
    return self.rows_per_rank // self.block_m

  @property
  def chunk_elements(self) -> int:
    return self.block_m * self.n

  @property
  def chunk_bytes(self) -> int:
    return self.chunk_elements * 2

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
  def receive_bytes(self) -> int:
    return 2 * self.staging_bytes

  @property
  def done_offset(self) -> int:
    return self.receive_bytes + 256

  @property
  def calls_offset(self) -> int:
    return self.done_offset + 64

  @property
  def lock_offset(self) -> int:
    return self.calls_offset + 256

  @property
  def reduced_offset(self) -> int:
    return self.lock_offset + 256

  @property
  def required_arena_bytes(self) -> int:
    return self.reduced_offset + 4

  @property
  def output_shape(self) -> tuple[int, int]:
    return (self.rows_per_rank, self.n)


GATE_UP = Problem(
    name="llama31_8b_gate_up",
    global_k=65536,
    m=4096,
    n=14336,
)
WORKERS = 256
GROUP_SIZE_M = 1
REDUCERS = 128
REDUCE_BLOCK = 1024
STREAM = "gpu_stream:1"


@gluon.jit
def _epilogue_sdma_kernel(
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
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
    workers: gl.constexpr,
    row_done_offset: gl.constexpr,
    calls_offset: gl.constexpr,
    lock_offset: gl.constexpr,
    n_tiles: gl.constexpr,
    chunks_per_band: gl.constexpr,
    chunk_elements: gl.constexpr,
    chunk_bytes: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
    staging_bytes: gl.constexpr,
):
  """Submits each row chunk from the CTA that retires its final tile."""
  program = gl.program_id(0)
  dev_comm = cco.gluon_packet_u64(packet, 0)
  window = cco.gluon_packet_u64(packet, 2)
  local_ptr = cco.gluon_packet_u64(packet, 4)
  rank = gluon_cco.DevComm.rank(dev_comm)
  row_done = (local_ptr + row_done_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  calls = (local_ptr + calls_offset).to(
      gl.pointer_type(gl.uint64), bitcast=True
  )
  locks = (local_ptr + lock_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )

  tile_id = program
  while tl.condition(tile_id < grid_mn, disable_licm=True):
    pid_m = v9.tile(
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
    gl.barrier()
    completed = (
        gl.atomic_add(
            row_done + pid_m, 1, sem="release", scope="gpu"
        )
        + 1
    )
    if completed == n_tiles:
      gl.atomic_add(
          row_done + pid_m, 0, sem="acquire", scope="gpu"
      )
      destination_rank = pid_m // chunks_per_band
      chunk = pid_m % chunks_per_band
      if destination_rank != rank:
        slot = (gl.load(calls) % 2).to(gl.int32)
        while gl.atomic_xchg(
            locks + destination_rank,
            1,
            sem="acquire",
            scope="gpu",
        ) != 0:
          pass
        destination = gluon_cco.Window.lsa_ptr(
            window,
            destination_rank,
            slot * staging_bytes + rank * band_bytes + chunk * chunk_bytes,
        )
        source = (
            output_ptr
            + destination_rank * band_elements
            + chunk * chunk_elements
        ).to(gl.uint64, bitcast=True)
        nbytes = source - source + chunk_bytes
        gluon_cco.Sdma.put_ptr(
            dev_comm,
            destination_rank,
            destination,
            source,
            nbytes,
            0,
            coop=gluon_cco.CoopScope.BLOCK,
            remote_signal=True,
        )
        gl.atomic_xchg(
            locks + destination_rank,
            0,
            sem="release",
            scope="gpu",
        )
    tile_id += workers


@triton.jit
def _wait_reduce_kernel(
    packet,
    partial,
    output,
    world: tl.constexpr,
    row_done_offset: tl.constexpr,
    calls_offset: tl.constexpr,
    reduced_offset: tl.constexpr,
    m_tiles: tl.constexpr,
    signals_per_call: tl.constexpr,
    band_elements: tl.constexpr,
    band_bytes: tl.constexpr,
    staging_bytes: tl.constexpr,
    block: tl.constexpr,
    num_programs: tl.constexpr,
):
  """Waits for every peer's chunks and sums the eight copies of the band.

  The last CTA to finish ends the call: it resets the row counters and the
  CTA count for the next call, then counts the call.
  """
  pid = tl.program_id(0)
  dev_comm = cco.packet_u64(packet, 0)
  window = cco.packet_u64(packet, 2)
  local_ptr = cco.packet_u64(packet, 4)
  rank = tl.load(packet + 6).to(tl.int32)
  calls = (local_ptr + calls_offset).to(
      tl.pointer_type(tl.uint64), bitcast=True
  )
  call = tl.load(calls)
  expected = (call + 1) * signals_per_call
  for source in tl.static_range(0, world):
    if source != rank:
      cco.wait_sdma_acquire(dev_comm, source, expected)
  slot_base = cco.window_lsa_ptr(window, rank, 0) + (call % 2) * staging_bytes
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
      remote_base = slot_base + source * band_bytes
      source_ptr = remote_base.to(
          tl.pointer_type(tl.bfloat16), bitcast=True
      )
      value = tl.load(
          source_ptr + offsets, mask=mask, other=0.0
      ).to(tl.float32)
      acc += tl.where(source == rank, 0.0, value)
    tl.store(output + offsets, acc.to(tl.bfloat16), mask=mask)
  reduced = (local_ptr + reduced_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  if tl.atomic_add(reduced, 1, sem="acq_rel", scope="gpu") == num_programs - 1:
    row_done = (local_ptr + row_done_offset).to(
        tl.pointer_type(tl.uint32), bitcast=True
    )
    for row in tl.static_range(0, m_tiles):
      tl.store(row_done + row, 0)
    tl.store(reduced, 0)
    tl.store(calls, call + 1)


def _local_partial(a, b, packet):
  return jt.triton_call(
      a,
      b,
      packet,
      kernel=_epilogue_sdma_kernel,
      m=GATE_UP.m,
      n=GATE_UP.n,
      k=GATE_UP.local_k,
      block_m=GATE_UP.block_m,
      block_n=GATE_UP.block_n,
      block_k=GATE_UP.block_k,
      num_xcds=v9.NUM_XCDS,
      grid_mn=GATE_UP.grid_mn,
      group_size_m=GROUP_SIZE_M,
      workers=WORKERS,
      row_done_offset=GATE_UP.done_offset,
      calls_offset=GATE_UP.calls_offset,
      lock_offset=GATE_UP.lock_offset,
      n_tiles=GATE_UP.n_tiles,
      chunks_per_band=GATE_UP.chunks_per_band,
      chunk_elements=GATE_UP.chunk_elements,
      chunk_bytes=GATE_UP.chunk_bytes,
      band_elements=GATE_UP.band_elements,
      band_bytes=GATE_UP.band_bytes,
      staging_bytes=GATE_UP.staging_bytes,
      has_side_effect=True,
      grid=(WORKERS,),
      out_type=jax.ShapeDtypeStruct((GATE_UP.m, GATE_UP.n), a.dtype),
      num_warps=v9.NUM_WARPS,
      backend_options={
          "extern_libs": cco.extern_libs(),
          "schedule_hint": "mfma-schedule",
      },
  )


def _local_wait_reduce(partial, packet):
  return jt.triton_call(
      packet,
      partial,
      kernel=_wait_reduce_kernel,
      world=GATE_UP.world,
      row_done_offset=GATE_UP.done_offset,
      calls_offset=GATE_UP.calls_offset,
      reduced_offset=GATE_UP.reduced_offset,
      m_tiles=GATE_UP.m_tiles,
      signals_per_call=GATE_UP.chunks_per_band,
      band_elements=GATE_UP.band_elements,
      band_bytes=GATE_UP.band_bytes,
      staging_bytes=GATE_UP.staging_bytes,
      block=REDUCE_BLOCK,
      num_programs=REDUCERS,
      has_side_effect=True,
      num_warps=4,
      grid=(REDUCERS,),
      out_type=jax.ShapeDtypeStruct(GATE_UP.output_shape, partial.dtype),
      backend_options={"extern_libs": cco.extern_libs()},
  )


def _local_reduce_scatter(a, b, packet):
  return _local_wait_reduce(_local_partial(a, b, packet), packet)


@custom_partitioning
def _reduce_scatter(a, b, packet):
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


_reduce_scatter.def_partition(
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
_reduce_scatter_on_stream = compute_on(
    _reduce_scatter,
    compute_type=STREAM,
    out_memory_spaces=jax.memory.Space.Device,
)


def reduce_scatter(a: jax.Array, b: jax.Array, packet: jax.Array) -> jax.Array:
  """Returns ``a.T @ b`` for row-sharded a and b, sharded over its rows.

  ``packet`` is the CCO packet of `jax_titan.ops.providers.mori.Runtime`.
  Calls with one packet share its arena, so they must stay ordered on one
  stream.
  """
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError(f"{GATE_UP.name}: operands must be BF16")
  if a.shape != (GATE_UP.global_k, GATE_UP.m):
    raise ValueError(f"{GATE_UP.name}: unsupported A shape {a.shape}")
  if b.shape != (GATE_UP.global_k, GATE_UP.n):
    raise ValueError(f"{GATE_UP.name}: unsupported B shape {b.shape}")
  if packet.shape != (GATE_UP.world, cco.PACKET_WORDS):
    raise ValueError(f"{GATE_UP.name}: unsupported CCO packet {packet.shape}")
  return _reduce_scatter_on_stream(a, b, packet)
