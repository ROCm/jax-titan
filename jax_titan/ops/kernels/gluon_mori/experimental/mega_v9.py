"""One-launch Gluon compute/communication/reduction experiment.

The persistent scheduler was designed around v9. The retained implementation
uses the lower-pressure inter-wave tile because inlining communication roles
into intra-wave v9 spills the accumulator hot loop.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax_triton as jt
from jax.experimental.custom_partitioning import custom_partitioning
import triton.language as tl
from mori.ir.gluon import cco as gluon_cco
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn
from jax_titan.ops.kernels.gluon_mori import cco
from jax_titan.ops.kernels.gluon_mori import wgrad


PROBLEM = wgrad.GATE_UP
WORKERS = 224
REDUCERS = 224
GRID = WORKERS + REDUCERS
GROUP_SIZE_M = 1
REDUCE_ROWS = 32
REDUCE_ROW_GROUPS = 4
REDUCE_ROWS_PER_TASK = PROBLEM.rows_per_rank // REDUCE_ROW_GROUPS
N_TILES = PROBLEM.n // PROBLEM.block_n
REDUCE_TASKS = REDUCE_ROW_GROUPS * N_TILES
ROWS_PER_CHUNK = PROBLEM.block_m
CHUNKS_PER_BAND = PROBLEM.rows_per_rank // ROWS_PER_CHUNK
CHUNK_ELEMENTS = ROWS_PER_CHUNK * PROBLEM.n
CHUNK_BYTES = CHUNK_ELEMENTS * 2

SOURCE_OFFSET = 0
RECEIVE_OFFSET = PROBLEM.staging_bytes
META_OFFSET = 2 * PROBLEM.staging_bytes
CTA_EPOCH_OFFSET = META_OFFSET
PHASE_DONE_OFFSET = CTA_EPOCH_OFFSET + GRID * 4
REDUCE_READY_OFFSET = PHASE_DONE_OFFSET + 4
ROW_DONE_OFFSET = REDUCE_READY_OFFSET + 4
LOCK_OFFSET = ROW_DONE_OFFSET + (PROBLEM.m // PROBLEM.block_m) * 4
ARENA_BYTES = 256 * 1024 * 1024

assert REDUCE_ROWS_PER_TASK % REDUCE_ROWS == 0
assert REDUCE_TASKS % REDUCERS == 0
assert LOCK_OFFSET + PROBLEM.world * 4 <= ARENA_BYTES

FINGERPRINT = (
    f"{PROBLEM.fingerprint}:mega-inter-wave:w{WORKERS}:r{REDUCERS}:"
    f"gm{GROUP_SIZE_M}:chunks{CHUNKS_PER_BAND}:"
    f"reduce-tasks{REDUCE_TASKS}"
)


@gluon.jit
def _wait_value(pointer, expected):
  while gl.atomic_add(
      pointer, 0, sem="acquire", scope="gpu"
  ) < expected:
    pass


@gluon.jit
def _wait_signal(dev_comm, source, expected):
  slot = gluon_cco.Sdma.signal_slot(dev_comm, source, 0)
  pointer = slot.to(gl.pointer_type(gl.uint64), bitcast=True)
  while gl.atomic_add(
      pointer, 0, sem="acquire", scope="sys"
  ) < expected:
    pass


@gluon.jit
def _compute_role(
    a_ptr,
    b_ptr,
    packet,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    num_xcds: gl.constexpr,
    grid_mn: gl.constexpr,
    group_size_m: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    workers: gl.constexpr,
    n_tiles: gl.constexpr,
    chunks_per_band: gl.constexpr,
    chunk_elements: gl.constexpr,
    chunk_bytes: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
    source_offset: gl.constexpr,
    receive_offset: gl.constexpr,
    cta_epoch_offset: gl.constexpr,
    phase_done_offset: gl.constexpr,
    row_done_offset: gl.constexpr,
    lock_offset: gl.constexpr,
):
  program = gl.program_id(0)
  local_ptr = cco.gluon_packet_u64(packet, 4)
  source = (local_ptr + source_offset).to(
      gl.pointer_type(gl.bfloat16), bitcast=True
  )
  cta_epochs = (local_ptr + cta_epoch_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  row_done = (local_ptr + row_done_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  locks = (local_ptr + lock_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  gl.atomic_add(
      cta_epochs + program, 1, sem="acq_rel", scope="gpu"
  )
  tile_id = program
  while tl.condition(tile_id < grid_mn, disable_licm=True):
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
    a16w16_km_kn.tile(
        a_ptr,
        b_ptr,
        source,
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
    completed = (
        gl.atomic_add(
            row_done + pid_m, 1, sem="release", scope="gpu"
        )
        + 1
    )
    if completed % n_tiles == 0:
      gl.atomic_add(
          row_done + pid_m, 0, sem="acquire", scope="gpu"
      )
      destination_rank = pid_m // chunks_per_band
      chunk = pid_m % chunks_per_band
      dev_comm = cco.gluon_packet_u64(packet, 0)
      window = cco.gluon_packet_u64(packet, 2)
      rank = gluon_cco.DevComm.rank(dev_comm)
      if destination_rank != rank:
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
            receive_offset
            + rank * band_bytes
            + chunk * chunk_bytes,
        )
        chunk_source = (
            source
            + destination_rank * band_elements
            + chunk * chunk_elements
        ).to(gl.uint64, bitcast=True)
        nbytes = chunk_source - chunk_source + chunk_bytes
        gluon_cco.Sdma.put_ptr(
            dev_comm,
            destination_rank,
            destination,
            chunk_source,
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
  gl.atomic_add(
      (local_ptr + phase_done_offset).to(
          gl.pointer_type(gl.uint32), bitcast=True
      ),
      1,
      sem="release",
      scope="gpu",
  )


@gluon.jit
def _reduce_role(
    packet,
    output_ptr,
    n: gl.constexpr,
    block_n: gl.constexpr,
    world: gl.constexpr,
    workers: gl.constexpr,
    reducers: gl.constexpr,
    n_tiles: gl.constexpr,
    chunks_per_band: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
    source_offset: gl.constexpr,
    receive_offset: gl.constexpr,
    cta_epoch_offset: gl.constexpr,
    phase_done_offset: gl.constexpr,
    reduce_ready_offset: gl.constexpr,
    reduce_tasks: gl.constexpr,
    reduce_rows: gl.constexpr,
    reduce_rows_per_task: gl.constexpr,
):
  program = gl.program_id(0)
  reducer = program - workers
  dev_comm = cco.gluon_packet_u64(packet, 0)
  window = cco.gluon_packet_u64(packet, 2)
  local_ptr = cco.gluon_packet_u64(packet, 4)
  rank = gluon_cco.DevComm.rank(dev_comm)
  source = (local_ptr + source_offset).to(
      gl.pointer_type(gl.bfloat16), bitcast=True
  )
  epoch = (
      gl.atomic_add(
          (local_ptr + cta_epoch_offset).to(
              gl.pointer_type(gl.uint32), bitcast=True
          )
          + program,
          1,
          sem="acq_rel",
          scope="gpu",
      )
      + 1
  )
  _wait_value(
      (local_ptr + phase_done_offset).to(
          gl.pointer_type(gl.uint32), bitcast=True
      ),
      epoch * workers,
  )
  reduce_ready = (local_ptr + reduce_ready_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  if reducer == 0:
    expected = epoch * chunks_per_band
    for peer in range(0, world):
      if peer != rank:
        _wait_signal(dev_comm, peer, expected)
    gl.atomic_xchg(
        reduce_ready, epoch, sem="release", scope="gpu"
    )
  _wait_value(reduce_ready, epoch)

  layout: gl.constexpr = gl.BlockedLayout(
      [1, 8], [4, 16], [8, 1], [1, 0]
  )
  rows = gl.arange(0, reduce_rows, gl.SliceLayout(1, layout))
  cols = gl.arange(0, block_n, gl.SliceLayout(0, layout))
  remote_base = gluon_cco.Window.lsa_ptr(
      window, rank, receive_offset
  )
  tasks_per_reducer: gl.constexpr = reduce_tasks // reducers
  gl.static_assert(reduce_tasks % reducers == 0)
  for task_step in range(0, tasks_per_reducer):
    task = reducer + task_step * reducers
    n_tile = task % n_tiles
    row_group = task // n_tiles
    row_start = row_group * reduce_rows_per_task
    for row_step in range(0, reduce_rows_per_task, reduce_rows):
      offsets = (
          (row_start + row_step + rows[:, None]) * n
          + n_tile * block_n
          + cols[None, :]
      )
      own = source + rank * band_elements + offsets
      acc = gl.load(own).to(gl.float32)
      for peer in range(0, world):
        if peer != rank:
          peer_ptr = (
              remote_base + peer * band_bytes
          ).to(gl.pointer_type(gl.bfloat16), bitcast=True)
          acc += gl.load(peer_ptr + offsets).to(gl.float32)
      gl.store(output_ptr + offsets, acc.to(gl.bfloat16))


@gluon.jit
def _mega_kernel(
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
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    world: gl.constexpr,
    workers: gl.constexpr,
    reducers: gl.constexpr,
    n_tiles: gl.constexpr,
    chunks_per_band: gl.constexpr,
    chunk_elements: gl.constexpr,
    chunk_bytes: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
    source_offset: gl.constexpr,
    receive_offset: gl.constexpr,
    cta_epoch_offset: gl.constexpr,
    phase_done_offset: gl.constexpr,
    reduce_ready_offset: gl.constexpr,
    row_done_offset: gl.constexpr,
    lock_offset: gl.constexpr,
    reduce_tasks: gl.constexpr,
    reduce_rows: gl.constexpr,
    reduce_rows_per_task: gl.constexpr,
):
  if gl.program_id(0) < workers:
    _compute_role(
        a_ptr,
        b_ptr,
        packet,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        num_xcds,
        grid_mn,
        group_size_m,
        warps_m,
        warps_n,
        workers,
        n_tiles,
        chunks_per_band,
        chunk_elements,
        chunk_bytes,
        band_elements,
        band_bytes,
        source_offset,
        receive_offset,
        cta_epoch_offset,
        phase_done_offset,
        row_done_offset,
        lock_offset,
    )
  else:
    _reduce_role(
        packet,
        output_ptr,
        n,
        block_n,
        world,
        workers,
        reducers,
        n_tiles,
        chunks_per_band,
        band_elements,
        band_bytes,
        source_offset,
        receive_offset,
        cta_epoch_offset,
        phase_done_offset,
        reduce_ready_offset,
        reduce_tasks,
        reduce_rows,
        reduce_rows_per_task,
    )


def _local_reduce_scatter(a, b, packet):
  return jt.triton_call(
      a,
      b,
      packet,
      kernel=_mega_kernel,
      m=PROBLEM.m,
      n=PROBLEM.n,
      k=PROBLEM.local_k,
      block_m=PROBLEM.block_m,
      block_n=PROBLEM.block_n,
      block_k=PROBLEM.block_k,
      num_xcds=a16w16_km_kn.NUM_XCDS,
      grid_mn=PROBLEM.grid_mn,
      group_size_m=GROUP_SIZE_M,
      warps_m=a16w16_km_kn.WARPS_M,
      warps_n=a16w16_km_kn.WARPS_N,
      world=PROBLEM.world,
      workers=WORKERS,
      reducers=REDUCERS,
      n_tiles=N_TILES,
      chunks_per_band=CHUNKS_PER_BAND,
      chunk_elements=CHUNK_ELEMENTS,
      chunk_bytes=CHUNK_BYTES,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      source_offset=SOURCE_OFFSET,
      receive_offset=RECEIVE_OFFSET,
      cta_epoch_offset=CTA_EPOCH_OFFSET,
      phase_done_offset=PHASE_DONE_OFFSET,
      reduce_ready_offset=REDUCE_READY_OFFSET,
      row_done_offset=ROW_DONE_OFFSET,
      lock_offset=LOCK_OFFSET,
      reduce_tasks=REDUCE_TASKS,
      reduce_rows=REDUCE_ROWS,
      reduce_rows_per_task=REDUCE_ROWS_PER_TASK,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      grid=(GRID,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, a.dtype),
      num_warps=a16w16_km_kn.NUM_WARPS,
      backend_options={
          "llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),)
      },
  )


@custom_partitioning
def _candidate(a, b, packet):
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
  output = _infer_sharding(mesh, arg_shapes, result_shapes)
  a, b, packet = arg_shapes
  return (
      mesh,
      _local_reduce_scatter,
      output,
      (a.sharding, b.sharding, packet.sharding),
  )


_candidate.def_partition(
    _partition,
    infer_sharding_from_operands=_infer_sharding,
    sharding_rule=(
        "(device local_rows) input_feature, "
        "(device local_rows) output_feature, device word -> "
        "(device local_feature) output_feature"
    ),
    reduction_factors=("local_rows",),
    need_replication_factors=("input_feature", "word"),
    local_rows=PROBLEM.local_k,
    local_feature=PROBLEM.rows_per_rank,
)


def reduce_scatter(a, b, packet):
  """Returns the one-launch persistent Gluon MORI reduce-scatter."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("mega-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _candidate(a, b, packet)
