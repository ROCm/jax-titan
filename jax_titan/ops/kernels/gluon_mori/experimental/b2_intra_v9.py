"""Experimental B2 MORI path with high-level native v9 compute."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax_triton as jt
from jax.experimental.custom_partitioning import custom_partitioning
import triton
import triton.language as tl
from mori.ir.gluon import cco as gluon_cco
from mori.ir.triton import cco as triton_cco
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn
from jax_titan.ops.kernels.gluon_mori import cco
from jax_titan.ops.kernels.gluon_mori import wgrad
from jax_titan.ops.kernels.gluon_mori.experimental import km_kn_v1
from jax_titan.ops.kernels.gluon_mori.experimental import native_v9_highlevel


PROBLEM = wgrad.GATE_UP
PLAN = wgrad.B2
FINGERPRINT = (
    f"{PROBLEM.fingerprint}:b2-intra-v9:w{PLAN.workers}:"
    f"mv{PLAN.movers}:gm{PLAN.group_size_m}:agpr1"
)
ONE_WORKERS = 248
ONE_MOVERS = 8
ONE_REDUCERS = 56
ONE_REDUCE_ROWS = 32
ONE_GROUP_SIZE_M = 1
ONE_ARENA_BYTES = 256 * 1024 * 1024
N_TILES = PROBLEM.n // PROBLEM.block_n
ROWS_PER_CHUNK = PROBLEM.block_m
CHUNKS_PER_BAND = PROBLEM.rows_per_rank // ROWS_PER_CHUNK
CHUNK_ELEMENTS = ROWS_PER_CHUNK * PROBLEM.n
CHUNK_BYTES = CHUNK_ELEMENTS * 2
STAGING_OFFSET = PROBLEM.staging_bytes
ROW_DONE_OFFSET = STAGING_OFFSET + PROBLEM.staging_bytes + 256
MOVER_EPOCH_OFFSET = ROW_DONE_OFFSET + 256
REDUCER_EPOCH_OFFSET = MOVER_EPOCH_OFFSET + 256
assert REDUCER_EPOCH_OFFSET + ONE_REDUCERS * 4 <= ONE_ARENA_BYTES
ONE_FINGERPRINT = (
    f"{PROBLEM.fingerprint}:one-launch-v9:w{ONE_WORKERS}:"
    f"mv{ONE_MOVERS}:r{ONE_REDUCERS}:gm{ONE_GROUP_SIZE_M}:"
    f"chunks{CHUNKS_PER_BAND}:rr{ONE_REDUCE_ROWS}"
)
TWO_LAUNCH_FINGERPRINT = (
    f"{PROBLEM.fingerprint}:two-launch-v9:w{PLAN.workers}:"
    f"mv{PLAN.movers}:gm{ONE_GROUP_SIZE_M}:"
    f"chunks{CHUNKS_PER_BAND}:wait-reduce"
)
TWO_ROW_DONE_OFFSET = PROBLEM.done_offset
TWO_MOVER_EPOCH_OFFSET = PROBLEM.epoch_offset
EPILOGUE_WORKERS = 256
EPILOGUE_ROW_DONE_OFFSET = PROBLEM.done_offset
EPILOGUE_EPOCH_OFFSET = PROBLEM.epoch_offset
EPILOGUE_LOCK_OFFSET = EPILOGUE_EPOCH_OFFSET + 256
assert EPILOGUE_LOCK_OFFSET + PROBLEM.world * 4 <= PROBLEM.arena_bytes
EPILOGUE_FINGERPRINT = (
    f"{PROBLEM.fingerprint}:epilogue-sdma-v9:w{EPILOGUE_WORKERS}:"
    f"gm{ONE_GROUP_SIZE_M}:chunks{CHUNKS_PER_BAND}:fire-forget"
)
EPILOGUE_DRAIN_FINGERPRINT = f"{EPILOGUE_FINGERPRINT}:one-cta-drain"
EPILOGUE_HYBRID_FINGERPRINT = f"{EPILOGUE_FINGERPRINT}:hybrid-streams"
EPILOGUE_HYBRID_DRAIN_FINGERPRINT = (
    f"{EPILOGUE_HYBRID_FINGERPRINT}:one-cta-drain"
)
EPILOGUE_REDUCER_PROGRAMS = (128, 64, 32)
EPILOGUE_REDUCER_FINGERPRINTS = {
    programs: f"{EPILOGUE_FINGERPRINT}:reducers{programs}"
    for programs in EPILOGUE_REDUCER_PROGRAMS
}
SPLIT_MOVERS = PROBLEM.world
SPLIT_REDUCERS = 2 * N_TILES
SPLIT_REDUCE_ROWS = 32
SPLIT_REDUCER_EPOCH_OFFSET = PROBLEM.epoch_offset
SPLIT_GRID = SPLIT_MOVERS + SPLIT_REDUCERS
assert SPLIT_REDUCERS % N_TILES == 0
assert ROWS_PER_CHUNK % (SPLIT_REDUCERS // N_TILES) == 0
assert (
    SPLIT_REDUCER_EPOCH_OFFSET + SPLIT_REDUCERS * 4
    <= PROBLEM.arena_bytes
)
SPLIT_FINGERPRINT = (
    f"{PROBLEM.fingerprint}:split-stream-v9:"
    f"mv{SPLIT_MOVERS}:r{SPLIT_REDUCERS}:"
    f"chunks{CHUNKS_PER_BAND}:rr{SPLIT_REDUCE_ROWS}"
)
STREAM_BUILDERS = 240
STREAM_MOVERS = 8
STREAM_RESIDENT_REDUCERS = 8
STREAM_REDUCERS = N_TILES
STREAM_REDUCE_ROWS = 32
STREAM_TILES_PER_GROUP = 4
STREAM_GROUPS_PER_ROW = N_TILES // STREAM_TILES_PER_GROUP
STREAM_M_TILES_PER_BAND = PROBLEM.rows_per_rank // PROBLEM.block_m
STREAM_GROUPS_PER_BAND = (
    STREAM_M_TILES_PER_BAND * STREAM_GROUPS_PER_ROW
)
STREAM_TILE_ELEMENTS = PROBLEM.block_m * PROBLEM.block_n
STREAM_GROUP_ELEMENTS = STREAM_TILES_PER_GROUP * STREAM_TILE_ELEMENTS
STREAM_GROUP_BYTES = STREAM_GROUP_ELEMENTS * 2
STREAM_GROUP_COUNT = (
    (PROBLEM.m // PROBLEM.block_m) * STREAM_GROUPS_PER_ROW
)
STREAM_GROUP_DONE_OFFSET = PROBLEM.staging_bytes * 2 + 256
STREAM_MOVER_EPOCH_OFFSET = (
    (
        STREAM_GROUP_DONE_OFFSET
        + STREAM_GROUP_COUNT * 4
        + 255
    )
    // 256
) * 256
STREAM_REDUCER_EPOCH_OFFSET = STREAM_MOVER_EPOCH_OFFSET + 256
STREAM_QUEUED_REDUCERS = (
    STREAM_REDUCERS - STREAM_RESIDENT_REDUCERS
)
STREAM_GRID = (
    STREAM_MOVERS
    + STREAM_RESIDENT_REDUCERS
    + STREAM_BUILDERS
    + STREAM_QUEUED_REDUCERS
)
assert N_TILES % STREAM_TILES_PER_GROUP == 0
assert STREAM_GROUP_BYTES == 512 * 1024
assert (
    STREAM_REDUCER_EPOCH_OFFSET + STREAM_REDUCERS * 4
    <= ONE_ARENA_BYTES
)
STREAM_FINGERPRINT = (
    f"{PROBLEM.fingerprint}:tile-stream-v9:b{STREAM_BUILDERS}:"
    f"mv{STREAM_MOVERS}:rr{STREAM_RESIDENT_REDUCERS}:"
    f"qr{STREAM_QUEUED_REDUCERS}:g{STREAM_GROUP_BYTES}:"
    f"rows{STREAM_REDUCE_ROWS}"
)


@triton.jit
def _oracle_scatter_kernel(
    packet,
    partial,
    epoch_out,
    world: tl.constexpr,
    band_bytes: tl.constexpr,
    epoch_offset: tl.constexpr,
):
  dev_comm = cco.packet_u64(packet, 0)
  window = cco.packet_u64(packet, 2)
  local_ptr = cco.packet_u64(packet, 4)
  rank = tl.load(packet + 6).to(tl.int32)
  epoch_ptr = (local_ptr + epoch_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  epoch = tl.atomic_add(
      epoch_ptr, 1, sem="acq_rel", scope="sys"
  ) + 1
  partial_base = partial.to(tl.uint64, bitcast=True)
  for peer in tl.static_range(0, world):
    if peer != rank:
      destination = cco.window_lsa_ptr(
          window, peer, rank * band_bytes
      )
      source = partial_base + peer * band_bytes
      triton_cco.Sdma.put_ptr(
          dev_comm,
          peer,
          destination,
          source,
          band_bytes,
          0,
          coop=triton_cco.CoopScope.BLOCK,
          remote_signal=True,
      )
  for peer in tl.static_range(0, world):
    if peer != rank:
      triton_cco.Sdma.quiet_queue(dev_comm, peer, 0)
  tl.store(epoch_out, epoch)


@triton.jit
def _oracle_wait_kernel(
    packet,
    epoch_ptr,
    ready_out,
    world: tl.constexpr,
):
  dev_comm = cco.packet_u64(packet, 0)
  rank = tl.load(packet + 6).to(tl.int32)
  expected = tl.load(epoch_ptr).to(tl.uint64)
  for source in tl.static_range(0, world):
    if source != rank:
      cco.wait_sdma_acquire(dev_comm, source, expected)
  tl.store(ready_out, expected.to(tl.uint32))


@triton.jit
def _wait_chunks_kernel(
    packet,
    partial,
    ready_out,
    world: tl.constexpr,
    epoch_offset: tl.constexpr,
    signals_per_epoch: tl.constexpr,
):
  dev_comm = cco.packet_u64(packet, 0)
  local_ptr = cco.packet_u64(packet, 4)
  rank = tl.load(packet + 6).to(tl.int32)
  epochs = (local_ptr + epoch_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  expected = (
      tl.load(epochs + rank).to(tl.uint64) * signals_per_epoch
  )
  for source in tl.static_range(0, world):
    if source != rank:
      cco.wait_sdma_acquire(dev_comm, source, expected)
  dependency = partial.to(tl.uint64, bitcast=True)
  tl.store(
      ready_out,
      (expected + dependency - dependency).to(tl.uint32),
  )


@triton.jit
def _reduce_ready_kernel(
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
  window = cco.packet_u64(packet, 2)
  rank = tl.load(packet + 6).to(tl.int32)
  local_base = cco.window_lsa_ptr(window, rank, 0)
  dependency = tl.load(ready).to(tl.uint64)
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
    output_offset = offsets + (
        dependency - dependency
    ).to(tl.int32)
    tl.store(
        output + output_offset, acc.to(tl.bfloat16), mask=mask
    )


@triton.jit
def _wait_reduce_kernel(
    packet,
    partial,
    output,
    world: tl.constexpr,
    epoch_offset: tl.constexpr,
    signals_per_epoch: tl.constexpr,
    band_elements: tl.constexpr,
    band_bytes: tl.constexpr,
    block: tl.constexpr,
    num_programs: tl.constexpr,
):
  pid = tl.program_id(0)
  dev_comm = cco.packet_u64(packet, 0)
  window = cco.packet_u64(packet, 2)
  local_ptr = cco.packet_u64(packet, 4)
  rank = tl.load(packet + 6).to(tl.int32)
  epochs = (local_ptr + epoch_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  expected = (
      tl.load(epochs + rank).to(tl.uint64) * signals_per_epoch
  )
  for source in tl.static_range(0, world):
    if source != rank:
      cco.wait_sdma_acquire(dev_comm, source, expected)
  local_base = cco.window_lsa_ptr(window, rank, 0)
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
    tl.store(output + offsets, acc.to(tl.bfloat16), mask=mask)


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
    while tl.condition(tile_id < grid_mn, disable_licm=True):
      native_v9_highlevel.tile(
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


@gluon.jit
def _persistent_chunk_sdma_kernel(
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
    movers: gl.constexpr,
    row_done_offset: gl.constexpr,
    mover_epoch_offset: gl.constexpr,
    n_tiles: gl.constexpr,
    chunks_per_band: gl.constexpr,
    chunk_elements: gl.constexpr,
    chunk_bytes: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
):
  program = gl.program_id(0)
  local_ptr = cco.gluon_packet_u64(packet, 4)
  row_done = (local_ptr + row_done_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  if program < workers:
    tile_id = program
    while tl.condition(tile_id < grid_mn, disable_licm=True):
      pid_m = native_v9_highlevel.tile(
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
      gl.atomic_add(row_done + pid_m, 1, sem="release", scope="sys")
      tile_id += workers
  else:
    band = program - workers
    if band < movers:
      mover_epochs = (local_ptr + mover_epoch_offset).to(
          gl.pointer_type(gl.uint32), bitcast=True
      )
      epoch = (
          gl.atomic_add(
              mover_epochs + band, 1, sem="acq_rel", scope="sys"
          )
          + 1
      )
      dev_comm = cco.gluon_packet_u64(packet, 0)
      window = cco.gluon_packet_u64(packet, 2)
      rank = gluon_cco.DevComm.rank(dev_comm)
      for chunk in range(0, chunks_per_band):
        pid_m = band * chunks_per_band + chunk
        while gl.atomic_add(
            row_done + pid_m, 0, sem="acquire", scope="sys"
        ) < epoch * n_tiles:
          pass
        if band != rank:
          destination = gluon_cco.Window.lsa_ptr(
              window,
              band,
              rank * band_bytes + chunk * chunk_bytes,
          )
          source = (
              output_ptr
              + band * band_elements
              + chunk * chunk_elements
          ).to(gl.uint64, bitcast=True)
          nbytes = source - source + chunk_bytes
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


@gluon.jit
def _persistent_epilogue_sdma_kernel(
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
    world: gl.constexpr,
    workers: gl.constexpr,
    row_done_offset: gl.constexpr,
    epoch_offset: gl.constexpr,
    lock_offset: gl.constexpr,
    n_tiles: gl.constexpr,
    chunks_per_band: gl.constexpr,
    chunk_elements: gl.constexpr,
    chunk_bytes: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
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
  epochs = (local_ptr + epoch_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  locks = (local_ptr + lock_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )

  if program < world:
    gl.atomic_add(
        epochs + program, 1, sem="acq_rel", scope="sys"
    )

  tile_id = program
  while tl.condition(tile_id < grid_mn, disable_licm=True):
    pid_m = native_v9_highlevel.tile(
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
    if completed % n_tiles == 0:
      gl.atomic_add(
          row_done + pid_m, 0, sem="acquire", scope="gpu"
      )
      destination_rank = pid_m // chunks_per_band
      chunk = pid_m % chunks_per_band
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
            rank * band_bytes + chunk * chunk_bytes,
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


@gluon.jit
def _flat_sdma_kernel(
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
  if program < movers:
    band = program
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
  else:
    tile_id = program - movers
    if tile_id < grid_mn:
      native_v9_highlevel.tile(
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


@gluon.jit
def _wait_signal(dev_comm, source, expected):
  slot = gluon_cco.Sdma.signal_slot(dev_comm, source, 0)
  pointer = slot.to(gl.pointer_type(gl.uint64), bitcast=True)
  while gl.atomic_add(
      pointer, 0, sem="acquire", scope="sys"
  ) < expected:
    pass


@gluon.jit
def _one_launch_kernel(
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
    world: gl.constexpr,
    workers: gl.constexpr,
    movers: gl.constexpr,
    reducers: gl.constexpr,
    reduce_rows: gl.constexpr,
    rows_per_chunk: gl.constexpr,
    n_tiles: gl.constexpr,
    chunks_per_band: gl.constexpr,
    chunk_elements: gl.constexpr,
    chunk_bytes: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
    staging_offset: gl.constexpr,
    row_done_offset: gl.constexpr,
    mover_epoch_offset: gl.constexpr,
    reducer_epoch_offset: gl.constexpr,
):
  program = gl.program_id(0)

  if program < movers:
    dev_comm = cco.gluon_packet_u64(packet, 0)
    window = cco.gluon_packet_u64(packet, 2)
    local_ptr = cco.gluon_packet_u64(packet, 4)
    rank = gluon_cco.DevComm.rank(dev_comm)
    staging = (local_ptr + staging_offset).to(
        gl.pointer_type(gl.bfloat16), bitcast=True
    )
    row_done = (local_ptr + row_done_offset).to(
        gl.pointer_type(gl.uint32), bitcast=True
    )
    mover_epochs = (local_ptr + mover_epoch_offset).to(
        gl.pointer_type(gl.uint32), bitcast=True
    )
    band = program
    epoch = (
        gl.atomic_add(
            mover_epochs + band, 1, sem="acq_rel", scope="sys"
        )
        + 1
    )
    for chunk in range(0, chunks_per_band):
      chunks_per_tile: gl.constexpr = block_m // rows_per_chunk
      pid_m = (
          band * (chunks_per_band // chunks_per_tile)
          + chunk // chunks_per_tile
      )
      expected = epoch * n_tiles
      while gl.atomic_add(
          row_done + pid_m, 0, sem="acquire", scope="sys"
      ) < expected:
        pass
      if band != rank:
        destination = gluon_cco.Window.lsa_ptr(
            window,
            band,
            rank * band_bytes + chunk * chunk_bytes,
        )
        source = (
            staging
            + band * band_elements
            + chunk * chunk_elements
        ).to(gl.uint64, bitcast=True)
        nbytes = source - source + chunk_bytes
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
  elif program < movers + workers:
    local_ptr = cco.gluon_packet_u64(packet, 4)
    staging = (local_ptr + staging_offset).to(
        gl.pointer_type(gl.bfloat16), bitcast=True
    )
    row_done = (local_ptr + row_done_offset).to(
        gl.pointer_type(gl.uint32), bitcast=True
    )
    tile_id = program - movers
    while tl.condition(tile_id < grid_mn, disable_licm=True):
      pid_m = native_v9_highlevel.tile(
          a_ptr,
          b_ptr,
          staging,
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
      gl.atomic_add(row_done + pid_m, 1, sem="release", scope="sys")
      tile_id += workers
  else:
    reducer = program - movers - workers
    if reducer < reducers:
      dev_comm = cco.gluon_packet_u64(packet, 0)
      window = cco.gluon_packet_u64(packet, 2)
      local_ptr = cco.gluon_packet_u64(packet, 4)
      rank = gluon_cco.DevComm.rank(dev_comm)
      staging = (local_ptr + staging_offset).to(
          gl.pointer_type(gl.bfloat16), bitcast=True
      )
      row_done = (local_ptr + row_done_offset).to(
          gl.pointer_type(gl.uint32), bitcast=True
      )
      reducer_epochs = (local_ptr + reducer_epoch_offset).to(
          gl.pointer_type(gl.uint32), bitcast=True
      )
      epoch = (
          gl.atomic_add(
              reducer_epochs + reducer,
              1,
              sem="acq_rel",
              scope="sys",
          )
          + 1
      )
      layout: gl.constexpr = gl.BlockedLayout(
          [1, 8], [4, 16], [4, 1], [1, 0]
      )
      rows = gl.arange(0, reduce_rows, gl.SliceLayout(1, layout))
      cols = gl.arange(0, block_n, gl.SliceLayout(0, layout))
      remote_base = gluon_cco.Window.lsa_ptr(window, rank, 0)
      for chunk in range(0, chunks_per_band):
        chunks_per_tile: gl.constexpr = block_m // rows_per_chunk
        pid_m = (
            rank * (chunks_per_band // chunks_per_tile)
            + chunk // chunks_per_tile
        )
        while gl.atomic_add(
            row_done + pid_m, 0, sem="acquire", scope="sys"
        ) < epoch * n_tiles:
          pass
        expected = (epoch - 1) * chunks_per_band + chunk + 1
        for source in range(0, world):
          if source != rank:
            _wait_signal(dev_comm, source, expected)
        reducer_groups: gl.constexpr = reducers // n_tiles
        gl.static_assert(reducers % n_tiles == 0)
        n_tile = reducer % n_tiles
        rows_per_reducer: gl.constexpr = (
            rows_per_chunk // reducer_groups
        )
        row_start = (reducer // n_tiles) * rows_per_reducer
        row_end = row_start + rows_per_reducer
        while row_start < row_end:
          offsets = (
              chunk * chunk_elements
              + (row_start + rows[:, None]) * n
              + n_tile * block_n
              + cols[None, :]
          )
          own = staging + rank * band_elements + offsets
          acc = gl.load(own).to(gl.float32)
          for source in range(0, world):
            if source != rank:
              source_ptr = (
                  remote_base + source * band_bytes
              ).to(gl.pointer_type(gl.bfloat16), bitcast=True)
              acc += gl.load(source_ptr + offsets).to(gl.float32)
          gl.store(output_ptr + offsets, acc.to(gl.bfloat16))
          row_start += reduce_rows


@gluon.jit
def _split_stream_comm_kernel(
    partial_ptr,
    packet,
    output_ptr,
    n: gl.constexpr,
    block_n: gl.constexpr,
    world: gl.constexpr,
    movers: gl.constexpr,
    reducers: gl.constexpr,
    reduce_rows: gl.constexpr,
    rows_per_chunk: gl.constexpr,
    n_tiles: gl.constexpr,
    chunks_per_band: gl.constexpr,
    chunk_elements: gl.constexpr,
    chunk_bytes: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
    reducer_epoch_offset: gl.constexpr,
):
  """Scatters one completed partial and reduces each chunk as it arrives."""
  program = gl.program_id(0)
  dev_comm = cco.gluon_packet_u64(packet, 0)
  window = cco.gluon_packet_u64(packet, 2)
  local_ptr = cco.gluon_packet_u64(packet, 4)
  rank = gluon_cco.DevComm.rank(dev_comm)

  if program < movers:
    band = program
    if band != rank:
      for chunk in range(0, chunks_per_band):
        destination = gluon_cco.Window.lsa_ptr(
            window,
            band,
            rank * band_bytes + chunk * chunk_bytes,
        )
        source = (
            partial_ptr
            + band * band_elements
            + chunk * chunk_elements
        ).to(gl.uint64, bitcast=True)
        nbytes = source - source + chunk_bytes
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
  else:
    reducer = program - movers
    if reducer < reducers:
      reducer_epochs = (local_ptr + reducer_epoch_offset).to(
          gl.pointer_type(gl.uint32), bitcast=True
      )
      epoch = (
          gl.atomic_add(
              reducer_epochs + reducer,
              1,
              sem="acq_rel",
              scope="sys",
          )
          + 1
      )
      layout: gl.constexpr = gl.BlockedLayout(
          [1, 8], [4, 16], [4, 1], [1, 0]
      )
      rows = gl.arange(0, reduce_rows, gl.SliceLayout(1, layout))
      cols = gl.arange(0, block_n, gl.SliceLayout(0, layout))
      remote_base = gluon_cco.Window.lsa_ptr(window, rank, 0)
      reducer_groups: gl.constexpr = reducers // n_tiles
      gl.static_assert(reducers % n_tiles == 0)
      n_tile = reducer % n_tiles
      rows_per_reducer: gl.constexpr = rows_per_chunk // reducer_groups
      row_begin = (reducer // n_tiles) * rows_per_reducer
      for chunk in range(0, chunks_per_band):
        expected = (epoch - 1) * chunks_per_band + chunk + 1
        for source in range(0, world):
          if source != rank:
            _wait_signal(dev_comm, source, expected)
        row_start = row_begin
        row_end = row_start + rows_per_reducer
        while row_start < row_end:
          offsets = (
              chunk * chunk_elements
              + (row_start + rows[:, None]) * n
              + n_tile * block_n
              + cols[None, :]
          )
          own = partial_ptr + rank * band_elements + offsets
          acc = gl.load(own).to(gl.float32)
          for source in range(0, world):
            if source != rank:
              source_ptr = (
                  remote_base + source * band_bytes
              ).to(gl.pointer_type(gl.bfloat16), bitcast=True)
              acc += gl.load(source_ptr + offsets).to(gl.float32)
          gl.store(output_ptr + offsets, acc.to(gl.bfloat16))
          row_start += reduce_rows


@gluon.jit
def _tile_stream_reduce_role(
    packet,
    output_ptr,
    reducer,
    n: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    world: gl.constexpr,
    n_tiles: gl.constexpr,
    m_tiles_per_band: gl.constexpr,
    tiles_per_group: gl.constexpr,
    groups_per_row: gl.constexpr,
    groups_per_band: gl.constexpr,
    tile_elements: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
    staging_offset: gl.constexpr,
    group_done_offset: gl.constexpr,
    reducer_epoch_offset: gl.constexpr,
    reduce_rows: gl.constexpr,
):
  dev_comm = cco.gluon_packet_u64(packet, 0)
  window = cco.gluon_packet_u64(packet, 2)
  local_ptr = cco.gluon_packet_u64(packet, 4)
  rank = gluon_cco.DevComm.rank(dev_comm)
  staging = (local_ptr + staging_offset).to(
      gl.pointer_type(gl.bfloat16), bitcast=True
  )
  group_done = (local_ptr + group_done_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  reducer_epochs = (local_ptr + reducer_epoch_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  epoch = (
      gl.atomic_add(
          reducer_epochs + reducer,
          1,
          sem="acq_rel",
          scope="sys",
      )
      + 1
  )
  layout: gl.constexpr = gl.BlockedLayout(
      [1, 8], [4, 16], [4, 1], [1, 0]
  )
  rows = gl.arange(0, reduce_rows, gl.SliceLayout(1, layout))
  cols = gl.arange(0, block_n, gl.SliceLayout(0, layout))
  remote_base = gluon_cco.Window.lsa_ptr(window, rank, 0)
  n_group = reducer // tiles_per_group
  for row_tile in range(0, m_tiles_per_band):
    group = row_tile * groups_per_row + n_group
    pid_m = rank * m_tiles_per_band + row_tile
    global_group = pid_m * groups_per_row + n_group
    while gl.atomic_add(
        group_done + global_group,
        0,
        sem="acquire",
        scope="sys",
    ) < epoch * tiles_per_group:
      pass
    expected = (epoch - 1) * groups_per_band + group + 1
    tile_base = (
        row_tile * n_tiles + reducer
    ) * tile_elements
    row_start = reducer - reducer
    tile_offsets = (
        (row_start + rows[:, None]) * block_n
        + cols[None, :]
    )
    own = staging + rank * band_elements + tile_base
    acc = gl.load(own + tile_offsets).to(gl.float32)
    for source in range(0, world):
      if source != rank:
        _wait_signal(dev_comm, source, expected)
        source_ptr = (
            remote_base + source * band_bytes
        ).to(gl.pointer_type(gl.bfloat16), bitcast=True)
        acc += gl.load(
            source_ptr + tile_base + tile_offsets
        ).to(gl.float32)
    output_offsets = (
        (row_tile * block_m + row_start + rows[:, None]) * n
        + reducer * block_n
        + cols[None, :]
    )
    gl.store(output_ptr + output_offsets, acc.to(gl.bfloat16))
    row_start += reduce_rows
    while row_start < block_m:
      tile_offsets = (
          (row_start + rows[:, None]) * block_n
          + cols[None, :]
      )
      own = staging + rank * band_elements + tile_base
      acc = gl.load(own + tile_offsets).to(gl.float32)
      for source in range(0, world):
        if source != rank:
          source_ptr = (
              remote_base + source * band_bytes
          ).to(gl.pointer_type(gl.bfloat16), bitcast=True)
          acc += gl.load(
              source_ptr + tile_base + tile_offsets
          ).to(gl.float32)
      output_offsets = (
          (row_tile * block_m + row_start + rows[:, None]) * n
          + reducer * block_n
          + cols[None, :]
      )
      gl.store(output_ptr + output_offsets, acc.to(gl.bfloat16))
      row_start += reduce_rows


@gluon.jit
def _tile_stream_kernel(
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
    world: gl.constexpr,
    builders: gl.constexpr,
    movers: gl.constexpr,
    resident_reducers: gl.constexpr,
    reducers: gl.constexpr,
    reduce_rows: gl.constexpr,
    n_tiles: gl.constexpr,
    m_tiles_per_band: gl.constexpr,
    tiles_per_group: gl.constexpr,
    groups_per_row: gl.constexpr,
    groups_per_band: gl.constexpr,
    group_elements: gl.constexpr,
    group_bytes: gl.constexpr,
    tile_elements: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
    staging_offset: gl.constexpr,
    group_done_offset: gl.constexpr,
    mover_epoch_offset: gl.constexpr,
    reducer_epoch_offset: gl.constexpr,
):
  program = gl.program_id(0)
  if program < movers:
    dev_comm = cco.gluon_packet_u64(packet, 0)
    window = cco.gluon_packet_u64(packet, 2)
    local_ptr = cco.gluon_packet_u64(packet, 4)
    rank = gluon_cco.DevComm.rank(dev_comm)
    staging = (local_ptr + staging_offset).to(
        gl.pointer_type(gl.bfloat16), bitcast=True
    )
    group_done = (local_ptr + group_done_offset).to(
        gl.pointer_type(gl.uint32), bitcast=True
    )
    mover_epochs = (local_ptr + mover_epoch_offset).to(
        gl.pointer_type(gl.uint32), bitcast=True
    )
    band = program
    epoch = (
        gl.atomic_add(
            mover_epochs + band, 1, sem="acq_rel", scope="sys"
        )
        + 1
    )
    for group in range(0, groups_per_band):
      global_group = band * groups_per_band + group
      while gl.atomic_add(
          group_done + global_group,
          0,
          sem="acquire",
          scope="sys",
      ) < epoch * tiles_per_group:
        pass
      if band != rank:
        destination = gluon_cco.Window.lsa_ptr(
            window,
            band,
            rank * band_bytes + group * group_bytes,
        )
        source = (
            staging
            + band * band_elements
            + group * group_elements
        ).to(gl.uint64, bitcast=True)
        nbytes = source - source + group_bytes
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
    if band != rank:
      gluon_cco.Sdma.quiet_queue(dev_comm, band, 0)
  elif program < movers + resident_reducers:
    _tile_stream_reduce_role(
        packet,
        output_ptr,
        program - movers,
        n,
        block_m,
        block_n,
        world,
        n_tiles,
        m_tiles_per_band,
        tiles_per_group,
        groups_per_row,
        groups_per_band,
        tile_elements,
        band_elements,
        band_bytes,
        staging_offset,
        group_done_offset,
        reducer_epoch_offset,
        reduce_rows,
    )
  elif program < movers + resident_reducers + builders:
    local_ptr = cco.gluon_packet_u64(packet, 4)
    staging = (local_ptr + staging_offset).to(
        gl.pointer_type(gl.bfloat16), bitcast=True
    )
    tile_id = program - movers - resident_reducers
    while tl.condition(tile_id < grid_mn, disable_licm=True):
      native_v9_highlevel.tile(
          a_ptr,
          b_ptr,
          staging,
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
          True,
          True,
          group_done_offset - staging_offset,
          groups_per_row,
          tiles_per_group,
      )
      tile_id += builders
  else:
    reducer = program - movers - builders
    if reducer < reducers:
      _tile_stream_reduce_role(
          packet,
          output_ptr,
          reducer,
          n,
          block_m,
          block_n,
          world,
          n_tiles,
          m_tiles_per_band,
          tiles_per_group,
          groups_per_row,
          groups_per_band,
          tile_elements,
          band_elements,
          band_bytes,
          staging_offset,
          group_done_offset,
          reducer_epoch_offset,
          reduce_rows,
      )


def _local_reduce_scatter(a, b, packet):
  partial = jt.triton_call(
      a,
      b,
      packet,
      kernel=_persistent_sdma_kernel,
      m=PROBLEM.m,
      n=PROBLEM.n,
      k=PROBLEM.local_k,
      block_m=PROBLEM.block_m,
      block_n=PROBLEM.block_n,
      block_k=PROBLEM.block_k,
      num_xcds=native_v9_highlevel.NUM_XCDS,
      grid_mn=PROBLEM.grid_mn,
      group_size_m=PLAN.group_size_m,
      workers=PLAN.workers,
      movers=PLAN.movers,
      done_offset=PROBLEM.done_offset,
      epoch_offset=PROBLEM.epoch_offset,
      tiles_per_band=PROBLEM.tiles_per_band,
      m_tiles_per_band=PROBLEM.m_tiles_per_band,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      grid=(PLAN.workers + PLAN.movers,),
      out_type=jax.ShapeDtypeStruct((PROBLEM.m, PROBLEM.n), a.dtype),
      num_warps=native_v9_highlevel.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )
  ready = jt.triton_call(
      packet,
      partial,
      kernel=wgrad._wait_kernel,
      world=PROBLEM.world,
      epoch_offset=PROBLEM.epoch_offset,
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
      kernel=wgrad._reduce_kernel,
      world=PROBLEM.world,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      block=PLAN.reduce_block,
      num_programs=PLAN.reduce_programs,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(PLAN.reduce_programs,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, a.dtype),
  )


def _local_reduce_scatter_two_launch(a, b, packet):
  partial = jt.triton_call(
      a,
      b,
      packet,
      kernel=_persistent_chunk_sdma_kernel,
      m=PROBLEM.m,
      n=PROBLEM.n,
      k=PROBLEM.local_k,
      block_m=PROBLEM.block_m,
      block_n=PROBLEM.block_n,
      block_k=PROBLEM.block_k,
      num_xcds=native_v9_highlevel.NUM_XCDS,
      grid_mn=PROBLEM.grid_mn,
      group_size_m=ONE_GROUP_SIZE_M,
      workers=PLAN.workers,
      movers=PLAN.movers,
      row_done_offset=TWO_ROW_DONE_OFFSET,
      mover_epoch_offset=TWO_MOVER_EPOCH_OFFSET,
      n_tiles=N_TILES,
      chunks_per_band=CHUNKS_PER_BAND,
      chunk_elements=CHUNK_ELEMENTS,
      chunk_bytes=CHUNK_BYTES,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      grid=(PLAN.workers + PLAN.movers,),
      out_type=jax.ShapeDtypeStruct((PROBLEM.m, PROBLEM.n), a.dtype),
      num_warps=native_v9_highlevel.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )
  return jt.triton_call(
      packet,
      partial,
      kernel=_wait_reduce_kernel,
      world=PROBLEM.world,
      epoch_offset=PROBLEM.epoch_offset,
      signals_per_epoch=CHUNKS_PER_BAND,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      block=PLAN.reduce_block,
      num_programs=PLAN.reduce_programs,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(PLAN.reduce_programs,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, a.dtype),
  )


def _local_epilogue_sdma_partial(a, b, packet):
  return jt.triton_call(
      a,
      b,
      packet,
      kernel=_persistent_epilogue_sdma_kernel,
      m=PROBLEM.m,
      n=PROBLEM.n,
      k=PROBLEM.local_k,
      block_m=PROBLEM.block_m,
      block_n=PROBLEM.block_n,
      block_k=PROBLEM.block_k,
      num_xcds=native_v9_highlevel.NUM_XCDS,
      grid_mn=PROBLEM.grid_mn,
      group_size_m=ONE_GROUP_SIZE_M,
      world=PROBLEM.world,
      workers=EPILOGUE_WORKERS,
      row_done_offset=EPILOGUE_ROW_DONE_OFFSET,
      epoch_offset=EPILOGUE_EPOCH_OFFSET,
      lock_offset=EPILOGUE_LOCK_OFFSET,
      n_tiles=N_TILES,
      chunks_per_band=CHUNKS_PER_BAND,
      chunk_elements=CHUNK_ELEMENTS,
      chunk_bytes=CHUNK_BYTES,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      grid=(EPILOGUE_WORKERS,),
      out_type=jax.ShapeDtypeStruct((PROBLEM.m, PROBLEM.n), a.dtype),
      num_warps=native_v9_highlevel.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )


def _local_epilogue_wait_reduce(partial, packet, programs):
  return jt.triton_call(
      packet,
      partial,
      kernel=_wait_reduce_kernel,
      world=PROBLEM.world,
      epoch_offset=EPILOGUE_EPOCH_OFFSET,
      signals_per_epoch=CHUNKS_PER_BAND,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      block=PLAN.reduce_block,
      num_programs=programs,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(programs,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, partial.dtype),
  )


def _local_reduce_scatter_epilogue_sdma(a, b, packet):
  partial = _local_epilogue_sdma_partial(a, b, packet)
  return _local_epilogue_wait_reduce(
      partial, packet, PLAN.reduce_programs
  )


def _local_reduce_scatter_epilogue_r128(a, b, packet):
  partial = _local_epilogue_sdma_partial(a, b, packet)
  return _local_epilogue_wait_reduce(partial, packet, 128)


def _local_reduce_scatter_epilogue_r64(a, b, packet):
  partial = _local_epilogue_sdma_partial(a, b, packet)
  return _local_epilogue_wait_reduce(partial, packet, 64)


def _local_reduce_scatter_epilogue_r32(a, b, packet):
  partial = _local_epilogue_sdma_partial(a, b, packet)
  return _local_epilogue_wait_reduce(partial, packet, 32)


def _local_reduce_scatter_epilogue_drain(a, b, packet):
  partial = _local_epilogue_sdma_partial(a, b, packet)
  ready = jt.triton_call(
      packet,
      partial,
      kernel=_wait_chunks_kernel,
      world=PROBLEM.world,
      epoch_offset=EPILOGUE_EPOCH_OFFSET,
      signals_per_epoch=CHUNKS_PER_BAND,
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
      kernel=_reduce_ready_kernel,
      world=PROBLEM.world,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      block=PLAN.reduce_block,
      num_programs=PLAN.reduce_programs,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(PLAN.reduce_programs,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, a.dtype),
  )


def _local_reduce_scatter_flat(a, b, packet):
  partial = jt.triton_call(
      a,
      b,
      packet,
      kernel=_flat_sdma_kernel,
      m=PROBLEM.m,
      n=PROBLEM.n,
      k=PROBLEM.local_k,
      block_m=PROBLEM.block_m,
      block_n=PROBLEM.block_n,
      block_k=PROBLEM.block_k,
      num_xcds=native_v9_highlevel.NUM_XCDS,
      grid_mn=PROBLEM.grid_mn,
      group_size_m=PLAN.group_size_m,
      movers=PLAN.movers,
      done_offset=PROBLEM.done_offset,
      epoch_offset=PROBLEM.epoch_offset,
      tiles_per_band=PROBLEM.tiles_per_band,
      m_tiles_per_band=PROBLEM.m_tiles_per_band,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      grid=(PLAN.movers + PROBLEM.grid_mn,),
      out_type=jax.ShapeDtypeStruct((PROBLEM.m, PROBLEM.n), a.dtype),
      num_warps=native_v9_highlevel.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )
  ready = jt.triton_call(
      packet,
      partial,
      kernel=wgrad._wait_kernel,
      world=PROBLEM.world,
      epoch_offset=PROBLEM.epoch_offset,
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
      kernel=wgrad._reduce_kernel,
      world=PROBLEM.world,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      block=PLAN.reduce_block,
      num_programs=PLAN.reduce_programs,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(PLAN.reduce_programs,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, a.dtype),
  )


def _local_reduce_scatter_oracle(a, b, packet):
  partial = km_kn_v1.highlevel_v9_local(a, b)
  epoch = jt.triton_call(
      packet,
      partial,
      kernel=_oracle_scatter_kernel,
      world=PROBLEM.world,
      band_bytes=PROBLEM.band_bytes,
      epoch_offset=PROBLEM.epoch_offset,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=1,
      grid=(1,),
      out_type=jax.ShapeDtypeStruct((1,), jnp.uint32),
  )
  ready = jt.triton_call(
      packet,
      epoch,
      kernel=_oracle_wait_kernel,
      world=PROBLEM.world,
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
      kernel=wgrad._reduce_kernel,
      world=PROBLEM.world,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      block=PLAN.reduce_block,
      num_programs=PLAN.reduce_programs,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(PLAN.reduce_programs,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, a.dtype),
  )


def _local_reduce_scatter_one_launch(a, b, packet):
  return jt.triton_call(
      a,
      b,
      packet,
      kernel=_one_launch_kernel,
      m=PROBLEM.m,
      n=PROBLEM.n,
      k=PROBLEM.local_k,
      block_m=PROBLEM.block_m,
      block_n=PROBLEM.block_n,
      block_k=PROBLEM.block_k,
      num_xcds=native_v9_highlevel.NUM_XCDS,
      grid_mn=PROBLEM.grid_mn,
      group_size_m=ONE_GROUP_SIZE_M,
      world=PROBLEM.world,
      workers=ONE_WORKERS,
      movers=ONE_MOVERS,
      reducers=ONE_REDUCERS,
      reduce_rows=ONE_REDUCE_ROWS,
      rows_per_chunk=ROWS_PER_CHUNK,
      n_tiles=N_TILES,
      chunks_per_band=CHUNKS_PER_BAND,
      chunk_elements=CHUNK_ELEMENTS,
      chunk_bytes=CHUNK_BYTES,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      staging_offset=STAGING_OFFSET,
      row_done_offset=ROW_DONE_OFFSET,
      mover_epoch_offset=MOVER_EPOCH_OFFSET,
      reducer_epoch_offset=REDUCER_EPOCH_OFFSET,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      grid=(ONE_MOVERS + ONE_WORKERS + ONE_REDUCERS,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, a.dtype),
      num_warps=native_v9_highlevel.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )


def _local_reduce_scatter_tile_stream(a, b, packet):
  return jt.triton_call(
      a,
      b,
      packet,
      kernel=_tile_stream_kernel,
      m=PROBLEM.m,
      n=PROBLEM.n,
      k=PROBLEM.local_k,
      block_m=PROBLEM.block_m,
      block_n=PROBLEM.block_n,
      block_k=PROBLEM.block_k,
      num_xcds=native_v9_highlevel.NUM_XCDS,
      grid_mn=PROBLEM.grid_mn,
      group_size_m=ONE_GROUP_SIZE_M,
      world=PROBLEM.world,
      builders=STREAM_BUILDERS,
      movers=STREAM_MOVERS,
      resident_reducers=STREAM_RESIDENT_REDUCERS,
      reducers=STREAM_REDUCERS,
      reduce_rows=STREAM_REDUCE_ROWS,
      n_tiles=N_TILES,
      m_tiles_per_band=STREAM_M_TILES_PER_BAND,
      tiles_per_group=STREAM_TILES_PER_GROUP,
      groups_per_row=STREAM_GROUPS_PER_ROW,
      groups_per_band=STREAM_GROUPS_PER_BAND,
      group_elements=STREAM_GROUP_ELEMENTS,
      group_bytes=STREAM_GROUP_BYTES,
      tile_elements=STREAM_TILE_ELEMENTS,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      staging_offset=STAGING_OFFSET,
      group_done_offset=STREAM_GROUP_DONE_OFFSET,
      mover_epoch_offset=STREAM_MOVER_EPOCH_OFFSET,
      reducer_epoch_offset=STREAM_REDUCER_EPOCH_OFFSET,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      grid=(STREAM_GRID,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, a.dtype),
      num_warps=native_v9_highlevel.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )


def _local_split_partial(a, b):
  partial = km_kn_v1.highlevel_v9_persistent_local(a, b)
  return partial[jnp.newaxis, :, :]


def _local_split_reduce(partials, packet):
  return jt.triton_call(
      partials,
      packet,
      kernel=_split_stream_comm_kernel,
      n=PROBLEM.n,
      block_n=PROBLEM.block_n,
      world=PROBLEM.world,
      movers=SPLIT_MOVERS,
      reducers=SPLIT_REDUCERS,
      reduce_rows=SPLIT_REDUCE_ROWS,
      rows_per_chunk=ROWS_PER_CHUNK,
      n_tiles=N_TILES,
      chunks_per_band=CHUNKS_PER_BAND,
      chunk_elements=CHUNK_ELEMENTS,
      chunk_bytes=CHUNK_BYTES,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      reducer_epoch_offset=SPLIT_REDUCER_EPOCH_OFFSET,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      grid=(SPLIT_GRID,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, partials.dtype),
      num_warps=4,
  )


def _local_epilogue_hybrid_partial(a, b, packet):
  partial = _local_epilogue_sdma_partial(a, b, packet)
  return partial[jnp.newaxis, :, :]


def _local_epilogue_hybrid_reduce(partials, packet):
  return jt.triton_call(
      packet,
      partials,
      kernel=_wait_reduce_kernel,
      world=PROBLEM.world,
      epoch_offset=EPILOGUE_EPOCH_OFFSET,
      signals_per_epoch=CHUNKS_PER_BAND,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      block=PLAN.reduce_block,
      num_programs=PLAN.reduce_programs,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(PLAN.reduce_programs,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, partials.dtype),
  )


def _local_epilogue_hybrid_drain(partials, packet):
  ready = jt.triton_call(
      packet,
      partials,
      kernel=_wait_chunks_kernel,
      world=PROBLEM.world,
      epoch_offset=EPILOGUE_EPOCH_OFFSET,
      signals_per_epoch=CHUNKS_PER_BAND,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=1,
      grid=(1,),
      out_type=jax.ShapeDtypeStruct((1,), jnp.uint32),
  )
  return jt.triton_call(
      packet,
      partials,
      ready,
      kernel=_reduce_ready_kernel,
      world=PROBLEM.world,
      band_elements=PROBLEM.band_elements,
      band_bytes=PROBLEM.band_bytes,
      block=PLAN.reduce_block,
      num_programs=PLAN.reduce_programs,
      extern_libs=cco.extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(PLAN.reduce_programs,),
      out_type=jax.ShapeDtypeStruct(PROBLEM.output_shape, partials.dtype),
  )


@custom_partitioning
def _candidate(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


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


_candidate.def_partition(
    _partition,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _candidate_two_launch(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_two_launch(mesh, arg_shapes, result_shapes):
  base_mesh, _, output, shardings = _partition(
      mesh, arg_shapes, result_shapes
  )
  return base_mesh, _local_reduce_scatter_two_launch, output, shardings


_candidate_two_launch.def_partition(
    _partition_two_launch,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _candidate_epilogue_sdma(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_epilogue_sdma(mesh, arg_shapes, result_shapes):
  base_mesh, _, output, shardings = _partition(
      mesh, arg_shapes, result_shapes
  )
  return (
      base_mesh,
      _local_reduce_scatter_epilogue_sdma,
      output,
      shardings,
  )


_candidate_epilogue_sdma.def_partition(
    _partition_epilogue_sdma,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


def _partition_epilogue_reducers(
    local_impl, mesh, arg_shapes, result_shapes
):
  base_mesh, _, output, shardings = _partition(
      mesh, arg_shapes, result_shapes
  )
  return base_mesh, local_impl, output, shardings


@custom_partitioning
def _candidate_epilogue_r128(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_epilogue_r128(mesh, arg_shapes, result_shapes):
  return _partition_epilogue_reducers(
      _local_reduce_scatter_epilogue_r128,
      mesh,
      arg_shapes,
      result_shapes,
  )


_candidate_epilogue_r128.def_partition(
    _partition_epilogue_r128,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _candidate_epilogue_r64(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_epilogue_r64(mesh, arg_shapes, result_shapes):
  return _partition_epilogue_reducers(
      _local_reduce_scatter_epilogue_r64,
      mesh,
      arg_shapes,
      result_shapes,
  )


_candidate_epilogue_r64.def_partition(
    _partition_epilogue_r64,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _candidate_epilogue_r32(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_epilogue_r32(mesh, arg_shapes, result_shapes):
  return _partition_epilogue_reducers(
      _local_reduce_scatter_epilogue_r32,
      mesh,
      arg_shapes,
      result_shapes,
  )


_candidate_epilogue_r32.def_partition(
    _partition_epilogue_r32,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _candidate_epilogue_drain(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_epilogue_drain(mesh, arg_shapes, result_shapes):
  base_mesh, _, output, shardings = _partition(
      mesh, arg_shapes, result_shapes
  )
  return (
      base_mesh,
      _local_reduce_scatter_epilogue_drain,
      output,
      shardings,
  )


_candidate_epilogue_drain.def_partition(
    _partition_epilogue_drain,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _candidate_flat(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_flat(mesh, arg_shapes, result_shapes):
  base_mesh, _, output, shardings = _partition(
      mesh, arg_shapes, result_shapes
  )
  return base_mesh, _local_reduce_scatter_flat, output, shardings


_candidate_flat.def_partition(
    _partition_flat,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _candidate_oracle(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_oracle(mesh, arg_shapes, result_shapes):
  base_mesh, _, output, shardings = _partition(
      mesh, arg_shapes, result_shapes
  )
  return base_mesh, _local_reduce_scatter_oracle, output, shardings


_candidate_oracle.def_partition(
    _partition_oracle,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _candidate_one_launch(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_one_launch(mesh, arg_shapes, result_shapes):
  base_mesh, _, output, shardings = _partition(
      mesh, arg_shapes, result_shapes
  )
  return base_mesh, _local_reduce_scatter_one_launch, output, shardings


_candidate_one_launch.def_partition(
    _partition_one_launch,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _candidate_tile_stream(a, b, packet):
  marker = packet[0, 0].astype(a.dtype) * jnp.asarray(0, a.dtype)
  return (a.T @ b + marker).astype(a.dtype)


def _partition_tile_stream(mesh, arg_shapes, result_shapes):
  base_mesh, _, output, shardings = _partition(
      mesh, arg_shapes, result_shapes
  )
  return base_mesh, _local_reduce_scatter_tile_stream, output, shardings


_candidate_tile_stream.def_partition(
    _partition_tile_stream,
    infer_sharding_from_operands=wgrad._infer_sharding,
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


@custom_partitioning
def _split_partial_candidate(a, b):
  a_by_rank = a.reshape(
      PROBLEM.world, PROBLEM.local_k, PROBLEM.m
  )
  b_by_rank = b.reshape(
      PROBLEM.world, PROBLEM.local_k, PROBLEM.n
  )
  return jax.vmap(lambda lhs, rhs: lhs.T @ rhs)(a_by_rank, b_by_rank)


def _infer_split_partial_sharding(mesh, arg_shapes, result_shapes):
  del result_shapes
  a = arg_shapes[0]
  a_spec = tuple(a.sharding.spec) + (None,) * (
      a.ndim - len(a.sharding.spec)
  )
  return jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(a_spec[0], None, None)
  )


def _partition_split_partial(mesh, arg_shapes, result_shapes):
  output = _infer_split_partial_sharding(
      mesh, arg_shapes, result_shapes
  )
  a, b = arg_shapes
  return mesh, _local_split_partial, output, (a.sharding, b.sharding)


_split_partial_candidate.def_partition(
    _partition_split_partial,
    infer_sharding_from_operands=_infer_split_partial_sharding,
    sharding_rule=(
        "(device local_rows) input_feature, "
        "(device local_rows) output_feature -> "
        "device input_feature output_feature"
    ),
    reduction_factors=("local_rows",),
    need_replication_factors=("input_feature", "output_feature"),
    local_rows=PROBLEM.local_k,
)


@custom_partitioning
def _split_reduce_candidate(partials, packet):
  marker = (
      packet[0, 0].astype(partials.dtype)
      * jnp.asarray(0, partials.dtype)
  )
  return (partials.sum(axis=0) + marker).astype(partials.dtype)


def _infer_split_reduce_sharding(mesh, arg_shapes, result_shapes):
  del result_shapes
  partials = arg_shapes[0]
  partial_spec = tuple(partials.sharding.spec) + (None,) * (
      partials.ndim - len(partials.sharding.spec)
  )
  return jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(partial_spec[0], None)
  )


def _partition_split_reduce(mesh, arg_shapes, result_shapes):
  output = _infer_split_reduce_sharding(
      mesh, arg_shapes, result_shapes
  )
  partials, packet = arg_shapes
  return (
      mesh,
      _local_split_reduce,
      output,
      (partials.sharding, packet.sharding),
  )


_split_reduce_candidate.def_partition(
    _partition_split_reduce,
    infer_sharding_from_operands=_infer_split_reduce_sharding,
    sharding_rule=(
        "device input_feature output_feature, device word -> "
        "(device local_feature) output_feature"
    ),
    need_replication_factors=("input_feature", "output_feature", "word"),
    local_feature=PROBLEM.rows_per_rank,
)


@custom_partitioning
def _epilogue_hybrid_partial_candidate(a, b, packet):
  a_by_rank = a.reshape(
      PROBLEM.world, PROBLEM.local_k, PROBLEM.m
  )
  b_by_rank = b.reshape(
      PROBLEM.world, PROBLEM.local_k, PROBLEM.n
  )
  partials = jax.vmap(lambda lhs, rhs: lhs.T @ rhs)(
      a_by_rank, b_by_rank
  )
  marker = (
      packet[:, 0].astype(partials.dtype)
      * jnp.asarray(0, partials.dtype)
  )
  return partials + marker[:, jnp.newaxis, jnp.newaxis]


def _partition_epilogue_hybrid_partial(
    mesh, arg_shapes, result_shapes
):
  output = _infer_split_partial_sharding(
      mesh, arg_shapes, result_shapes
  )
  a, b, packet = arg_shapes
  return (
      mesh,
      _local_epilogue_hybrid_partial,
      output,
      (a.sharding, b.sharding, packet.sharding),
  )


_epilogue_hybrid_partial_candidate.def_partition(
    _partition_epilogue_hybrid_partial,
    infer_sharding_from_operands=_infer_split_partial_sharding,
    sharding_rule=(
        "(device local_rows) input_feature, "
        "(device local_rows) output_feature, device word -> "
        "device input_feature output_feature"
    ),
    reduction_factors=("local_rows",),
    need_replication_factors=(
        "input_feature",
        "output_feature",
        "word",
    ),
    local_rows=PROBLEM.local_k,
)


@custom_partitioning
def _epilogue_hybrid_reduce_candidate(partials, packet):
  marker = (
      packet[0, 0].astype(partials.dtype)
      * jnp.asarray(0, partials.dtype)
  )
  return (partials.sum(axis=0) + marker).astype(partials.dtype)


def _partition_epilogue_hybrid_reduce(
    mesh, arg_shapes, result_shapes
):
  output = _infer_split_reduce_sharding(
      mesh, arg_shapes, result_shapes
  )
  partials, packet = arg_shapes
  return (
      mesh,
      _local_epilogue_hybrid_reduce,
      output,
      (partials.sharding, packet.sharding),
  )


_epilogue_hybrid_reduce_candidate.def_partition(
    _partition_epilogue_hybrid_reduce,
    infer_sharding_from_operands=_infer_split_reduce_sharding,
    sharding_rule=(
        "device input_feature output_feature, device word -> "
        "(device local_feature) output_feature"
    ),
    need_replication_factors=("input_feature", "output_feature", "word"),
    local_feature=PROBLEM.rows_per_rank,
)


@custom_partitioning
def _epilogue_hybrid_drain_candidate(partials, packet):
  marker = (
      packet[0, 0].astype(partials.dtype)
      * jnp.asarray(0, partials.dtype)
  )
  return (partials.sum(axis=0) + marker).astype(partials.dtype)


def _partition_epilogue_hybrid_drain(
    mesh, arg_shapes, result_shapes
):
  output = _infer_split_reduce_sharding(
      mesh, arg_shapes, result_shapes
  )
  partials, packet = arg_shapes
  return (
      mesh,
      _local_epilogue_hybrid_drain,
      output,
      (partials.sharding, packet.sharding),
  )


_epilogue_hybrid_drain_candidate.def_partition(
    _partition_epilogue_hybrid_drain,
    infer_sharding_from_operands=_infer_split_reduce_sharding,
    sharding_rule=(
        "device input_feature output_feature, device word -> "
        "(device local_feature) output_feature"
    ),
    need_replication_factors=("input_feature", "output_feature", "word"),
    local_feature=PROBLEM.rows_per_rank,
)


def reduce_scatter(a, b, packet):
  """Returns the experimental high-level-v9 B2 reduce-scatter."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("B2 intra-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _candidate(a, b, packet)


def reduce_scatter_two_launch(a, b, packet):
  """Returns v9 compute/SDMA followed by one wait/reduce launch."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("B2 intra-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _candidate_two_launch(a, b, packet)


def reduce_scatter_epilogue_sdma(a, b, packet):
  """Returns v9 with last-tile, fire-and-forget SDMA submission."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("epilogue-SDMA intra-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _candidate_epilogue_sdma(a, b, packet)


def _reduce_scatter_epilogue_reducers(candidate, a, b, packet):
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("epilogue-reducer operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return candidate(a, b, packet)


def reduce_scatter_epilogue_r128(a, b, packet):
  """Returns epilogue SDMA with 128 combined wait/reduce CTAs."""
  return _reduce_scatter_epilogue_reducers(
      _candidate_epilogue_r128, a, b, packet
  )


def reduce_scatter_epilogue_r64(a, b, packet):
  """Returns epilogue SDMA with 64 combined wait/reduce CTAs."""
  return _reduce_scatter_epilogue_reducers(
      _candidate_epilogue_r64, a, b, packet
  )


def reduce_scatter_epilogue_r32(a, b, packet):
  """Returns epilogue SDMA with 32 combined wait/reduce CTAs."""
  return _reduce_scatter_epilogue_reducers(
      _candidate_epilogue_r32, a, b, packet
  )


def reduce_scatter_epilogue_drain(a, b, packet):
  """Returns epilogue SDMA with a one-CTA drain before reduction."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("epilogue-drain intra-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _candidate_epilogue_drain(a, b, packet)


def epilogue_hybrid_partial_wgrad(a, b, packet):
  """Returns rank-indexed partials while submitting epilogue SDMA."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("hybrid epilogue operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _epilogue_hybrid_partial_candidate(a, b, packet)


def epilogue_hybrid_reduce(partials, packet):
  """Waits for epilogue SDMA and reduces rank-indexed partials."""
  expected = (PROBLEM.world, PROBLEM.m, PROBLEM.n)
  if partials.dtype != jnp.bfloat16:
    raise ValueError("hybrid epilogue partials must be BF16")
  if partials.shape != expected:
    raise ValueError(f"unsupported partial shape {partials.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _epilogue_hybrid_reduce_candidate(partials, packet)


def epilogue_hybrid_drain(partials, packet):
  """Drains epilogue SDMA with one CTA before reducing partials."""
  expected = (PROBLEM.world, PROBLEM.m, PROBLEM.n)
  if partials.dtype != jnp.bfloat16:
    raise ValueError("hybrid epilogue partials must be BF16")
  if partials.shape != expected:
    raise ValueError(f"unsupported partial shape {partials.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _epilogue_hybrid_drain_candidate(partials, packet)


def reduce_scatter_epilogue_hybrid(a, b, packet):
  """Runs epilogue GEMM on the main stream and reduction on stream 1."""
  from jax.experimental.compute_on import compute_on  # pylint: disable=g-import-not-at-top

  partials = epilogue_hybrid_partial_wgrad(a, b, packet)
  async_reduce = compute_on(
      epilogue_hybrid_reduce,
      compute_type="gpu_stream:1",
      out_memory_spaces=jax.memory.Space.Device,
  )
  return async_reduce(partials, packet)


def reduce_scatter_epilogue_hybrid_drain(a, b, packet):
  """Runs main-stream epilogue GEMM with an async one-CTA drain."""
  from jax.experimental.compute_on import compute_on  # pylint: disable=g-import-not-at-top

  partials = epilogue_hybrid_partial_wgrad(a, b, packet)
  async_reduce = compute_on(
      epilogue_hybrid_drain,
      compute_type="gpu_stream:1",
      out_memory_spaces=jax.memory.Space.Device,
  )
  return async_reduce(partials, packet)


def split_partial_wgrad(a, b):
  """Returns one full partial wgrad per data-parallel rank."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("split-stream intra-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  return _split_partial_candidate(a, b)


def split_reduce_partials(partials, packet):
  """Scatters and reduces rank-indexed partials with MORI CCO."""
  expected = (PROBLEM.world, PROBLEM.m, PROBLEM.n)
  if partials.dtype != jnp.bfloat16:
    raise ValueError("split-stream partials must be BF16")
  if partials.shape != expected:
    raise ValueError(f"unsupported partial shape {partials.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _split_reduce_candidate(partials, packet)


def reduce_scatter_split_stream(a, b, packet):
  """Runs v9 GEMM on the main stream and only MORI work on stream 1."""
  from jax.experimental.compute_on import compute_on  # pylint: disable=g-import-not-at-top

  partials = split_partial_wgrad(a, b)
  async_reduce = compute_on(
      split_reduce_partials,
      compute_type="gpu_stream:1",
      out_memory_spaces=jax.memory.Space.Device,
  )
  return async_reduce(partials, packet)


def reduce_scatter_flat(a, b, packet):
  """Returns B2 with resident movers and one CTA per compute tile."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("B2 intra-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _candidate_flat(a, b, packet)


def reduce_scatter_oracle(a, b, packet):
  """Returns the four-call high-level-v9 MORI oracle."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("B2 intra-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _candidate_oracle(a, b, packet)


def reduce_scatter_one_launch(a, b, packet):
  """Returns tile-streamed compute, SDMA and reduction in one launch."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("B2 intra-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _candidate_one_launch(a, b, packet)


def reduce_scatter_tile_stream(a, b, packet):
  """Returns tile-major compute, SDMA and reduction in one launch."""
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("B2 intra-v9 operands must be BF16")
  if a.shape != (PROBLEM.global_k, PROBLEM.m):
    raise ValueError(f"unsupported A shape {a.shape}")
  if b.shape != (PROBLEM.global_k, PROBLEM.n):
    raise ValueError(f"unsupported B shape {b.shape}")
  if packet.shape != (PROBLEM.world, cco.PACKET_WORDS):
    raise ValueError(f"unsupported CCO packet {packet.shape}")
  return _candidate_tile_stream(a, b, packet)
