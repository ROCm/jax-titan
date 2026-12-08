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
