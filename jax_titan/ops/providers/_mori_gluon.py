"""Gluon kernels and MORI CCO device calls for the FSDP provider."""

import functools

import jax
import jax.numpy as jnp
import jax_triton as jt
from jax.experimental.custom_partitioning import custom_partitioning
import triton
import triton.language as tl
from mori.ir.triton import cco
from mori.ir.gluon import cco as gluon_cco
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import _core as gl_core
from triton.language import core as tl_core

from jax_titan.ops.partitioned import partitioned
from jax_titan.ops.providers import _kernel_sources

_PACKET_WORDS = 8
_CCO_LIBRARY = "libmori_cco_device"
_SMOKE_RECV_OFFSET = 4096
_WORLD = 8
_DW_M = 4096
_DW_N = 14336
_DW_K_LOCAL = 8192
_DW_ROWS_PER_RANK = _DW_M // _WORLD
_DW_BAND_ELEMENTS = _DW_ROWS_PER_RANK * _DW_N
_DW_BAND_BYTES = _DW_BAND_ELEMENTS * 2
_DW_PARTIAL_ELEMENTS = _DW_M * _DW_N
_DW_EPOCH_OFFSET = _WORLD * _DW_BAND_BYTES
_DW_BLOCK = 1024
_DW_REDUCE_GRID = 256
_DW_GEMM = {
    "BLOCK_M": 256,
    "BLOCK_N": 256,
    "BLOCK_K": 64,
    "GRID_MN": (_DW_M // 256) * (_DW_N // 256),
    "NUM_XCDS": 8,
    "GROUP_SIZE_M": 4,
}
_V9 = _kernel_sources.gluon_intra_gemm().v9_beyond_hotloop
_INTER_WAVE = _kernel_sources.gluon_gemm("a16w16").a16w16_kernel
_REGISTER_MODULE = _kernel_sources.gluon_register_pipeline_gemm()
_REGISTER_PIPELINE = _REGISTER_MODULE.a16w16_inter_wave_gfx942
_GET_PIDS = _REGISTER_MODULE.get_pids

_PATHB_WORKERS = 248
_PATHB_MOVERS = _WORLD
_PATHB_DONE_OFFSET = _WORLD * _DW_BAND_BYTES + 256
_PATHB_EPOCH_OFFSET = _PATHB_DONE_OFFSET + 64
_PATHB_TILES_PER_BAND = (
    (_DW_ROWS_PER_RANK // _DW_GEMM["BLOCK_M"])
    * (_DW_N // _DW_GEMM["BLOCK_N"])
)

_PATHB_FULL_WORKERS = 192
_PATHB_FULL_MOVERS = _WORLD
_PATHB_FULL_REDUCERS = 56
_PATHB_FULL_STAGING_OFFSET = _WORLD * _DW_BAND_BYTES
_PATHB_FULL_DONE_OFFSET = (
    _PATHB_FULL_STAGING_OFFSET + _DW_PARTIAL_ELEMENTS * 2
)
_PATHB_FULL_MOVER_EPOCH_OFFSET = _PATHB_FULL_DONE_OFFSET + 64
_PATHB_FULL_REDUCER_EPOCH_OFFSET = (
    _PATHB_FULL_MOVER_EPOCH_OFFSET + 64
)
_PATHB_FULL_REDUCE_BLOCK = 16384
_PATHB_ARENA_BYTES = 256 * 1024 * 1024


def _cco_query(symbol):
  @gl_core.builtin
  def query(dev_comm, _semantic=None):
    return tl_core.extern_elementwise(
        _CCO_LIBRARY,
        "",
        [dev_comm],
        {(gl.uint64,): (symbol, gl.int32)},
        is_pure=True,
        _semantic=_semantic,
    )

  return query


_cco_rank = _cco_query("cco_devcomm_rank")
_cco_world_size = _cco_query("cco_devcomm_world_size")
_cco_lsa_rank = _cco_query("cco_devcomm_lsa_rank")
_cco_lsa_size = _cco_query("cco_devcomm_lsa_size")


@gluon.jit
def _resource_query_kernel(packet, output, PACKET_WORDS: gl.constexpr):
  row = gl.program_id(0)
  base = row * PACKET_WORDS
  lo = gl.load(packet + base).to(gl.uint64)
  hi = gl.load(packet + base + 1).to(gl.uint64)
  dev_comm = lo | (hi << 32)
  gl.store(output + row * 4, gluon_cco.DevComm.rank(dev_comm))
  gl.store(output + row * 4 + 1, gluon_cco.DevComm.world_size(dev_comm))
  gl.store(output + row * 4 + 2, gluon_cco.DevComm.lsa_rank(dev_comm))
  gl.store(output + row * 4 + 3, gluon_cco.DevComm.lsa_size(dev_comm))


@functools.cache
def _extern_libs():
  return gluon_cco.get_extern_libs()


def _resource_query_local(packet, params):
  del params
  rows = packet.shape[0]
  return jt.triton_call(
      packet,
      kernel=_resource_query_kernel,
      PACKET_WORDS=_PACKET_WORDS,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      grid=(rows,),
      out_type=jax.ShapeDtypeStruct((rows, 4), jnp.int32),
  )


_resource_query = partitioned(
    _resource_query_local,
    (("device", "word"),),
    (("device", "field"),),
    replicated=("word", "field"),
)


def resource_query(packet):
  """Returns `[rank, world_size, lsa_rank, lsa_size]` for every packet row."""
  if packet.ndim != 2 or packet.shape[1] != _PACKET_WORDS:
    raise ValueError(
        f"CCO packet must be [devices, {_PACKET_WORDS}], got {packet.shape}"
    )
  return _resource_query(packet, ())


@triton.jit
def _packet_u64(packet, word):
  lo = tl.load(packet + word).to(tl.uint64)
  hi = tl.load(packet + word + 1).to(tl.uint64)
  return lo | (hi << 32)


@triton.jit
def _wait_sdma_acquire(dev_comm, source, expected):
  slot = cco.Sdma.signal_slot(dev_comm, source, 0)
  pointer = slot.to(tl.pointer_type(tl.uint64), bitcast=True)
  while tl.atomic_add(pointer, 0, sem="acquire", scope="sys") < expected:
    pass


@triton.jit
def _sdma_ring_kernel(
    packet,
    source_ptr,
    output_ptr,
    count: tl.constexpr,
    epoch: tl.constexpr,
    packet_words: tl.constexpr,
    recv_offset: tl.constexpr,
):
  dev_comm = _packet_u64(packet, 0)
  window = _packet_u64(packet, 2)
  rank = cco.DevComm.rank(dev_comm)
  world = cco.DevComm.world_size(dev_comm)
  peer = (rank + 1) % world
  source = (rank + world - 1) % world
  nbytes: tl.constexpr = count * 4
  dst = cco.Window.lsa_ptr(
      window, peer, recv_offset + rank * nbytes
  )
  cco.Sdma.put_ptr(
      dev_comm,
      peer,
      dst,
      source_ptr.to(tl.uint64, bitcast=True),
      nbytes,
      0,
      coop=cco.CoopScope.BLOCK,
      remote_signal=True,
  )
  cco.Sdma.quiet_queue(dev_comm, peer, 0)
  cco.Sdma.wait_signal(dev_comm, source, 0, epoch)
  recv = cco.Window.lsa_ptr(
      window, rank, recv_offset + source * nbytes
  ).to(tl.pointer_type(tl.uint32), bitcast=True)
  offsets = tl.arange(0, triton.next_power_of_2(count))
  mask = offsets < count
  tl.store(
      output_ptr + offsets,
      tl.load(recv + offsets, mask=mask, volatile=True),
      mask=mask,
  )


def _sdma_ring_local(packet, source, params):
  epoch, count = params
  if source.dtype != jnp.uint32 or source.shape[1] != count:
    raise ValueError(f"SDMA smoke needs uint32[:, {count}], got {source.dtype}{source.shape}")
  return jt.triton_call(
      packet,
      source,
      kernel=_sdma_ring_kernel,
      count=count,
      epoch=epoch,
      packet_words=_PACKET_WORDS,
      recv_offset=_SMOKE_RECV_OFFSET,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=1,
      grid=(1,),
      out_type=jax.ShapeDtypeStruct(source.shape, source.dtype),
  )


_sdma_ring = partitioned(
    _sdma_ring_local,
    (("device", "word"), ("device", "element")),
    (("device", "element"),),
    replicated=("word", "element"),
)


def sdma_ring(packet, source, epoch: int):
  """Sends each row to the next rank and returns the previous rank's row."""
  if source.ndim != 2 or source.shape[0] != packet.shape[0]:
    raise ValueError(f"source must be [devices, elements], got {source.shape}")
  return _sdma_ring(packet, source, (int(epoch), source.shape[1]))


@gluon.jit
def _gluon_packet_u64(packet, word: gl.constexpr):
  lo = gl.load(packet + word).to(gl.uint64)
  hi = gl.load(packet + word + 1).to(gl.uint64)
  return lo | (hi << 32)


@gluon.jit
def _gluon_wait_sdma_acquire(dev_comm, source, expected):
  slot = gluon_cco.Sdma.signal_slot(dev_comm, source, 0)
  pointer = slot.to(gl.pointer_type(gl.uint64), bitcast=True)
  while gl.atomic_add(pointer, 0, sem="acquire", scope="sys") < expected:
    pass


@gluon.jit
def _gluon_sdma_ring_kernel(
    packet,
    source_ptr,
    output_ptr,
    COUNT: gl.constexpr,
    BLOCK: gl.constexpr,
    EPOCH: gl.constexpr,
    RECV_OFFSET: gl.constexpr,
    COOP: gl.constexpr,
    SIGNAL_PER_COPY: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
  dev_comm = _gluon_packet_u64(packet, 0)
  window = _gluon_packet_u64(packet, 2)
  rank = gluon_cco.DevComm.rank(dev_comm)
  world = gluon_cco.DevComm.world_size(dev_comm)
  peer = (rank + 1) % world
  source = (rank + world - 1) % world
  nbytes = (source_ptr.to(gl.uint64, bitcast=True) -
            source_ptr.to(gl.uint64, bitcast=True)) + COUNT * 4
  dst = gluon_cco.Window.lsa_ptr(
      window, peer, RECV_OFFSET + rank * nbytes
  )
  gluon_cco.Sdma.put_ptr(
      dev_comm,
      peer,
      dst,
      source_ptr.to(gl.uint64, bitcast=True),
      nbytes,
      0,
      coop=COOP,
      remote_signal=True,
      signal_per_copy=SIGNAL_PER_COPY,
  )
  gluon_cco.Sdma.quiet_queue(dev_comm, peer, 0)
  _gluon_wait_sdma_acquire(dev_comm, source, EPOCH)
  recv = gluon_cco.Window.lsa_ptr(
      window, rank, RECV_OFFSET + source * nbytes
  ).to(gl.pointer_type(gl.uint32), bitcast=True)
  layout: gl.constexpr = gl.BlockedLayout(
      [1], [64], [NUM_WARPS], [0]
  )
  offsets = gl.arange(0, BLOCK, layout)
  mask = offsets < COUNT
  gl.store(
      output_ptr + offsets,
      gl.load(recv + offsets, mask=mask, other=0),
      mask=mask,
  )


def _gluon_sdma_ring_local(packet, source, params):
  epoch, count, coop, signal_per_copy, num_warps = params
  if source.dtype != jnp.uint32 or source.shape[1] != count:
    raise ValueError(
        f"Gluon SDMA smoke needs uint32[:, {count}], got "
        f"{source.dtype}{source.shape}"
    )
  return jt.triton_call(
      packet,
      source,
      kernel=_gluon_sdma_ring_kernel,
      COUNT=count,
      BLOCK=triton.next_power_of_2(count),
      EPOCH=epoch,
      RECV_OFFSET=_SMOKE_RECV_OFFSET,
      COOP=coop,
      SIGNAL_PER_COPY=signal_per_copy,
      NUM_WARPS=num_warps,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=num_warps,
      grid=(1,),
      out_type=jax.ShapeDtypeStruct(source.shape, source.dtype),
  )


_gluon_sdma_ring = partitioned(
    _gluon_sdma_ring_local,
    (("device", "word"), ("device", "element")),
    (("device", "element"),),
    replicated=("word", "element"),
)


def gluon_sdma_ring(
    packet,
    source,
    epoch: int,
    *,
    coop: int = gluon_cco.CoopScope.BLOCK,
    signal_per_copy: bool = False,
    num_warps: int = 1,
):
  """Runs the CCO SDMA ring entirely from one Gluon kernel per rank."""
  if source.ndim != 2 or source.shape[0] != packet.shape[0]:
    raise ValueError(f"source must be [devices, elements], got {source.shape}")
  return _gluon_sdma_ring(
      packet,
      source,
      (
          int(epoch),
          source.shape[1],
          int(coop),
          bool(signal_per_copy),
          int(num_warps),
      ),
  )


@gluon.jit
def _gluon_signal_count_kernel(
    packet, output, PACKET_WORDS: gl.constexpr
):
  row = gl.program_id(0)
  packet += row * PACKET_WORDS
  dev_comm = _gluon_packet_u64(packet, 0)
  rank = gluon_cco.DevComm.rank(dev_comm)
  world = gluon_cco.DevComm.world_size(dev_comm)
  source = (rank + world - 1) % world
  slot = gluon_cco.Sdma.signal_slot(dev_comm, source, 0)
  pointer = slot.to(gl.pointer_type(gl.uint64), bitcast=True)
  count = gl.atomic_add(pointer, 0, sem="acquire", scope="sys")
  gl.store(output + row, count.to(gl.uint32))


def _gluon_signal_count_local(packet, params):
  del params
  rows = packet.shape[0]
  return jt.triton_call(
      packet,
      kernel=_gluon_signal_count_kernel,
      PACKET_WORDS=_PACKET_WORDS,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=1,
      grid=(rows,),
      out_type=jax.ShapeDtypeStruct((rows,), jnp.uint32),
  )


_gluon_signal_count = partitioned(
    _gluon_signal_count_local,
    (("device", "word"),),
    (("device",),),
    replicated=("word",),
)


def gluon_signal_count(packet):
  """Returns the previous rank's SDMA queue-0 signal count."""
  return _gluon_signal_count(packet, ())


@gluon.jit
def _dw_partial_kernel(
    x_ptr,
    dy_ptr,
    output_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
  """`output = x.T @ dy`, with row-major `[K,M]` and `[K,N]` inputs."""
  _V9(
      x_ptr,
      dy_ptr,
      output_ptr,
      M,
      N,
      K,
      1,
      M,
      N,
      1,
      N,
      1,
      BLOCK_M,
      BLOCK_N,
      BLOCK_K,
      GRID_MN,
      NUM_XCDS,
      GROUP_SIZE_M,
      B_ROW_MAJOR_KN=True,
      A_COLUMN_MAJOR_MK=True,
  )


@gluon.jit
def _dw_pretransposed_kernel(
    x_t_ptr,
    dy_t_ptr,
    output_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
  _V9(
      x_t_ptr,
      dy_t_ptr,
      output_ptr,
      M,
      N,
      K,
      K,
      1,
      1,
      K,
      N,
      1,
      BLOCK_M,
      BLOCK_N,
      BLOCK_K,
      GRID_MN,
      NUM_XCDS,
      GROUP_SIZE_M,
  )


def _dw_partial_pretransposed(x, dy):
  x_t = x.T
  dy_t = dy.T
  return jt.triton_call(
      x_t,
      dy_t,
      kernel=_dw_pretransposed_kernel,
      M=_DW_M,
      N=_DW_N,
      K=_DW_K_LOCAL,
      BLOCK_M=256,
      BLOCK_N=256,
      BLOCK_K=64,
      GRID_MN=(_DW_M // 256) * (_DW_N // 256),
      NUM_XCDS=8,
      GROUP_SIZE_M=4,
      num_warps=4,
      backend_options={"schedule_hint": "mfma-schedule"},
      grid=((_DW_M // 256) * (_DW_N // 256),),
      out_type=jax.ShapeDtypeStruct((_DW_M, _DW_N), x.dtype),
  )


@gluon.jit
def _dw_x_pretransposed_kernel(
    x_t_ptr,
    dy_ptr,
    output_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
  _V9(
      x_t_ptr,
      dy_ptr,
      output_ptr,
      M,
      N,
      K,
      K,
      1,
      N,
      1,
      N,
      1,
      BLOCK_M,
      BLOCK_N,
      BLOCK_K,
      GRID_MN,
      NUM_XCDS,
      GROUP_SIZE_M,
      B_ROW_MAJOR_KN=True,
  )


def _dw_partial_x_pretransposed(x, dy):
  grid = (_DW_M // 256) * (_DW_N // 256)
  return jt.triton_call(
      x.T,
      dy,
      kernel=_dw_x_pretransposed_kernel,
      M=_DW_M,
      N=_DW_N,
      K=_DW_K_LOCAL,
      BLOCK_M=256,
      BLOCK_N=256,
      BLOCK_K=64,
      GRID_MN=grid,
      NUM_XCDS=8,
      GROUP_SIZE_M=4,
      num_warps=4,
      backend_options={"schedule_hint": "mfma-schedule"},
      grid=(grid,),
      out_type=jax.ShapeDtypeStruct((_DW_M, _DW_N), x.dtype),
  )


@gluon.jit
def _dw_direct_kernel(
    x_ptr,
    dy_ptr,
    output_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
  pid = gl.program_id(0)
  num_n: gl.constexpr = N // BLOCK_N
  pid_m = pid // num_n
  pid_n = pid % num_n
  load_a: gl.constexpr = gl.BlockedLayout(
      [8, 2], [8, 8], [2, 2], [0, 1]
  )
  load_b: gl.constexpr = gl.BlockedLayout(
      [2, 8], [8, 8], [2, 2], [1, 0]
  )
  mfma: gl.constexpr = gl.amd.AMDMFMALayout(
      version=4,
      instr_shape=[16, 16, 32],
      transposed=True,
      warps_per_cta=[2, 2],
  )
  dot_a: gl.constexpr = gl.DotOperandLayout(
      operand_index=0, parent=mfma, k_width=8
  )
  dot_b: gl.constexpr = gl.DotOperandLayout(
      operand_index=1, parent=mfma, k_width=8
  )
  offs_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, load_a))
  offs_ka = gl.arange(0, BLOCK_K, gl.SliceLayout(0, load_a))
  offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, load_b))
  offs_kb = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_b))
  x_base = x_ptr + pid_m * BLOCK_M
  dy_base = dy_ptr + pid_n * BLOCK_N
  x_offsets = offs_ka[None, :] * M + offs_m[:, None]
  dy_offsets = offs_kb[:, None] * N + offs_n[None, :]
  acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
  for _ in range(0, K, BLOCK_K):
    a = gl.load(x_base + x_offsets)
    b = gl.load(dy_base + dy_offsets)
    acc = gl.amd.cdna3.mfma(
        gl.convert_layout(a, dot_a),
        gl.convert_layout(b, dot_b),
        acc,
        cd_regclass="a",
    )
    x_base += BLOCK_K * M
    dy_base += BLOCK_K * N
  result = gl.convert_layout(acc.to(gl.bfloat16), mfma)
  out_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
  out_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
  output_base = output_ptr + pid_m * BLOCK_M * N + pid_n * BLOCK_N
  gl.store(output_base + out_m[:, None] * N + out_n[None, :], result)


def _dw_partial_direct(x, dy):
  block_m = block_n = 128
  grid = (_DW_M // block_m) * (_DW_N // block_n)
  return jt.triton_call(
      x,
      dy,
      kernel=_dw_direct_kernel,
      M=_DW_M,
      N=_DW_N,
      K=_DW_K_LOCAL,
      BLOCK_M=block_m,
      BLOCK_N=block_n,
      BLOCK_K=32,
      num_warps=4,
      backend_options={"schedule_hint": "mfma-schedule"},
      grid=(grid,),
      out_type=jax.ShapeDtypeStruct((_DW_M, _DW_N), x.dtype),
  )


@gluon.jit
def _dw_partial_inter_kernel(
    x_ptr,
    dy_ptr,
    output_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
  _INTER_WAVE(
      x_ptr,
      dy_ptr,
      output_ptr,
      M,
      N,
      K,
      1,
      M,
      N,
      1,
      N,
      1,
      BLOCK_M,
      BLOCK_N,
      BLOCK_K,
      2,
      4,
      GRID_MN,
      NUM_XCDS,
      GROUP_SIZE_M,
      B_ROW_MAJOR_KN=True,
      A_COLUMN_MAJOR_MK=True,
  )


@gluon.jit
def _dw_partial_register_kernel(
    x_ptr,
    dy_ptr,
    output_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
  _REGISTER_PIPELINE(
      x_ptr,
      dy_ptr,
      output_ptr,
      M,
      N,
      K,
      1,
      M,
      N,
      1,
      N,
      1,
      BLOCK_M,
      BLOCK_N,
      BLOCK_K,
      2,
      4,
      GRID_MN,
      NUM_XCDS,
      GROUP_SIZE_M,
      B_ROW_MAJOR_KN=True,
      A_COLUMN_MAJOR_MK=True,
  )


@gluon.jit
def _dw_persistent_kernel(
    x_ptr,
    dy_ptr,
    output_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    WORKERS: gl.constexpr,
):
  tile = gl.program_id(0)
  while tile < GRID_MN:
    _REGISTER_PIPELINE(
        x_ptr,
        dy_ptr,
        output_ptr,
        M,
        N,
        K,
        1,
        M,
        N,
        1,
        N,
        1,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        2,
        4,
        GRID_MN,
        NUM_XCDS,
        GROUP_SIZE_M,
        B_ROW_MAJOR_KN=True,
        A_COLUMN_MAJOR_MK=True,
        TILE_ID=tile,
    )
    tile += WORKERS


def _dw_partial_persistent(x, dy, workers: int):
  if x.shape != (_DW_K_LOCAL, _DW_M) or dy.shape != (_DW_K_LOCAL, _DW_N):
    raise ValueError(f"unsupported local dW operands {x.shape} and {dy.shape}")
  if workers <= 0 or workers > 256:
    raise ValueError(f"persistent workers must be in [1, 256], got {workers}")
  return jt.triton_call(
      x,
      dy,
      kernel=_dw_persistent_kernel,
      M=_DW_M,
      N=_DW_N,
      K=_DW_K_LOCAL,
      **_DW_GEMM,
      WORKERS=workers,
      num_warps=8,
      backend_options={"llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),)},
      grid=(workers,),
      out_type=jax.ShapeDtypeStruct((_DW_M, _DW_N), x.dtype),
  )


@gluon.jit
def _dw_persistent_sdma_kernel(
    x_ptr,
    dy_ptr,
    packet,
    output_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    WORKERS: gl.constexpr,
    MOVERS: gl.constexpr,
    DONE_OFFSET: gl.constexpr,
    EPOCH_OFFSET: gl.constexpr,
    TILES_PER_BAND: gl.constexpr,
    M_TILES_PER_BAND: gl.constexpr,
    BAND_ELEMENTS: gl.constexpr,
    BAND_BYTES: gl.constexpr,
):
  program = gl.program_id(0)
  local_ptr = _gluon_packet_u64(packet, 4)
  done = (local_ptr + DONE_OFFSET).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  epochs = (local_ptr + EPOCH_OFFSET).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  if program < WORKERS:
    tile = program
    while tile < GRID_MN:
      _REGISTER_PIPELINE(
          x_ptr,
          dy_ptr,
          output_ptr,
          M,
          N,
          K,
          1,
          M,
          N,
          1,
          N,
          1,
          BLOCK_M,
          BLOCK_N,
          BLOCK_K,
          2,
          4,
          GRID_MN,
          NUM_XCDS,
          GROUP_SIZE_M,
          B_ROW_MAJOR_KN=True,
          A_COLUMN_MAJOR_MK=True,
          TILE_ID=tile,
      )
      gl.barrier()
      pid_m, _ = _GET_PIDS(
          M,
          N,
          BLOCK_M,
          BLOCK_N,
          GRID_MN,
          NUM_XCDS,
          GROUP_SIZE_M,
          tile,
      )
      band = pid_m // M_TILES_PER_BAND
      gl.atomic_add(done + band, 1, sem="release", scope="sys")
      tile += WORKERS
  else:
    band = program - WORKERS
    if band < MOVERS:
      epoch = (
          gl.atomic_add(
              epochs + band, 1, sem="acq_rel", scope="sys"
          )
          + 1
      )
      expected = epoch * TILES_PER_BAND
      while gl.atomic_add(
          done + band, 0, sem="acquire", scope="sys"
      ) < expected:
        pass
      dev_comm = _gluon_packet_u64(packet, 0)
      window = _gluon_packet_u64(packet, 2)
      rank = gluon_cco.DevComm.rank(dev_comm)
      if band != rank:
        dst = gluon_cco.Window.lsa_ptr(
            window, band, rank * BAND_BYTES
        )
        src = (output_ptr + band * BAND_ELEMENTS).to(
            gl.uint64, bitcast=True
        )
        nbytes = src - src + BAND_BYTES
        gluon_cco.Sdma.put_ptr(
            dev_comm,
            band,
            dst,
            src,
            nbytes,
            0,
            coop=gluon_cco.CoopScope.BLOCK,
            remote_signal=True,
        )
        gluon_cco.Sdma.quiet_queue(dev_comm, band, 0)


def _dw_partial_persistent_sdma(x, dy, packet, workers: int = _PATHB_WORKERS):
  if workers + _PATHB_MOVERS > 256:
    raise ValueError(
        f"workers + movers must fit 256 CUs, got {workers} + "
        f"{_PATHB_MOVERS}"
    )
  return jt.triton_call(
      x,
      dy,
      packet,
      kernel=_dw_persistent_sdma_kernel,
      M=_DW_M,
      N=_DW_N,
      K=_DW_K_LOCAL,
      **_DW_GEMM,
      WORKERS=workers,
      MOVERS=_PATHB_MOVERS,
      DONE_OFFSET=_PATHB_DONE_OFFSET,
      EPOCH_OFFSET=_PATHB_EPOCH_OFFSET,
      TILES_PER_BAND=_PATHB_TILES_PER_BAND,
      M_TILES_PER_BAND=_DW_ROWS_PER_RANK // _DW_GEMM["BLOCK_M"],
      BAND_ELEMENTS=_DW_BAND_ELEMENTS,
      BAND_BYTES=_DW_BAND_BYTES,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=8,
      backend_options={"llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),)},
      grid=(workers + _PATHB_MOVERS,),
      out_type=jax.ShapeDtypeStruct((_DW_M, _DW_N), x.dtype),
  )


@gluon.jit
def _dw_reduce_role(
    packet,
    staging,
    output_ptr,
    role,
    roles: gl.constexpr,
    world: gl.constexpr,
    done_offset: gl.constexpr,
    reducer_epoch_offset: gl.constexpr,
    tiles_per_band: gl.constexpr,
    band_elements: gl.constexpr,
    band_bytes: gl.constexpr,
    reduce_block: gl.constexpr,
):
  dev_comm = _gluon_packet_u64(packet, 0)
  window = _gluon_packet_u64(packet, 2)
  local_ptr = _gluon_packet_u64(packet, 4)
  rank = gluon_cco.DevComm.rank(dev_comm)
  reducer_epochs = (local_ptr + reducer_epoch_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  epoch = (
      gl.atomic_add(
          reducer_epochs + role, 1, sem="acq_rel", scope="sys"
      )
      + 1
  )
  expected = epoch * tiles_per_band
  done = (local_ptr + done_offset).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  while gl.atomic_add(
      done + rank, 0, sem="acquire", scope="sys"
  ) < expected:
    pass
  for source in range(0, world):
    if source != rank:
      _gluon_wait_sdma_acquire(dev_comm, source, epoch)

  remote_base = gluon_cco.Window.lsa_ptr(window, rank, 0)
  own_base = staging + rank * band_elements
  layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
  tile = role
  while tile * reduce_block < band_elements:
    offsets = tile * reduce_block + gl.arange(
        0, reduce_block, layout
    )
    mask = offsets < band_elements
    acc = gl.load(
        own_base + offsets, mask=mask, other=0.0
    ).to(gl.float32)
    source = 0
    while source < world:
      if source != rank:
        source_ptr = (
            remote_base + source * band_bytes
        ).to(gl.pointer_type(gl.bfloat16), bitcast=True)
        acc += gl.load(
            source_ptr + offsets, mask=mask, other=0.0
        ).to(gl.float32)
      source += 1
    gl.store(output_ptr + offsets, acc.to(gl.bfloat16), mask=mask)
    tile += roles


@gluon.jit
def _dw_persistent_full_kernel(
    x_ptr,
    dy_ptr,
    packet,
    output_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    WORLD: gl.constexpr,
    WORKERS: gl.constexpr,
    MOVERS: gl.constexpr,
    REDUCERS: gl.constexpr,
    STAGING_OFFSET: gl.constexpr,
    DONE_OFFSET: gl.constexpr,
    MOVER_EPOCH_OFFSET: gl.constexpr,
    REDUCER_EPOCH_OFFSET: gl.constexpr,
    TILES_PER_BAND: gl.constexpr,
    M_TILES_PER_BAND: gl.constexpr,
    BAND_ELEMENTS: gl.constexpr,
    BAND_BYTES: gl.constexpr,
    REDUCE_BLOCK: gl.constexpr,
    ROLE_SWITCH: gl.constexpr,
):
  program = gl.program_id(0)
  dev_comm = _gluon_packet_u64(packet, 0)
  window = _gluon_packet_u64(packet, 2)
  local_ptr = _gluon_packet_u64(packet, 4)
  rank = gluon_cco.DevComm.rank(dev_comm)
  staging = (local_ptr + STAGING_OFFSET).to(
      gl.pointer_type(gl.bfloat16), bitcast=True
  )
  done = (local_ptr + DONE_OFFSET).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  mover_epochs = (local_ptr + MOVER_EPOCH_OFFSET).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )
  reducer_epochs = (local_ptr + REDUCER_EPOCH_OFFSET).to(
      gl.pointer_type(gl.uint32), bitcast=True
  )

  if program < WORKERS:
    tile = program
    while tile < GRID_MN:
      _REGISTER_PIPELINE(
          x_ptr,
          dy_ptr,
          staging,
          M,
          N,
          K,
          1,
          M,
          N,
          1,
          N,
          1,
          BLOCK_M,
          BLOCK_N,
          BLOCK_K,
          2,
          4,
          GRID_MN,
          NUM_XCDS,
          GROUP_SIZE_M,
          B_ROW_MAJOR_KN=True,
          A_COLUMN_MAJOR_MK=True,
          TILE_ID=tile,
      )
      gl.barrier()
      pid_m, _ = _GET_PIDS(
          M,
          N,
          BLOCK_M,
          BLOCK_N,
          GRID_MN,
          NUM_XCDS,
          GROUP_SIZE_M,
          tile,
      )
      band = pid_m // M_TILES_PER_BAND
      gl.atomic_add(done + band, 1, sem="release", scope="sys")
      tile += WORKERS
  elif program < WORKERS + MOVERS:
    band = program - WORKERS
    epoch = (
        gl.atomic_add(
            mover_epochs + band, 1, sem="acq_rel", scope="sys"
        )
        + 1
    )
    expected = epoch * TILES_PER_BAND
    while gl.atomic_add(
        done + band, 0, sem="acquire", scope="sys"
    ) < expected:
      pass
    if band != rank:
      dst = gluon_cco.Window.lsa_ptr(
          window, band, rank * BAND_BYTES
      )
      src = (staging + band * BAND_ELEMENTS).to(
          gl.uint64, bitcast=True
      )
      nbytes = src - src + BAND_BYTES
      gluon_cco.Sdma.put_ptr(
          dev_comm,
          band,
          dst,
          src,
          nbytes,
          0,
          coop=gluon_cco.CoopScope.BLOCK,
          remote_signal=True,
      )
      gluon_cco.Sdma.quiet_queue(dev_comm, band, 0)
  else:
    reducer = program - WORKERS - MOVERS
    if reducer < REDUCERS and not ROLE_SWITCH:
      epoch = (
          gl.atomic_add(
              reducer_epochs + reducer,
              1,
              sem="acq_rel",
              scope="sys",
          )
          + 1
      )
      expected = epoch * TILES_PER_BAND
      while gl.atomic_add(
          done + rank, 0, sem="acquire", scope="sys"
      ) < expected:
        pass
      for source in range(0, WORLD):
        if source != rank:
          _gluon_wait_sdma_acquire(dev_comm, source, epoch)

      remote_base = gluon_cco.Window.lsa_ptr(window, rank, 0)
      own_base = staging + rank * BAND_ELEMENTS
      layout: gl.constexpr = gl.BlockedLayout(
          [1], [64], [8], [0]
      )
      tile = reducer
      while tile * REDUCE_BLOCK < BAND_ELEMENTS:
        offsets = (
            tile * REDUCE_BLOCK
            + gl.arange(0, REDUCE_BLOCK, layout)
        )
        mask = offsets < BAND_ELEMENTS
        acc = gl.load(
            own_base + offsets, mask=mask, other=0.0
        ).to(gl.float32)
        for source in range(0, WORLD):
          if source != rank:
            source_ptr = (
                remote_base + source * BAND_BYTES
            ).to(gl.pointer_type(gl.bfloat16), bitcast=True)
            acc += gl.load(
                source_ptr + offsets, mask=mask, other=0.0
            ).to(gl.float32)
        gl.store(
            output_ptr + offsets, acc.to(gl.bfloat16), mask=mask
        )
        tile += REDUCERS

  if ROLE_SWITCH and program >= WORKERS:
    _dw_reduce_role(
        packet,
        staging,
        output_ptr,
        program - WORKERS,
        MOVERS + REDUCERS,
        WORLD,
        DONE_OFFSET,
        REDUCER_EPOCH_OFFSET,
        TILES_PER_BAND,
        BAND_ELEMENTS,
        BAND_BYTES,
        REDUCE_BLOCK,
    )


def _dw_reduce_scatter_local_one_launch(
    x,
    dy,
    packet,
    workers,
    reducers,
    reduce_block,
    role_switch,
):
  if workers + _PATHB_FULL_MOVERS + reducers != 256:
    raise ValueError(
        "one-launch workers + movers + reducers must equal 256, got "
        f"{workers} + {_PATHB_FULL_MOVERS} + {reducers}"
    )
  return jt.triton_call(
      x,
      dy,
      packet,
      kernel=_dw_persistent_full_kernel,
      M=_DW_M,
      N=_DW_N,
      K=_DW_K_LOCAL,
      **_DW_GEMM,
      WORLD=_WORLD,
      WORKERS=workers,
      MOVERS=_PATHB_FULL_MOVERS,
      REDUCERS=reducers,
      STAGING_OFFSET=_PATHB_FULL_STAGING_OFFSET,
      DONE_OFFSET=_PATHB_FULL_DONE_OFFSET,
      MOVER_EPOCH_OFFSET=_PATHB_FULL_MOVER_EPOCH_OFFSET,
      REDUCER_EPOCH_OFFSET=_PATHB_FULL_REDUCER_EPOCH_OFFSET,
      TILES_PER_BAND=_PATHB_TILES_PER_BAND,
      M_TILES_PER_BAND=_DW_ROWS_PER_RANK // _DW_GEMM["BLOCK_M"],
      BAND_ELEMENTS=_DW_BAND_ELEMENTS,
      BAND_BYTES=_DW_BAND_BYTES,
      REDUCE_BLOCK=reduce_block,
      ROLE_SWITCH=role_switch,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=8,
      backend_options={"llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),)},
      grid=(
          workers + _PATHB_FULL_MOVERS + reducers,
      ),
      out_type=jax.ShapeDtypeStruct(
          (_DW_ROWS_PER_RANK, _DW_N), x.dtype
      ),
  )


def _dw_partial(x, dy):
  if x.shape != (_DW_K_LOCAL, _DW_M) or dy.shape != (_DW_K_LOCAL, _DW_N):
    raise ValueError(f"unsupported local dW operands {x.shape} and {dy.shape}")
  return jt.triton_call(
      x,
      dy,
      kernel=_dw_partial_register_kernel,
      M=_DW_M,
      N=_DW_N,
      K=_DW_K_LOCAL,
      **_DW_GEMM,
      num_warps=8,
      backend_options={"llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),)},
      grid=(_DW_GEMM["GRID_MN"],),
      out_type=jax.ShapeDtypeStruct((_DW_M, _DW_N), x.dtype),
  )


@triton.jit
def _dw_prepare_kernel(
    packet,
    epoch_out,
    world: tl.constexpr,
    counter_offset: tl.constexpr,
    epoch_offset: tl.constexpr,
):
  local_ptr = _packet_u64(packet, 4)
  counters = (local_ptr + counter_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  offsets = tl.arange(0, world)
  tl.store(counters + offsets, 0)
  epoch_ptr = (local_ptr + epoch_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  epoch = tl.atomic_add(epoch_ptr, 1, sem="acq_rel", scope="sys") + 1
  tl.store(epoch_out, epoch)


@triton.jit
def _dw_stage_kernel(
    packet,
    partial,
    staged_out,
    elements: tl.constexpr,
    staging_offset: tl.constexpr,
    block: tl.constexpr,
):
  pid = tl.program_id(0)
  offsets = pid * block + tl.arange(0, block)
  mask = offsets < elements
  local_ptr = _packet_u64(packet, 4)
  staging = (local_ptr + staging_offset).to(
      tl.pointer_type(tl.bfloat16), bitcast=True
  )
  tl.store(staging + offsets, tl.load(partial + offsets, mask=mask), mask=mask)
  if pid == 0:
    tl.store(staged_out, 1)


@triton.jit
def _dw_scatter_kernel(
    packet,
    partial,
    epoch_out,
    world: tl.constexpr,
    band_bytes: tl.constexpr,
    epoch_offset: tl.constexpr,
):
  dev_comm = _packet_u64(packet, 0)
  window = _packet_u64(packet, 2)
  local_ptr = _packet_u64(packet, 4)
  rank = tl.load(packet + 6).to(tl.int32)
  epoch_ptr = (local_ptr + epoch_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  epoch = tl.atomic_add(epoch_ptr, 1, sem="acq_rel", scope="sys") + 1
  partial_base = partial.to(tl.uint64, bitcast=True)
  for peer in tl.static_range(0, world):
    if peer != rank:
      dst = cco.Window.lsa_ptr(window, peer, rank * band_bytes)
      src = partial_base + peer * band_bytes
      cco.Sdma.put_ptr(
          dev_comm,
          peer,
          dst,
          src,
          band_bytes,
          0,
          coop=cco.CoopScope.BLOCK,
          remote_signal=True,
      )
  for peer in tl.static_range(0, world):
    if peer != rank:
      cco.Sdma.quiet_queue(dev_comm, peer, 0)
  tl.store(epoch_out, epoch)


@triton.jit
def _dw_wait_kernel(
    packet,
    epoch_ptr,
    ready_out,
    world: tl.constexpr,
):
  dev_comm = _packet_u64(packet, 0)
  rank = tl.load(packet + 6).to(tl.int32)
  epoch = tl.load(epoch_ptr).to(tl.uint64)
  for source in tl.static_range(0, world):
    if source != rank:
      _wait_sdma_acquire(dev_comm, source, epoch)
  tl.store(ready_out, epoch.to(tl.uint32))


@triton.jit
def _dw_pathb_wait_kernel(
    packet,
    partial,
    ready_out,
    world: tl.constexpr,
    epoch_offset: tl.constexpr,
):
  dev_comm = _packet_u64(packet, 0)
  local_ptr = _packet_u64(packet, 4)
  rank = tl.load(packet + 6).to(tl.int32)
  epochs = (local_ptr + epoch_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  epoch = tl.load(epochs + rank).to(tl.uint64)
  for source in tl.static_range(0, world):
    if source != rank:
      _wait_sdma_acquire(dev_comm, source, epoch)
  tl.store(ready_out, epoch.to(tl.uint32))


@triton.jit
def _dw_reduce_kernel(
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
  dev_comm = _packet_u64(packet, 0)
  rank = tl.load(packet + 6).to(tl.int32)
  window = _packet_u64(packet, 2)
  local_base = cco.Window.lsa_ptr(window, rank, 0)
  dependency = tl.load(ready).to(tl.uint64)
  for source in tl.static_range(0, world):
    if source != rank:
      _wait_sdma_acquire(dev_comm, source, dependency)
  tiles = tl.cdiv(band_elements, num_programs * block)
  for tile in tl.range(0, tiles):
    offsets = (tile * num_programs + pid) * block + tl.arange(0, block)
    mask = offsets < band_elements
    own_offsets = rank * band_elements + offsets
    acc = tl.load(partial + own_offsets, mask=mask, other=0.0).to(tl.float32)
    for source in tl.static_range(0, world):
      remote_base = local_base + source * band_bytes
      source_ptr = remote_base.to(tl.pointer_type(tl.bfloat16), bitcast=True)
      value = tl.load(source_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
      acc += tl.where(source == rank, 0.0, value)
    output_offset = offsets + (dependency - dependency).to(tl.int32)
    tl.store(output + output_offset, acc.to(tl.bfloat16), mask=mask)


def _dw_reduce_scatter_local(x, dy, packet):
  partial = _dw_partial(x, dy)
  epoch = jt.triton_call(
      packet,
      partial,
      kernel=_dw_scatter_kernel,
      world=_WORLD,
      band_bytes=_DW_BAND_BYTES,
      epoch_offset=_DW_EPOCH_OFFSET,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=1,
      grid=(1,),
      out_type=jax.ShapeDtypeStruct((1,), jnp.uint32),
  )
  ready = jt.triton_call(
      packet,
      epoch,
      kernel=_dw_wait_kernel,
      world=_WORLD,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=1,
      grid=(1,),
      out_type=jax.ShapeDtypeStruct((1,), jnp.uint32),
  )
  return jt.triton_call(
      packet,
      partial,
      ready,
      kernel=_dw_reduce_kernel,
      world=_WORLD,
      band_elements=_DW_BAND_ELEMENTS,
      band_bytes=_DW_BAND_BYTES,
      block=_DW_BLOCK,
      num_programs=_DW_REDUCE_GRID,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(_DW_REDUCE_GRID,),
      out_type=jax.ShapeDtypeStruct((_DW_ROWS_PER_RANK, _DW_N), x.dtype),
  )


def _dw_reduce_scatter_local_pathb(x, dy, packet):
  partial = _dw_partial_persistent_sdma(x, dy, packet)
  ready = jt.triton_call(
      packet,
      partial,
      kernel=_dw_pathb_wait_kernel,
      world=_WORLD,
      epoch_offset=_PATHB_EPOCH_OFFSET,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=1,
      grid=(1,),
      out_type=jax.ShapeDtypeStruct((1,), jnp.uint32),
  )
  return jt.triton_call(
      packet,
      partial,
      ready,
      kernel=_dw_reduce_kernel,
      world=_WORLD,
      band_elements=_DW_BAND_ELEMENTS,
      band_bytes=_DW_BAND_BYTES,
      block=_DW_BLOCK,
      num_programs=_DW_REDUCE_GRID,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=4,
      grid=(_DW_REDUCE_GRID,),
      out_type=jax.ShapeDtypeStruct(
          (_DW_ROWS_PER_RANK, _DW_N), x.dtype
      ),
  )


@functools.partial(custom_partitioning, static_argnums=(3,))
def _dw_reduce_scatter(x, dy, packet, params):
  del params
  marker = packet[0, 0].astype(x.dtype) * jnp.asarray(0, x.dtype)
  return (x.T @ dy + marker).astype(x.dtype)


def _dw_partition(params, mesh, arg_shapes, result_shapes):
  del params, result_shapes
  x, dy, packet = arg_shapes
  x_spec = tuple(x.sharding.spec) + (None,) * (x.ndim - len(x.sharding.spec))
  dy_spec = tuple(dy.sharding.spec) + (None,) * (dy.ndim - len(dy.sharding.spec))
  if x_spec[0] is None or x_spec[0] != dy_spec[0]:
    raise ValueError(
        f"mori_gluon dW needs matching row shardings, got {x.sharding} and {dy.sharding}"
    )
  out_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(x_spec[0], None)
  )

  def lowered(local_x, local_dy, local_packet):
    return _dw_reduce_scatter_local(local_x, local_dy, local_packet)

  return (
      mesh,
      lowered,
      out_sharding,
      (x.sharding, dy.sharding, packet.sharding),
  )


def _dw_infer(params, mesh, arg_shapes, result_shapes):
  del params, result_shapes
  x = arg_shapes[0]
  x_spec = tuple(x.sharding.spec) + (None,) * (x.ndim - len(x.sharding.spec))
  return jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(x_spec[0], None)
  )


_dw_reduce_scatter.def_partition(
    _dw_partition,
    infer_sharding_from_operands=_dw_infer,
    sharding_rule=(
        "(device local_rows) input_feature, "
        "(device local_rows) output_feature, device word -> "
        "(device local_feature) output_feature"
    ),
    reduction_factors=("local_rows",),
    need_replication_factors=("input_feature", "word"),
    local_rows=_DW_K_LOCAL,
    local_feature=_DW_ROWS_PER_RANK,
)


def dw_reduce_scatter(x, dy, packet):
  """Returns the K-sharded sum of eight local gate-weight gradients."""
  if x.shape != (_DW_K_LOCAL * _WORLD, _DW_M):
    raise ValueError(f"unsupported global x shape {x.shape}")
  if dy.shape != (_DW_K_LOCAL * _WORLD, _DW_N):
    raise ValueError(f"unsupported global dy shape {dy.shape}")
  return _dw_reduce_scatter(x, dy, packet, ())


@functools.partial(custom_partitioning, static_argnums=(3,))
def _dw_reduce_scatter_pathb(x, dy, packet, params):
  del params
  marker = packet[0, 0].astype(x.dtype) * jnp.asarray(0, x.dtype)
  return (x.T @ dy + marker).astype(x.dtype)


def _dw_partition_pathb(params, mesh, arg_shapes, result_shapes):
  del params, result_shapes
  x, dy, packet = arg_shapes
  x_spec = tuple(x.sharding.spec) + (None,) * (
      x.ndim - len(x.sharding.spec)
  )
  dy_spec = tuple(dy.sharding.spec) + (None,) * (
      dy.ndim - len(dy.sharding.spec)
  )
  if x_spec[0] is None or x_spec[0] != dy_spec[0]:
    raise ValueError(
        "Path B dW needs matching row shardings, got "
        f"{x.sharding} and {dy.sharding}"
    )
  out_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(x_spec[0], None)
  )

  def lowered(local_x, local_dy, local_packet):
    return _dw_reduce_scatter_local_pathb(
        local_x, local_dy, local_packet
    )

  return (
      mesh,
      lowered,
      out_sharding,
      (x.sharding, dy.sharding, packet.sharding),
  )


_dw_reduce_scatter_pathb.def_partition(
    _dw_partition_pathb,
    infer_sharding_from_operands=_dw_infer,
    sharding_rule=(
        "(device local_rows) input_feature, "
        "(device local_rows) output_feature, device word -> "
        "(device local_feature) output_feature"
    ),
    reduction_factors=("local_rows",),
    need_replication_factors=("input_feature", "word"),
    local_rows=_DW_K_LOCAL,
    local_feature=_DW_ROWS_PER_RANK,
)


def dw_reduce_scatter_pathb(x, dy, packet):
  """Path B persistent GEMM with in-kernel SDMA publication."""
  if x.shape != (_DW_K_LOCAL * _WORLD, _DW_M):
    raise ValueError(f"unsupported global x shape {x.shape}")
  if dy.shape != (_DW_K_LOCAL * _WORLD, _DW_N):
    raise ValueError(f"unsupported global dy shape {dy.shape}")
  return _dw_reduce_scatter_pathb(x, dy, packet, ())


@functools.partial(custom_partitioning, static_argnums=(3,))
def _dw_reduce_scatter_one_launch(x, dy, packet, params):
  del params
  marker = packet[0, 0].astype(x.dtype) * jnp.asarray(0, x.dtype)
  return (x.T @ dy + marker).astype(x.dtype)


def _dw_partition_one_launch(params, mesh, arg_shapes, result_shapes):
  workers, reducers, reduce_block, role_switch = params
  del result_shapes
  x, dy, packet = arg_shapes
  x_spec = tuple(x.sharding.spec) + (None,) * (
      x.ndim - len(x.sharding.spec)
  )
  dy_spec = tuple(dy.sharding.spec) + (None,) * (
      dy.ndim - len(dy.sharding.spec)
  )
  if x_spec[0] is None or x_spec[0] != dy_spec[0]:
    raise ValueError(
        "one-launch Path B dW needs matching row shardings, got "
        f"{x.sharding} and {dy.sharding}"
    )
  out_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(x_spec[0], None)
  )

  def lowered(local_x, local_dy, local_packet):
    return _dw_reduce_scatter_local_one_launch(
        local_x,
        local_dy,
        local_packet,
        workers,
        reducers,
        reduce_block,
        role_switch,
    )

  return (
      mesh,
      lowered,
      out_sharding,
      (x.sharding, dy.sharding, packet.sharding),
  )


_dw_reduce_scatter_one_launch.def_partition(
    _dw_partition_one_launch,
    infer_sharding_from_operands=_dw_infer,
    sharding_rule=(
        "(device local_rows) input_feature, "
        "(device local_rows) output_feature, device word -> "
        "(device local_feature) output_feature"
    ),
    reduction_factors=("local_rows",),
    need_replication_factors=("input_feature", "word"),
    local_rows=_DW_K_LOCAL,
    local_feature=_DW_ROWS_PER_RANK,
)


def dw_reduce_scatter_one_launch(
    x,
    dy,
    packet,
    *,
    workers: int = _PATHB_FULL_WORKERS,
    reducers: int = _PATHB_FULL_REDUCERS,
    reduce_block: int = _PATHB_FULL_REDUCE_BLOCK,
    role_switch: bool = False,
):
  """One persistent Gluon launch computes, moves and reduces dW."""
  if x.shape != (_DW_K_LOCAL * _WORLD, _DW_M):
    raise ValueError(f"unsupported global x shape {x.shape}")
  if dy.shape != (_DW_K_LOCAL * _WORLD, _DW_N):
    raise ValueError(f"unsupported global dy shape {dy.shape}")
  return _dw_reduce_scatter_one_launch(
      x,
      dy,
      packet,
      (
          int(workers),
          int(reducers),
          int(reduce_block),
          bool(role_switch),
      ),
  )


def dw_reduce_scatter_role_switch(
    x,
    dy,
    packet,
    *,
    workers: int = 248,
    movers: int = _PATHB_FULL_MOVERS,
    reduce_block: int = 1024,
):
  """Switches movers and standby CTAs to reduction after communication."""
  if movers != _PATHB_FULL_MOVERS:
    raise ValueError(
        f"this kernel has {_PATHB_FULL_MOVERS} mover roles, got {movers}"
    )
  reducers = 256 - int(workers) - int(movers)
  return dw_reduce_scatter_one_launch(
      x,
      dy,
      packet,
      workers=workers,
      reducers=reducers,
      reduce_block=reduce_block,
      role_switch=True,
  )


@triton.jit
def _arena_samples_kernel(
    packet,
    output,
    world: tl.constexpr,
    band_bytes: tl.constexpr,
    epoch_offset: tl.constexpr,
):
  dev_comm = _packet_u64(packet, 0)
  window = _packet_u64(packet, 2)
  local_ptr = _packet_u64(packet, 4)
  rank = tl.load(packet + 6).to(tl.int32)
  epoch_ptr = (local_ptr + epoch_offset).to(
      tl.pointer_type(tl.uint32), bitcast=True
  )
  epoch = tl.load(epoch_ptr).to(tl.uint64)
  local_base = cco.Window.lsa_ptr(window, rank, 0)
  for source in tl.static_range(0, world):
    if source != rank:
      _wait_sdma_acquire(dev_comm, source, epoch)
    pointer = (local_base + source * band_bytes).to(
        tl.pointer_type(tl.bfloat16), bitcast=True
    )
    tl.store(output + source, tl.load(pointer, volatile=True))


def _arena_samples_local(packet, params):
  del params
  return jt.triton_call(
      packet,
      kernel=_arena_samples_kernel,
      world=_WORLD,
      band_bytes=_DW_BAND_BYTES,
      epoch_offset=_DW_EPOCH_OFFSET,
      extern_libs=_extern_libs(),
      has_side_effect=True,
      num_warps=1,
      grid=(1,),
      out_type=jax.ShapeDtypeStruct((1, _WORLD), jnp.bfloat16),
  )


_arena_samples = partitioned(
    _arena_samples_local,
    (("device", "word"),),
    (("device", "source"),),
    replicated=("word", "source"),
)


def arena_samples(packet):
  return _arena_samples(packet, ())
