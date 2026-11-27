"""The gfx950 intra-wave Gluon BF16 GEMM, with constant sizes and strides."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from jax_titan.ops.providers import _kernel_sources

_kernel = _kernel_sources.gluon_intra_gemm().v9_beyond_hotloop


@gluon.jit
def a16w16(a_ptr, b_ptr, c_ptr, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
           BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr,
           GRID_MN: gl.constexpr, NUM_XCDS: gl.constexpr, GROUP_SIZE_M: gl.constexpr):
  """c [M, N] = a [M, K] times b_t [N, K] transposed; all three row-major."""
  _kernel(a_ptr, b_ptr, c_ptr, M, N, K, K, 1, 1, K, N, 1, BLOCK_M, BLOCK_N,
          BLOCK_K, GRID_MN, NUM_XCDS, GROUP_SIZE_M)


@gluon.jit
def a16w16_split_k(
    a_ptr,
    b_ptr,
    partials_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    SPLIT_K: gl.constexpr,
):
  """Write one BF16 K-slice per grid-y program for a later reduction."""
  split_id = gl.program_id(axis=1)
  split_size: gl.constexpr = K // SPLIT_K
  _kernel(
      a_ptr + split_id * split_size,
      b_ptr + split_id * split_size,
      partials_ptr + split_id * M * N,
      M,
      N,
      split_size,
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


@gluon.jit
def a16w16_batched(
    a_ptr,
    b_ptr,
    c_ptr,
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
  """Run one pretransposed GEMM per grid-y batch program."""
  batch_id = gl.program_id(axis=1)
  _kernel(
      a_ptr + batch_id * M * K,
      b_ptr + batch_id * N * K,
      c_ptr + batch_id * M * N,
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


@gluon.jit
def a16w16_batched_split_k(
    a_ptr,
    b_ptr,
    partials_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    SPLIT_K: gl.constexpr,
):
  """Write one BF16 K-slice per grid-z batch and grid-y split program."""
  split_id = gl.program_id(axis=1)
  batch_id = gl.program_id(axis=2)
  split_size: gl.constexpr = K // SPLIT_K
  _kernel(
      a_ptr + batch_id * M * K + split_id * split_size,
      b_ptr + batch_id * N * K + split_id * split_size,
      partials_ptr + (batch_id * SPLIT_K + split_id) * M * N,
      M,
      N,
      split_size,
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
