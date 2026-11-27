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
def a16w16_kn(a_ptr, b_ptr, c_ptr, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
              BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr,
              GRID_MN: gl.constexpr, NUM_XCDS: gl.constexpr,
              GROUP_SIZE_M: gl.constexpr):
  """c [M, N] = a [M, K] times b [K, N]; all three row-major."""
  _kernel(a_ptr, b_ptr, c_ptr, M, N, K, K, 1, N, 1, N, 1, BLOCK_M, BLOCK_N,
          BLOCK_K, GRID_MN, NUM_XCDS, GROUP_SIZE_M, B_ROW_MAJOR_KN=True)
