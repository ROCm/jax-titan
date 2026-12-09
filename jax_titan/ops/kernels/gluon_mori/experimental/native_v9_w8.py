"""Standalone eight-wave specialization of the full-panel high-level v9."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax_triton as jt
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from jax_titan.ops.kernels.gluon_mori.experimental import native_v9_highlevel


M = 4096
N = 14336
K = 8192
BLOCK_M = native_v9_highlevel.BLOCK_M
BLOCK_N = native_v9_highlevel.BLOCK_N
BLOCK_K = native_v9_highlevel.BLOCK_K
NUM_WARPS = 8
NUM_XCDS = native_v9_highlevel.NUM_XCDS
GROUP_SIZE_M = 4
GRID_MN = (M // BLOCK_M) * (N // BLOCK_N)
WORKERS = 224
OUTPUT = jax.ShapeDtypeStruct((M, N), jnp.bfloat16)


@gluon.jit
def _flat_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    grid_mn: gl.constexpr,
    num_xcds: gl.constexpr,
    group_size_m: gl.constexpr,
):
  native_v9_highlevel.tile(
      a_ptr,
      b_ptr,
      c_ptr,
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
      eight_waves=True,
  )


@gluon.jit
def _persistent_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    grid_mn: gl.constexpr,
    num_xcds: gl.constexpr,
    group_size_m: gl.constexpr,
    workers: gl.constexpr,
):
  tile_id = gl.program_id(0)
  while tl.condition(tile_id < grid_mn, disable_licm=True):
    native_v9_highlevel.tile(
        a_ptr,
        b_ptr,
        c_ptr,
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
        eight_waves=True,
    )
    tile_id += workers


def local(a, b, workers: int = WORKERS):
  """Returns the standalone eight-wave full-panel v9 GEMM."""
  if a.shape != (K, M) or b.shape != (K, N):
    raise ValueError(f"unsupported operands {a.shape}, {b.shape}")
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("v9_w8 operands must be BF16")
  return jt.triton_call(
      a,
      b,
      kernel=_persistent_kernel,
      m=M,
      n=N,
      k=K,
      block_m=BLOCK_M,
      block_n=BLOCK_N,
      block_k=BLOCK_K,
      grid_mn=GRID_MN,
      num_xcds=NUM_XCDS,
      group_size_m=GROUP_SIZE_M,
      workers=workers,
      grid=(workers,),
      out_type=OUTPUT,
      num_warps=NUM_WARPS,
  )


def local_flat(a, b):
  """Returns the flat-grid eight-wave full-panel v9 GEMM."""
  if a.shape != (K, M) or b.shape != (K, N):
    raise ValueError(f"unsupported operands {a.shape}, {b.shape}")
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("v9_w8 operands must be BF16")
  return jt.triton_call(
      a,
      b,
      kernel=_flat_kernel,
      m=M,
      n=N,
      k=K,
      block_m=BLOCK_M,
      block_n=BLOCK_N,
      block_k=BLOCK_K,
      grid_mn=GRID_MN,
      num_xcds=NUM_XCDS,
      group_size_m=GROUP_SIZE_M,
      grid=(GRID_MN,),
      out_type=OUTPUT,
      num_warps=NUM_WARPS,
  )
