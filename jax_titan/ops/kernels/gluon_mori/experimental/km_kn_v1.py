"""Isolated native-layout BF16 ``KM,KN`` weight-gradient controls."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax_triton as jt
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn_intra


K = 8192
M = 4096
N = 14336
BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 64
NUM_XCDS = 8
GROUP_SIZE_M = 4
GRID_MN = (M // BLOCK_M) * (N // BLOCK_N)
OUTPUT = jax.ShapeDtypeStruct((M, N), jnp.bfloat16)
FINGERPRINT = (
    "bf16-km-kn-v1:"
    f"k{K}:m{M}:n{N}:b{BLOCK_M}x{BLOCK_N}x{BLOCK_K}:"
    f"xcd{NUM_XCDS}:gm{GROUP_SIZE_M}"
)


def _validate(a, b) -> None:
  if a.shape != (K, M) or b.shape != (K, N):
    raise ValueError(
        f"KM,KN candidate requires {(K, M)} and {(K, N)}, "
        f"got {a.shape} and {b.shape}"
    )
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("KM,KN candidate operands must be BF16")


@gluon.jit
def _flat_native_v9_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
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


def native_v9_local(a, b):
  """Returns the retained transposed-LDS native-layout v9 control."""
  _validate(a, b)
  return jt.triton_call(
      a,
      b,
      kernel=_flat_native_v9_kernel,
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
      num_warps=a16w16_km_kn_intra.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )
