"""Isolated native-layout BF16 ``KM,KN`` weight-gradient controls."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from jax_titan.ops.kernels.gluon_mori import a16w16_km_kn_intra
from jax_titan.ops.kernels.gluon_mori.experimental import b2_inter_wave
from jax_titan.ops.kernels.gluon_mori.experimental import native_v9_highlevel
from jax_titan.ops.kernels.gluon_mori.experimental import wide_v4


K = 8192
M = 4096
N = 14336
BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 64
NUM_XCDS = 8
GROUP_SIZE_M = 4
PERSISTENT_WORKERS = 248
GRID_MN = (M // BLOCK_M) * (N // BLOCK_N)
OUTPUT = jax.ShapeDtypeStruct((M, N), jnp.bfloat16)
FINGERPRINT = (
    "bf16-km-kn-v1:"
    f"k{K}:m{M}:n{N}:b{BLOCK_M}x{BLOCK_N}x{BLOCK_K}:"
    f"xcd{NUM_XCDS}:gm{GROUP_SIZE_M}"
)
PURE_TRITON_REV = "3b0c7f081a3fc8471cae4941d1c579f2348bcbca"


def require_clean_triton() -> str:
  """Returns the compiler path after rejecting JAX-Titan's patched worktree."""
  compiler = str(triton.__file__)
  if "/triton-pure/" not in compiler:
    raise RuntimeError(
        "KM,KN v1 requires the clean gfx950-tutorial-v3.0 worktree; "
        f"loaded {compiler}"
    )
  return compiler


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


@gluon.jit
def _flat_wide_v4_kernel(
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
    layout_variant: gl.constexpr,
):
  wide_v4.tile(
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
      layout_variant,
      gl.program_id(0),
  )


@gluon.jit
def _flat_highlevel_v9_kernel(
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
      gl.program_id(0),
  )


@gluon.jit
def _persistent_highlevel_v9_kernel(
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
    workers: gl.constexpr,
):
  tile_id = gl.program_id(0)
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
    tile_id += workers


@gluon.jit
def _flat_b2_inter_wave_kernel(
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
  b2_inter_wave.tile(
      a_ptr,
      b_ptr,
      output_ptr,
      m,
      n,
      k,
      block_m,
      block_n,
      block_k,
      b2_inter_wave.WARPS_M,
      b2_inter_wave.WARPS_N,
      grid_mn,
      num_xcds,
      group_size_m,
      gl.program_id(0),
  )


@gluon.jit
def _persistent_b2_inter_wave_kernel(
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
    workers: gl.constexpr,
):
  tile_id = gl.program_id(0)
  while tl.condition(tile_id < grid_mn, disable_licm=True):
    b2_inter_wave.tile(
        a_ptr,
        b_ptr,
        output_ptr,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        b2_inter_wave.WARPS_M,
        b2_inter_wave.WARPS_N,
        grid_mn,
        num_xcds,
        group_size_m,
        tile_id,
    )
    tile_id += workers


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


def wide_v4_local(a, b, layout_variant: int = 0):
  """Returns the strict v4 candidate or the b128 relayout diagnostic."""
  _validate(a, b)
  if layout_variant not in (0, 1):
    raise ValueError("layout_variant must be 0 (strict) or 1 (relayout)")
  return jt.triton_call(
      a,
      b,
      kernel=_flat_wide_v4_kernel,
      m=M,
      n=N,
      k=K,
      block_m=BLOCK_M,
      block_n=BLOCK_N,
      block_k=BLOCK_K,
      grid_mn=GRID_MN,
      num_xcds=NUM_XCDS,
      group_size_m=GROUP_SIZE_M,
      layout_variant=layout_variant,
      grid=(GRID_MN,),
      out_type=OUTPUT,
      num_warps=wide_v4.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )


def highlevel_v9_local(a, b):
  """Returns native v9 using only high-level Gluon wait operations."""
  _validate(a, b)
  return jt.triton_call(
      a,
      b,
      kernel=_flat_highlevel_v9_kernel,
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
      num_warps=native_v9_highlevel.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )


def highlevel_v9_persistent_local(a, b):
  """Returns high-level v9 under B2's 248-worker geometry."""
  _validate(a, b)
  return jt.triton_call(
      a,
      b,
      kernel=_persistent_highlevel_v9_kernel,
      m=M,
      n=N,
      k=K,
      block_m=BLOCK_M,
      block_n=BLOCK_N,
      block_k=BLOCK_K,
      grid_mn=GRID_MN,
      num_xcds=NUM_XCDS,
      group_size_m=GROUP_SIZE_M,
      workers=PERSISTENT_WORKERS,
      grid=(PERSISTENT_WORKERS,),
      out_type=OUTPUT,
      num_warps=native_v9_highlevel.NUM_WARPS,
      backend_options={"schedule_hint": "mfma-schedule"},
  )


def b2_inter_wave_flat_local(a, b):
  """Returns the production B2 tile on a flat 896-workgroup grid."""
  _validate(a, b)
  return jt.triton_call(
      a,
      b,
      kernel=_flat_b2_inter_wave_kernel,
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
      num_warps=b2_inter_wave.NUM_WARPS,
      backend_options={
          "llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),),
      },
  )


def b2_inter_wave_persistent_local(a, b):
  """Returns the exact production B2 248-worker GEMM geometry."""
  _validate(a, b)
  return jt.triton_call(
      a,
      b,
      kernel=_persistent_b2_inter_wave_kernel,
      m=M,
      n=N,
      k=K,
      block_m=BLOCK_M,
      block_n=BLOCK_N,
      block_k=BLOCK_K,
      grid_mn=GRID_MN,
      num_xcds=NUM_XCDS,
      group_size_m=GROUP_SIZE_M,
      workers=PERSISTENT_WORKERS,
      grid=(PERSISTENT_WORKERS,),
      out_type=OUTPUT,
      num_warps=b2_inter_wave.NUM_WARPS,
      backend_options={
          "llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),),
      },
  )
