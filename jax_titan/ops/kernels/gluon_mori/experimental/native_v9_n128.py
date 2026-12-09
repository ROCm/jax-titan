"""Four-wave BF16 ``KM,KN`` v9-lite with a 256x128 output tile."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax_triton as jt
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna3 import buffer_store
from triton.experimental.gluon.language.amd.cdna3 import mfma
from triton.experimental.gluon.language.amd.cdna4 import async_copy

from jax_titan.ops.kernels.gluon_mori.a16w16_km_kn import get_pids


M = 4096
N = 14336
K = 8192
BLOCK_M = 256
BLOCK_N = 128
BLOCK_K = 64
NUM_WARPS = 4
WARPS_M = gl.constexpr(4)
WARPS_N = gl.constexpr(1)
NUM_XCDS = 8
GROUP_SIZE_M = 1
GRID_MN = (M // BLOCK_M) * (N // BLOCK_N)
WORKERS = 256
OUTPUT = jax.ShapeDtypeStruct((M, N), jnp.bfloat16)


@gluon.jit
def _wait_vmem(depth: gl.constexpr):
  async_copy.wait_group(depth)


@gluon.jit
def tile(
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
    tile_id,
):
  """Computes one 256x128 tile with two M and two N accumulator slices."""
  pid_m, pid_n = get_pids(
      m,
      n,
      block_m,
      block_n,
      grid_mn,
      num_xcds,
      group_size_m,
      tile_id,
  )
  load_a: gl.constexpr = gl.DistributedLinearLayout(
      reg_bases=[[1, 0], [2, 0], [4, 0], [0, 4], [0, 8]],
      lane_bases=[
          [8, 0],
          [16, 0],
          [32, 0],
          [64, 0],
          [0, 16],
          [0, 32],
      ],
      warp_bases=[[0, 1], [0, 2]],
      block_bases=[],
      shape=[block_m // 2, block_k],
  )
  load_b: gl.constexpr = gl.DistributedLinearLayout(
      reg_bases=[[0, 1], [0, 2], [0, 4], [4, 0], [8, 0]],
      lane_bases=[
          [0, 8],
          [0, 16],
          [0, 32],
          [0, 64],
          [1, 0],
          [2, 0],
      ],
      warp_bases=[[16, 0], [32, 0]],
      block_bases=[],
      shape=[block_k, block_n],
  )
  shared_a: gl.constexpr = gl.PaddedSharedLayout(
      [[512, 16]],
      [
          [1, 0],
          [2, 0],
          [4, 0],
          [8, 0],
          [16, 0],
          [32, 0],
          [64, 0],
          [0, 16],
          [0, 32],
          [0, 1],
          [0, 2],
          [0, 4],
          [0, 8],
      ],
      [],
      [block_m // 2, block_k],
  )
  shared_b: gl.constexpr = gl.PaddedSharedLayout(
      [[512, 16]],
      [
          [0, 1],
          [0, 2],
          [0, 4],
          [0, 8],
          [0, 16],
          [0, 32],
          [0, 64],
          [1, 0],
          [2, 0],
          [4, 0],
          [8, 0],
          [16, 0],
          [32, 0],
      ],
      [],
      [block_k, block_n],
  )
  mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
      version=4,
      instr_shape=[16, 16, 32],
      transposed=False,
      warps_per_cta=[WARPS_M, WARPS_N],
  )
  dot_a: gl.constexpr = gl.DotOperandLayout(
      operand_index=0, parent=mfma_layout, k_width=8
  )
  dot_b: gl.constexpr = gl.DotOperandLayout(
      operand_index=1, parent=mfma_layout, k_width=8
  )

  smem_a_top = gl.allocate_shared_memory(
      a_ptr.dtype.element_ty,
      [2, block_m // 2, block_k],
      shared_a,
  )
  smem_a_bottom = gl.allocate_shared_memory(
      a_ptr.dtype.element_ty,
      [2, block_m // 2, block_k],
      shared_a,
  )
  smem_b = gl.allocate_shared_memory(
      b_ptr.dtype.element_ty,
      [2, block_k, block_n],
      shared_b,
  )

  offs_am = gl.arange(0, block_m // 2, gl.SliceLayout(1, load_a))
  offs_ak = gl.arange(0, block_k, gl.SliceLayout(0, load_a))
  offs_bn = gl.arange(0, block_n, gl.SliceLayout(0, load_b))
  offs_bk = gl.arange(0, block_k, gl.SliceLayout(1, load_b))
  a_base = a_ptr + pid_m * block_m
  b_base = b_ptr + pid_n * block_n
  a_top_offsets = offs_am[:, None] + offs_ak[None, :] * m
  a_bottom_offsets = a_top_offsets + block_m // 2
  b_offsets = offs_bk[:, None] * n + offs_bn[None, :]
  a_top_next = a_top_offsets + block_k * m
  a_bottom_next = a_bottom_offsets + block_k * m
  b_next = b_offsets + block_k * n

  acc_left = gl.zeros(
      (block_m, block_n // 2), gl.float32, mfma_layout
  )
  acc_right = gl.zeros(
      (block_m, block_n // 2), gl.float32, mfma_layout
  )
  iterations: gl.constexpr = gl.cdiv(k, block_k)

  async_copy.buffer_load_to_shared(
      smem_b.index(0), b_base, b_offsets
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_a_top.index(0), a_base, a_top_offsets
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_a_bottom.index(0), a_base, a_bottom_offsets
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_b.index(1), b_base, b_next
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_a_top.index(1), a_base, a_top_next
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_a_bottom.index(1), a_base, a_bottom_next
  )
  async_copy.commit_group()
  a_base += block_k * m * 2
  b_base += block_k * n * 2
  _wait_vmem(3)
  b_left = async_copy.load_shared_relaxed(
      smem_b.index(0).slice(0, block_n // 2, 1), dot_b
  )
  a_top = async_copy.load_shared_relaxed(
      smem_a_top.index(0), load_a
  )
  a_bottom = async_copy.load_shared_relaxed(
      smem_a_bottom.index(0), load_a
  )
  a_panel = gl.convert_layout(
      gl.join(a_top, a_bottom)
      .permute([2, 0, 1])
      .reshape([block_m, block_k]),
      dot_a,
  )
  gl.assume(iterations > 3)

  for _ in range(0, iterations - 2, 2):
    acc_left = mfma(a_panel, b_left, acc_left, cd_regclass="a")
    b_right = async_copy.load_shared_relaxed(
        smem_b.index(0).slice(
            block_n // 2, block_n // 2, 1
        ),
        dot_b,
    )
    async_copy.buffer_load_to_shared(
        smem_b.index(0), b_base, b_offsets
    )
    async_copy.commit_group()
    acc_right = mfma(a_panel, b_right, acc_right, cd_regclass="a")
    _wait_vmem(3)
    b_left = async_copy.load_shared_relaxed(
        smem_b.index(1).slice(0, block_n // 2, 1), dot_b
    )
    async_copy.buffer_load_to_shared(
        smem_a_top.index(0), a_base, a_top_offsets
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(0), a_base, a_bottom_offsets
    )
    async_copy.commit_group()
    _wait_vmem(3)
    a_top = async_copy.load_shared_relaxed(
        smem_a_top.index(1), load_a
    )
    a_bottom = async_copy.load_shared_relaxed(
        smem_a_bottom.index(1), load_a
    )
    a_panel = gl.convert_layout(
        gl.join(a_top, a_bottom)
        .permute([2, 0, 1])
        .reshape([block_m, block_k]),
        dot_a,
    )
    a_base += block_k * m
    b_base += block_k * n

    acc_left = mfma(a_panel, b_left, acc_left, cd_regclass="a")
    b_right = async_copy.load_shared_relaxed(
        smem_b.index(1).slice(
            block_n // 2, block_n // 2, 1
        ),
        dot_b,
    )
    async_copy.buffer_load_to_shared(
        smem_b.index(1), b_base, b_offsets
    )
    async_copy.commit_group()
    acc_right = mfma(a_panel, b_right, acc_right, cd_regclass="a")
    _wait_vmem(3)
    b_left = async_copy.load_shared_relaxed(
        smem_b.index(0).slice(0, block_n // 2, 1), dot_b
    )
    async_copy.buffer_load_to_shared(
        smem_a_top.index(1), a_base, a_top_offsets
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(1), a_base, a_bottom_offsets
    )
    async_copy.commit_group()
    _wait_vmem(3)
    a_top = async_copy.load_shared_relaxed(
        smem_a_top.index(0), load_a
    )
    a_bottom = async_copy.load_shared_relaxed(
        smem_a_bottom.index(0), load_a
    )
    a_panel = gl.convert_layout(
        gl.join(a_top, a_bottom)
        .permute([2, 0, 1])
        .reshape([block_m, block_k]),
        dot_a,
    )
    a_base += block_k * m
    b_base += block_k * n

  acc_left = mfma(a_panel, b_left, acc_left, cd_regclass="a")
  b_right = async_copy.load_shared_relaxed(
      smem_b.index(0).slice(block_n // 2, block_n // 2, 1),
      dot_b,
  )
  acc_right = mfma(a_panel, b_right, acc_right, cd_regclass="a")
  _wait_vmem(2)
  b_left = async_copy.load_shared_relaxed(
      smem_b.index(1).slice(0, block_n // 2, 1), dot_b
  )
  _wait_vmem(0)
  a_top = async_copy.load_shared_relaxed(
      smem_a_top.index(1), load_a
  )
  a_bottom = async_copy.load_shared_relaxed(
      smem_a_bottom.index(1), load_a
  )
  a_panel = gl.convert_layout(
      gl.join(a_top, a_bottom)
      .permute([2, 0, 1])
      .reshape([block_m, block_k]),
      dot_a,
  )
  acc_left = mfma(a_panel, b_left, acc_left, cd_regclass="a")
  b_right = async_copy.load_shared_relaxed(
      smem_b.index(1).slice(block_n // 2, block_n // 2, 1),
      dot_b,
  )
  acc_right = mfma(a_panel, b_right, acc_right, cd_regclass="a")

  store_layout: gl.constexpr = gl.BlockedLayout(
      [1, 8], [4, 16], [4, 1], [1, 0]
  )
  offs_cm = gl.arange(
      0, block_m, gl.SliceLayout(1, store_layout)
  )
  offs_cn = gl.arange(
      0, block_n // 2, gl.SliceLayout(0, store_layout)
  )
  offsets = n * offs_cm[:, None] + offs_cn[None, :]
  base = c_ptr + pid_m * block_m * n + pid_n * block_n
  right = block_n // 2
  c_left = gl.convert_layout(
      acc_left.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  c_right = gl.convert_layout(
      acc_right.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  buffer_store(ptr=base, offsets=offsets, stored_value=c_left)
  buffer_store(ptr=base + right, offsets=offsets, stored_value=c_right)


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
  while tile_id < grid_mn:
    tile(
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
    )
    tile_id += workers


def local(a, b, workers: int = WORKERS):
  """Returns the standalone 256x128 v9-lite local GEMM."""
  if a.shape != (K, M) or b.shape != (K, N):
    raise ValueError(f"unsupported operands {a.shape}, {b.shape}")
  if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
    raise ValueError("v9_n128 operands must be BF16")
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
      backend_options={"schedule_hint": "mfma-schedule"},
  )
