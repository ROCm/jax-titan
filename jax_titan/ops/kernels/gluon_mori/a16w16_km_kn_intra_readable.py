##############################################################################
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
##############################################################################
"""Readable split-quadrant BF16 ``KM,KN`` weight-gradient experiment."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna3 import mfma
from triton.experimental.gluon.language.amd.cdna4 import async_copy

from jax_titan.ops.kernels.gluon_mori.a16w16_km_kn import get_pids


BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 64
NUM_WARPS = 4
WARPS_M = gl.constexpr(2)
WARPS_N = gl.constexpr(2)
NUM_XCDS = 8


@gluon.jit
def _wait_vmem(depth: gl.constexpr):
  if depth == 6:
    gl.inline_asm("s_waitcnt vmcnt(24);", is_pure=False)
  elif depth == 5:
    gl.inline_asm("s_waitcnt vmcnt(20);", is_pure=False)
  elif depth == 4:
    gl.inline_asm("s_waitcnt vmcnt(16);", is_pure=False)
  elif depth == 3:
    gl.inline_asm("s_waitcnt vmcnt(12);", is_pure=False)
  elif depth == 2:
    gl.inline_asm("s_waitcnt vmcnt(8);", is_pure=False)
  elif depth == 1:
    gl.inline_asm("s_waitcnt vmcnt(4);", is_pure=False)
  else:
    gl.inline_asm("s_waitcnt vmcnt(0);", is_pure=False)
  gl.barrier()


@gluon.jit
def _load_b_as_lhs(
    smem_b,
    reg_read_b: gl.constexpr,
    dot_lhs: gl.constexpr,
):
  raw = async_copy.load_shared_relaxed(smem_b, reg_read_b)
  return gl.convert_layout(raw.permute(1, 0), dot_lhs)


@gluon.jit
def _load_a_as_rhs(
    smem_a,
    reg_read_a: gl.constexpr,
    dot_rhs: gl.constexpr,
):
  raw = async_copy.load_shared_relaxed(smem_a, reg_read_a)
  return gl.convert_layout(raw.permute(1, 0), dot_rhs)


@gluon.constexpr_function
def _make_layouts(half_m: int, half_n: int, block_k: int):
  m_bases = [[1 << index, 0] for index in range(7)]
  n_bases = [[0, 1 << index] for index in range(7)]
  k_bases = [[0, 1 << index] for index in range(6)]
  k_bases_dim0 = [[1 << index, 0] for index in range(6)]
  zero = [0, 0]

  gmem_load_a = gl.DistributedLinearLayout(
      reg_bases=m_bases[:3] + k_bases[2:4],
      lane_bases=m_bases[3:7] + k_bases[4:6],
      warp_bases=k_bases[0:2],
      block_bases=[],
      shape=[half_m, block_k],
  )
  gmem_load_b = gl.DistributedLinearLayout(
      reg_bases=n_bases[:3] + k_bases_dim0[2:4],
      lane_bases=n_bases[3:7] + k_bases_dim0[0:2],
      warp_bases=k_bases_dim0[4:6],
      block_bases=[],
      shape=[block_k, half_n],
  )

  shared_a = gl.PaddedSharedLayout(
      [[512, 16]],
      m_bases + k_bases[4:6] + k_bases[0:4],
      [],
      [half_m, block_k],
  )
  shared_b = gl.PaddedSharedLayout(
      [[512, 16]],
      n_bases + k_bases_dim0,
      [],
      [block_k, half_n],
  )

  reg_read_a = gl.DistributedLinearLayout(
      reg_bases=m_bases[:3]
      + [k_bases[1], k_bases[2], k_bases[3], k_bases[5]],
      lane_bases=m_bases[3:6] + [k_bases[4], k_bases[0], zero],
      warp_bases=[zero, m_bases[6]],
      block_bases=[],
      shape=[half_m, block_k],
  )
  reg_read_b = gl.DistributedLinearLayout(
      reg_bases=n_bases[:3]
      + [
          k_bases_dim0[1],
          k_bases_dim0[2],
          k_bases_dim0[3],
          k_bases_dim0[5],
      ],
      lane_bases=n_bases[3:6]
      + [k_bases_dim0[4], k_bases_dim0[0], zero],
      warp_bases=[n_bases[6], zero],
      block_bases=[],
      shape=[block_k, half_n],
  )

  mfma_layout = gl.amd.AMDMFMALayout(
      version=4,
      instr_shape=[16, 16, 32],
      transposed=True,
      warps_per_cta=[WARPS_M, WARPS_N],
  )
  dot_lhs = gl.DotOperandLayout(
      operand_index=0, parent=mfma_layout, k_width=8
  )
  dot_rhs = gl.DotOperandLayout(
      operand_index=1, parent=mfma_layout, k_width=8
  )
  store_c = gl.DistributedLinearLayout(
      reg_bases=n_bases[:3] + m_bases[4:7],
      lane_bases=n_bases[3:6] + m_bases[0:3],
      warp_bases=[m_bases[3], n_bases[6]],
      block_bases=[],
      shape=[half_m, half_n],
  )
  return (
      gmem_load_a,
      gmem_load_b,
      shared_a,
      shared_b,
      reg_read_a,
      reg_read_b,
      mfma_layout,
      dot_lhs,
      dot_rhs,
      store_c,
  )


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
):
  """Computes one split-quadrant tile as ``(B.T @ A).T``."""
  half_m: gl.constexpr = block_m // 2
  half_n: gl.constexpr = block_n // 2
  pid_m, pid_n = get_pids(
      m,
      n,
      block_m,
      block_n,
      grid_mn,
      num_xcds,
      group_size_m,
      gl.program_id(0),
  )
  layouts: gl.constexpr = _make_layouts(half_m, half_n, block_k)
  gmem_load_a: gl.constexpr = layouts[0]
  gmem_load_b: gl.constexpr = layouts[1]
  shared_a: gl.constexpr = layouts[2]
  shared_b: gl.constexpr = layouts[3]
  reg_read_a: gl.constexpr = layouts[4]
  reg_read_b: gl.constexpr = layouts[5]
  mfma_layout: gl.constexpr = layouts[6]
  dot_lhs: gl.constexpr = layouts[7]
  dot_rhs: gl.constexpr = layouts[8]
  store_c: gl.constexpr = layouts[9]

  smem_a_top = gl.allocate_shared_memory(
      a_ptr.dtype.element_ty, [2, half_m, block_k], shared_a
  )
  smem_a_bottom = gl.allocate_shared_memory(
      a_ptr.dtype.element_ty, [2, half_m, block_k], shared_a
  )
  smem_b_left = gl.allocate_shared_memory(
      b_ptr.dtype.element_ty, [2, block_k, half_n], shared_b
  )
  smem_b_right = gl.allocate_shared_memory(
      b_ptr.dtype.element_ty, [2, block_k, half_n], shared_b
  )

  offs_am = gl.arange(0, half_m, gl.SliceLayout(1, gmem_load_a))
  offs_ak = gl.arange(0, block_k, gl.SliceLayout(0, gmem_load_a))
  offs_bn = gl.arange(0, half_n, gl.SliceLayout(0, gmem_load_b))
  offs_bk = gl.arange(0, block_k, gl.SliceLayout(1, gmem_load_b))
  a_base = a_ptr + pid_m * block_m
  b_base = b_ptr + pid_n * block_n
  a_top_offsets = offs_am[:, None] + offs_ak[None, :] * m
  a_bottom_offsets = a_top_offsets + half_m
  b_left_offsets = offs_bk[:, None] * n + offs_bn[None, :]
  b_right_offsets = b_left_offsets + half_n

  acc_tl = gl.zeros((half_n, half_m), gl.float32, mfma_layout)
  acc_bl = gl.zeros((half_n, half_m), gl.float32, mfma_layout)
  acc_tr = gl.zeros((half_n, half_m), gl.float32, mfma_layout)
  acc_br = gl.zeros((half_n, half_m), gl.float32, mfma_layout)

  for stage in gl.static_range(2):
    step_a = stage * block_k * m
    step_b = stage * block_k * n
    async_copy.buffer_load_to_shared(
        smem_b_left.index(stage), b_base, b_left_offsets + step_b
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        smem_a_top.index(stage), a_base, a_top_offsets + step_a
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(stage), a_base, a_bottom_offsets + step_a
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        smem_b_right.index(stage), b_base, b_right_offsets + step_b
    )
    async_copy.commit_group()

  a_base += block_k * m * 2
  b_base += block_k * n * 2
  _wait_vmem(6)
  b_left = _load_b_as_lhs(
      smem_b_left.index(0), reg_read_b, dot_lhs
  )
  a_top = _load_a_as_rhs(smem_a_top.index(0), reg_read_a, dot_rhs)
  iterations: gl.constexpr = gl.cdiv(k, block_k)
  gl.assume(iterations > 3)

  for _ in range(0, iterations - 2, 2):
    acc_tl = mfma(b_left, a_top, acc_tl, cd_regclass="a")
    _wait_vmem(5)
    a_bottom = _load_a_as_rhs(
        smem_a_bottom.index(0), reg_read_a, dot_rhs
    )
    async_copy.buffer_load_to_shared(
        smem_b_left.index(0), b_base, b_left_offsets
    )
    async_copy.commit_group()

    acc_bl = mfma(b_left, a_bottom, acc_bl, cd_regclass="a")
    _wait_vmem(5)
    b_right = _load_b_as_lhs(
        smem_b_right.index(0), reg_read_b, dot_lhs
    )
    async_copy.buffer_load_to_shared(
        smem_a_top.index(0), a_base, a_top_offsets
    )
    async_copy.commit_group()

    acc_tr = mfma(b_right, a_top, acc_tr, cd_regclass="a")
    _wait_vmem(5)
    b_left = _load_b_as_lhs(
        smem_b_left.index(1), reg_read_b, dot_lhs
    )
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(0), a_base, a_bottom_offsets
    )
    async_copy.commit_group()

    acc_br = mfma(b_right, a_bottom, acc_br, cd_regclass="a")
    _wait_vmem(5)
    a_top = _load_a_as_rhs(smem_a_top.index(1), reg_read_a, dot_rhs)
    async_copy.buffer_load_to_shared(
        smem_b_right.index(0), b_base, b_right_offsets
    )
    async_copy.commit_group()
    a_base += block_k * m
    b_base += block_k * n

    acc_tl = mfma(b_left, a_top, acc_tl, cd_regclass="a")
    _wait_vmem(5)
    a_bottom = _load_a_as_rhs(
        smem_a_bottom.index(1), reg_read_a, dot_rhs
    )
    async_copy.buffer_load_to_shared(
        smem_b_left.index(1), b_base, b_left_offsets
    )
    async_copy.commit_group()

    acc_bl = mfma(b_left, a_bottom, acc_bl, cd_regclass="a")
    _wait_vmem(5)
    b_right = _load_b_as_lhs(
        smem_b_right.index(1), reg_read_b, dot_lhs
    )
    async_copy.buffer_load_to_shared(
        smem_a_top.index(1), a_base, a_top_offsets
    )
    async_copy.commit_group()

    acc_tr = mfma(b_right, a_top, acc_tr, cd_regclass="a")
    _wait_vmem(5)
    b_left = _load_b_as_lhs(
        smem_b_left.index(0), reg_read_b, dot_lhs
    )
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(1), a_base, a_bottom_offsets
    )
    async_copy.commit_group()

    acc_br = mfma(b_right, a_bottom, acc_br, cd_regclass="a")
    _wait_vmem(5)
    a_top = _load_a_as_rhs(smem_a_top.index(0), reg_read_a, dot_rhs)
    async_copy.buffer_load_to_shared(
        smem_b_right.index(1), b_base, b_right_offsets
    )
    async_copy.commit_group()
    a_base += block_k * m
    b_base += block_k * n

  acc_tl = mfma(b_left, a_top, acc_tl, cd_regclass="a")
  _wait_vmem(5)
  a_bottom = _load_a_as_rhs(
      smem_a_bottom.index(0), reg_read_a, dot_rhs
  )
  acc_bl = mfma(b_left, a_bottom, acc_bl, cd_regclass="a")
  _wait_vmem(4)
  b_right = _load_b_as_lhs(
      smem_b_right.index(0), reg_read_b, dot_lhs
  )
  acc_tr = mfma(b_right, a_top, acc_tr, cd_regclass="a")
  _wait_vmem(3)
  b_left = _load_b_as_lhs(
      smem_b_left.index(1), reg_read_b, dot_lhs
  )
  acc_br = mfma(b_right, a_bottom, acc_br, cd_regclass="a")
  _wait_vmem(2)
  a_top = _load_a_as_rhs(smem_a_top.index(1), reg_read_a, dot_rhs)
  acc_tl = mfma(b_left, a_top, acc_tl, cd_regclass="a")
  _wait_vmem(1)
  a_bottom = _load_a_as_rhs(
      smem_a_bottom.index(1), reg_read_a, dot_rhs
  )
  acc_bl = mfma(b_left, a_bottom, acc_bl, cd_regclass="a")
  _wait_vmem(0)
  b_right = _load_b_as_lhs(
      smem_b_right.index(1), reg_read_b, dot_lhs
  )
  acc_tr = mfma(b_right, a_top, acc_tr, cd_regclass="a")
  acc_br = mfma(b_right, a_bottom, acc_br, cd_regclass="a")

  c_dtype: gl.constexpr = c_ptr.dtype.element_ty
  offs_cm = gl.arange(0, half_m, gl.SliceLayout(1, store_c))
  offs_cn = gl.arange(0, half_n, gl.SliceLayout(0, store_c))
  c_base = c_ptr + pid_m * block_m * n + pid_n * block_n
  c_tl_offsets = offs_cm[:, None] * n + offs_cn[None, :]
  c_bl_offsets = c_tl_offsets + half_m * n
  c_tr_offsets = c_tl_offsets + half_n
  c_br_offsets = c_bl_offsets + half_n
  out_tl = gl.convert_layout(acc_tl.permute(1, 0).to(c_dtype), store_c)
  out_bl = gl.convert_layout(acc_bl.permute(1, 0).to(c_dtype), store_c)
  out_tr = gl.convert_layout(acc_tr.permute(1, 0).to(c_dtype), store_c)
  out_br = gl.convert_layout(acc_br.permute(1, 0).to(c_dtype), store_c)
  gl.store(c_base + c_tl_offsets, out_tl)
  gl.store(c_base + c_bl_offsets, out_bl)
  gl.store(c_base + c_tr_offsets, out_tr)
  gl.store(c_base + c_br_offsets, out_br)
