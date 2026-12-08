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
"""Experimental wide-LDS BF16 ``KM,KN`` weight-gradient tile.

The frozen native-layout baseline remains in ``a16w16_km_kn_intra``. This
candidate co-designs the direct-to-LDS producer layout and MFMA consumer
layout so normal 128-bit LDS reads can replace transposed 64-bit reads.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna3 import buffer_store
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
def _load_a_swapped(view, dot_b: gl.constexpr):
  return async_copy.load_shared_relaxed(view.permute([1, 0]), dot_b)


@gluon.jit
def _load_b_swapped(view, dot_a: gl.constexpr):
  return async_copy.load_shared_relaxed(view.permute([1, 0]), dot_a)


@gluon.jit
def _mfma_swapped(a, b, acc):
  return mfma(b, a, acc, cd_regclass="a")


@gluon.jit
def _load_lhs_wide(
    view,
    raw_layout: gl.constexpr,
    dot_layout: gl.constexpr,
):
  raw = async_copy.load_shared_relaxed(
      view.permute([1, 0]), raw_layout
  )
  return gl.convert_layout(raw, dot_layout)


@gluon.jit
def _load_rhs_wide(
    view,
    raw_layout: gl.constexpr,
    dot_layout: gl.constexpr,
):
  raw = async_copy.load_shared_relaxed(view, raw_layout)
  return gl.convert_layout(raw, dot_layout)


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
    layout_variant: gl.constexpr,
    tile_id,
):
  """Computes one wide-LDS tile of physical ``A[K,M].T @ B[K,N]``."""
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
      shape=[block_k, block_n // 2],
  )

  swapped: gl.constexpr = True
  if layout_variant == 2 or layout_variant == 3 or swapped:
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
  else:
    shared_a: gl.constexpr = gl.PaddedSharedLayout(
        [[512, 16]],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [16, 0],
            [32, 0],
            [64, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [],
        [block_m // 2, block_k],
    )

  if layout_variant == 1 or layout_variant == 3 or swapped:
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
        [block_k, block_n // 2],
    )
  else:
    shared_b: gl.constexpr = gl.PaddedSharedLayout(
        [[512, 16]],
        [
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
            [32, 0],
            [0, 16],
            [0, 32],
            [0, 64],
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
        ],
        [],
        [block_k, block_n // 2],
    )

  mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
      version=4,
      instr_shape=[16, 16, 32],
      transposed=layout_variant == 4 or layout_variant == 6,
      warps_per_cta=[WARPS_M, WARPS_N],
  )
  dot_a: gl.constexpr = gl.DotOperandLayout(
      operand_index=0, parent=mfma_layout, k_width=8
  )
  dot_b: gl.constexpr = gl.DotOperandLayout(
      operand_index=1, parent=mfma_layout, k_width=8
  )

  buffers: gl.constexpr = 2
  smem_a_top = gl.allocate_shared_memory(
      a_ptr.dtype.element_ty,
      [buffers, block_m // 2, block_k],
      shared_a,
  )
  smem_a_bottom = gl.allocate_shared_memory(
      a_ptr.dtype.element_ty,
      [buffers, block_m // 2, block_k],
      shared_a,
  )
  smem_b_left = gl.allocate_shared_memory(
      b_ptr.dtype.element_ty,
      [buffers, block_k, block_n // 2],
      shared_b,
  )
  smem_b_right = gl.allocate_shared_memory(
      b_ptr.dtype.element_ty,
      [buffers, block_k, block_n // 2],
      shared_b,
  )

  offs_am = gl.arange(0, block_m // 2, gl.SliceLayout(1, load_a))
  offs_ak = gl.arange(0, block_k, gl.SliceLayout(0, load_a))
  offs_bn = gl.arange(0, block_n // 2, gl.SliceLayout(0, load_b))
  offs_bk = gl.arange(0, block_k, gl.SliceLayout(1, load_b))
  a_base = a_ptr + pid_m * block_m
  b_base = b_ptr + pid_n * block_n
  a_top_offsets = offs_am[:, None] + offs_ak[None, :] * m
  a_bottom_offsets = a_top_offsets + block_m // 2
  b_left_offsets = offs_bk[:, None] * n + offs_bn[None, :]
  b_right_offsets = b_left_offsets + block_n // 2
  a_top_next = a_top_offsets + block_k * m
  a_bottom_next = a_bottom_offsets + block_k * m
  b_left_next = b_left_offsets + block_k * n
  b_right_next = b_right_offsets + block_k * n

  acc_tl = gl.zeros(
      (block_m // 2, block_n // 2), gl.float32, mfma_layout
  )
  acc_bl = gl.zeros(
      (block_m // 2, block_n // 2), gl.float32, mfma_layout
  )
  acc_tr = gl.zeros(
      (block_m // 2, block_n // 2), gl.float32, mfma_layout
  )
  acc_br = gl.zeros(
      (block_m // 2, block_n // 2), gl.float32, mfma_layout
  )
  iterations: gl.constexpr = gl.cdiv(k, block_k)

  async_copy.buffer_load_to_shared(
      smem_b_left.index(0), b_base, b_left_offsets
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
      smem_b_right.index(0), b_base, b_right_offsets
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_b_left.index(1), b_base, b_left_next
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
  async_copy.buffer_load_to_shared(
      smem_b_right.index(1), b_base, b_right_next
  )
  async_copy.commit_group()
  a_base += block_k * m * 2
  b_base += block_k * n * 2
  _wait_vmem(6)
  b_left = _load_b_swapped(smem_b_left.index(0), dot_a)
  a_top = _load_a_swapped(smem_a_top.index(0), dot_b)
  gl.assume(iterations > 3)

  for _ in range(0, iterations - 2, 2):
    acc_tl = _mfma_swapped(a_top, b_left, acc_tl)
    _wait_vmem(5)
    a_bottom = _load_a_swapped(smem_a_bottom.index(0), dot_b)
    async_copy.buffer_load_to_shared(
        smem_b_left.index(0), b_base, b_left_offsets
    )
    async_copy.commit_group()

    acc_bl = _mfma_swapped(a_bottom, b_left, acc_bl)
    _wait_vmem(5)
    b_right = _load_b_swapped(smem_b_right.index(0), dot_a)
    async_copy.buffer_load_to_shared(
        smem_a_top.index(0), a_base, a_top_offsets
    )
    async_copy.commit_group()

    acc_tr = _mfma_swapped(a_top, b_right, acc_tr)
    _wait_vmem(5)
    b_left = _load_b_swapped(smem_b_left.index(1), dot_a)
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(0), a_base, a_bottom_offsets
    )
    async_copy.commit_group()

    acc_br = _mfma_swapped(a_bottom, b_right, acc_br)
    _wait_vmem(5)
    a_top = _load_a_swapped(smem_a_top.index(1), dot_b)
    async_copy.buffer_load_to_shared(
        smem_b_right.index(0), b_base, b_right_offsets
    )
    async_copy.commit_group()

    acc_tl = _mfma_swapped(a_top, b_left, acc_tl)
    _wait_vmem(5)
    a_bottom = _load_a_swapped(smem_a_bottom.index(1), dot_b)
    async_copy.buffer_load_to_shared(
        smem_b_left.index(1), b_base, b_left_next
    )
    async_copy.commit_group()

    acc_bl = _mfma_swapped(a_bottom, b_left, acc_bl)
    _wait_vmem(5)
    b_right = _load_b_swapped(smem_b_right.index(1), dot_a)
    async_copy.buffer_load_to_shared(
        smem_a_top.index(1), a_base, a_top_next
    )
    async_copy.commit_group()

    acc_tr = _mfma_swapped(a_top, b_right, acc_tr)
    _wait_vmem(5)
    b_left = _load_b_swapped(smem_b_left.index(0), dot_a)
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(1), a_base, a_bottom_next
    )
    async_copy.commit_group()

    acc_br = _mfma_swapped(a_bottom, b_right, acc_br)
    _wait_vmem(5)
    a_top = _load_a_swapped(smem_a_top.index(0), dot_b)
    async_copy.buffer_load_to_shared(
        smem_b_right.index(1), b_base, b_right_next
    )
    async_copy.commit_group()
    a_base += block_k * m * 2
    b_base += block_k * n * 2

  store_layout: gl.constexpr = gl.BlockedLayout(
      [1, 8], [4, 16], [4, 1], [1, 0]
  )
  offs_cm = gl.arange(
      0, block_m // 2, gl.SliceLayout(1, store_layout)
  )
  offs_cn = gl.arange(
      0, block_n // 2, gl.SliceLayout(0, store_layout)
  )
  offsets = offs_cm[:, None] + n * offs_cn[None, :]
  base = c_ptr + pid_m * block_m * n + pid_n * block_n
  bottom = base + (block_m // 2) * n
  right = block_n // 2

  acc_tl = _mfma_swapped(a_top, b_left, acc_tl)
  _wait_vmem(5)
  local_index = (iterations - 2) % 2
  a_bottom = _load_a_swapped(smem_a_bottom.index(local_index), dot_b)
  acc_bl = _mfma_swapped(a_bottom, b_left, acc_bl)
  _wait_vmem(4)
  b_right = _load_b_swapped(smem_b_right.index(local_index), dot_a)
  acc_tr = _mfma_swapped(a_top, b_right, acc_tr)
  _wait_vmem(3)
  global_index = 1 - local_index
  b_left = _load_b_swapped(smem_b_left.index(global_index), dot_a)
  acc_br = _mfma_swapped(a_bottom, b_right, acc_br)
  _wait_vmem(2)
  a_top = _load_a_swapped(smem_a_top.index(global_index), dot_b)

  acc_tl = _mfma_swapped(a_top, b_left, acc_tl)
  _wait_vmem(1)
  a_bottom = _load_a_swapped(
      smem_a_bottom.index(global_index), dot_b
  )
  acc_bl = _mfma_swapped(a_bottom, b_left, acc_bl)
  _wait_vmem(0)
  b_right = _load_b_swapped(smem_b_right.index(global_index), dot_a)
  c_tl = gl.convert_layout(
      acc_tl.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  buffer_store(ptr=base, offsets=offsets, stored_value=c_tl)
  acc_tr = _mfma_swapped(a_top, b_right, acc_tr)
  c_bl = gl.convert_layout(
      acc_bl.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  buffer_store(ptr=bottom, offsets=offsets, stored_value=c_bl)
  acc_br = _mfma_swapped(a_bottom, b_right, acc_br)
  c_tr = gl.convert_layout(
      acc_tr.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  buffer_store(ptr=base + right, offsets=offsets, stored_value=c_tr)
  c_br = gl.convert_layout(
      acc_br.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  buffer_store(ptr=bottom + right, offsets=offsets, stored_value=c_br)


@gluon.jit
def tile_full(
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
    layout_variant: gl.constexpr,
):
  """Computes ``(B.T @ A).T`` with full row-major LDS panels."""
  tile_id = gl.program_id(0)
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
  load_half: gl.constexpr = gl.DistributedLinearLayout(
      reg_bases=[
          [0, 1],
          [0, 2],
          [0, 4],
          [8, 0],
          [16, 0],
      ],
      lane_bases=[
          [0, 8],
          [0, 16],
          [0, 32],
          [0, 64],
          [0, 128],
          [1, 0],
      ],
      warp_bases=[[2, 0], [4, 0]],
      block_bases=[],
      shape=[block_k // 2, block_m],
  )
  shared_panel: gl.constexpr = gl.PaddedSharedLayout(
      [[16384, 16]],
      [
          [0, 1],
          [0, 2],
          [0, 4],
          [0, 8],
          [0, 16],
          [0, 32],
          [0, 64],
          [0, 128],
          [1, 0],
          [2, 0],
          [4, 0],
          [8, 0],
          [16, 0],
          [32, 0],
      ],
      [],
      [block_k, block_m],
  )
  mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
      version=5,
      instr_shape=[16, 16, 32],
      transposed=layout_variant == 1,
      warps_per_cta=[WARPS_N, WARPS_M],
  )
  dot_lhs: gl.constexpr = gl.DotOperandLayout(
      operand_index=0, parent=mfma_layout, k_width=8
  )
  dot_rhs: gl.constexpr = gl.DotOperandLayout(
      operand_index=1, parent=mfma_layout, k_width=8
  )
  lhs_raw_layout: gl.constexpr = gl.DistributedLinearLayout(
      reg_bases=[
          [1, 0],
          [2, 0],
          [4, 0],
          [0, 1],
          [0, 2],
          [0, 4],
      ],
      lane_bases=[
          [8, 0],
          [16, 0],
          [32, 0],
          [64, 0],
          [0, 8],
          [0, 16],
      ],
      warp_bases=[[0, 0], [128, 0]],
      block_bases=[],
      shape=[block_n, block_k // 2],
  )
  rhs_raw_layout: gl.constexpr = gl.DistributedLinearLayout(
      reg_bases=[
          [0, 1],
          [0, 2],
          [0, 4],
          [1, 0],
          [2, 0],
          [4, 0],
      ],
      lane_bases=[
          [0, 8],
          [0, 16],
          [0, 32],
          [0, 64],
          [8, 0],
          [16, 0],
      ],
      warp_bases=[[0, 128], [0, 0]],
      block_bases=[],
      shape=[block_k // 2, block_m],
  )
  smem_a = gl.allocate_shared_memory(
      a_ptr.dtype.element_ty,
      [2, block_k, block_m],
      shared_panel,
  )
  smem_b = gl.allocate_shared_memory(
      b_ptr.dtype.element_ty,
      [2, block_k, block_n],
      shared_panel,
  )

  offs_k = gl.arange(0, block_k // 2, gl.SliceLayout(1, load_half))
  offs_out = gl.arange(0, block_m, gl.SliceLayout(0, load_half))
  a_offsets_0 = offs_k[:, None] * m + offs_out[None, :]
  b_offsets_0 = offs_k[:, None] * n + offs_out[None, :]
  a_offsets_1 = a_offsets_0 + (block_k // 2) * m
  b_offsets_1 = b_offsets_0 + (block_k // 2) * n
  a_base = a_ptr + pid_m * block_m
  b_base = b_ptr + pid_n * block_n
  acc = gl.zeros((block_n, block_m), gl.float32, mfma_layout)
  iterations: gl.constexpr = gl.cdiv(k, block_k)

  async_copy.buffer_load_to_shared(
      smem_a.index(0).slice(0, block_k // 2, 0),
      a_base,
      a_offsets_0,
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_b.index(0).slice(0, block_k // 2, 0),
      b_base,
      b_offsets_0,
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_a.index(0).slice(block_k // 2, block_k // 2, 0),
      a_base,
      a_offsets_1,
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_b.index(0).slice(block_k // 2, block_k // 2, 0),
      b_base,
      b_offsets_1,
  )
  async_copy.commit_group()
  a_base += block_k * m
  b_base += block_k * n
  async_copy.buffer_load_to_shared(
      smem_a.index(1).slice(0, block_k // 2, 0),
      a_base,
      a_offsets_0,
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_b.index(1).slice(0, block_k // 2, 0),
      b_base,
      b_offsets_0,
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_a.index(1).slice(block_k // 2, block_k // 2, 0),
      a_base,
      a_offsets_1,
  )
  async_copy.commit_group()
  async_copy.buffer_load_to_shared(
      smem_b.index(1).slice(block_k // 2, block_k // 2, 0),
      b_base,
      b_offsets_1,
  )
  async_copy.commit_group()
  a_base += block_k * m
  b_base += block_k * n

  _wait_vmem(4)
  lhs = _load_lhs_wide(
      smem_b.index(0).slice(0, block_k // 2, 0),
      lhs_raw_layout,
      dot_lhs,
  )
  rhs = _load_rhs_wide(
      smem_a.index(0).slice(0, block_k // 2, 0),
      rhs_raw_layout,
      dot_rhs,
  )
  for iteration in range(0, iterations - 1):
    global_index = iteration % 2
    local_index = 1 - global_index
    acc = mfma(lhs, rhs, acc, cd_regclass="a")
    active = iteration != iterations - 2
    async_copy.buffer_load_to_shared(
        smem_a.index(global_index).slice(0, block_k // 2, 0),
        a_base,
        a_offsets_0,
        mask=active,
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        smem_b.index(global_index).slice(0, block_k // 2, 0),
        b_base,
        b_offsets_0,
        mask=active,
    )
    async_copy.commit_group()
    lhs = _load_lhs_wide(
        smem_b.index(global_index).slice(
            block_k // 2, block_k // 2, 0
        ),
        lhs_raw_layout,
        dot_lhs,
    )
    rhs = _load_rhs_wide(
        smem_a.index(global_index).slice(
            block_k // 2, block_k // 2, 0
        ),
        rhs_raw_layout,
        dot_rhs,
    )
    acc = mfma(lhs, rhs, acc, cd_regclass="a")
    async_copy.buffer_load_to_shared(
        smem_a.index(global_index).slice(
            block_k // 2, block_k // 2, 0
        ),
        a_base,
        a_offsets_1,
        mask=active,
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        smem_b.index(global_index).slice(
            block_k // 2, block_k // 2, 0
        ),
        b_base,
        b_offsets_1,
        mask=active,
    )
    async_copy.commit_group()
    _wait_vmem(4)
    lhs = _load_lhs_wide(
        smem_b.index(local_index).slice(0, block_k // 2, 0),
        lhs_raw_layout,
        dot_lhs,
    )
    rhs = _load_rhs_wide(
        smem_a.index(local_index).slice(0, block_k // 2, 0),
        rhs_raw_layout,
        dot_rhs,
    )
    a_base += block_k * m
    b_base += block_k * n

  acc = mfma(lhs, rhs, acc, cd_regclass="a")
  lhs = _load_lhs_wide(
      smem_b.index(1).slice(block_k // 2, block_k // 2, 0),
      lhs_raw_layout,
      dot_lhs,
  )
  rhs = _load_rhs_wide(
      smem_a.index(1).slice(block_k // 2, block_k // 2, 0),
      rhs_raw_layout,
      dot_rhs,
  )
  acc = mfma(lhs, rhs, acc, cd_regclass="a")
  output = acc.to(c_ptr.dtype.element_ty)
  offs_n = gl.arange(
      0, block_n, gl.SliceLayout(1, mfma_layout)
  )
  offs_m = gl.arange(
      0, block_m, gl.SliceLayout(0, mfma_layout)
  )
  logical_n = ((offs_n & 31) << 3) | (offs_n >> 5)
  logical_m = ((offs_m & 31) << 3) | (offs_m >> 5)
  offsets = logical_n[:, None] + n * logical_m[None, :]
  base = c_ptr + pid_m * block_m * n + pid_n * block_n
  buffer_store(ptr=base, offsets=offsets, stored_value=output)
