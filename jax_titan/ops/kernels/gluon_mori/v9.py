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
"""Four-wave gfx950 BF16 ``A[K,M].T @ B[K,N]`` GEMM tile.

Derived from the intra-wave a16w16 v9 kernel
(``kernels/gemm/intra_wave/a16w16/v9_beyond_hotloop``) and the XCD-aware
``get_pids`` of ROCm/gfx950-gluon-tutorials at 32418e5. This copy loads both
operands in their stored ``KM,KN`` layouts directly into LDS, so a weight
gradient needs no transpose, and computes one explicit tile, so a persistent
kernel can loop over tiles. It has no runtime dependency on the tutorials.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna3 import buffer_store
from triton.experimental.gluon.language.amd.cdna3 import mfma
from triton.experimental.gluon.language.amd.cdna4 import async_copy

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 64
NUM_WARPS = 4
WARPS_M = gl.constexpr(2)
WARPS_N = gl.constexpr(2)
NUM_XCDS = 8


@gluon.jit
def get_pids(
    m,
    n,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    grid_mn: gl.constexpr,
    num_xcds: gl.constexpr,
    group_size_m: gl.constexpr,
    tile_id,
):
  """Maps an explicit logical tile to an XCD-local swizzled M/N tile."""
  pid = tile_id
  num_pid_m = gl.cdiv(m, block_m)
  num_pid_n = gl.cdiv(n, block_n)
  if num_xcds != 1:
    pids_per_xcd = (grid_mn + num_xcds - 1) // num_xcds
    tall_xcds = grid_mn % num_xcds
    tall_xcds = num_xcds if tall_xcds == 0 else tall_xcds
    xcd = pid % num_xcds
    local_pid = pid // num_xcds
    if xcd < tall_xcds:
      pid = xcd * pids_per_xcd + local_pid
    else:
      pid = (
          tall_xcds * pids_per_xcd
          + (xcd - tall_xcds) * (pids_per_xcd - 1)
          + local_pid
      )
  if group_size_m == 1:
    return pid // num_pid_n, pid % num_pid_n
  num_pid_in_group = group_size_m * num_pid_n
  group_id = pid // num_pid_in_group
  first_pid_m = group_id * group_size_m
  group_m = min(num_pid_m - first_pid_m, group_size_m)
  pid_m = first_pid_m + ((pid % num_pid_in_group) % group_m)
  pid_n = (pid % num_pid_in_group) // group_m
  return pid_m, pid_n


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
  """Stores one row-major ``A[K,M].T @ B[K,N]`` tile; returns its M tile."""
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
      [block_k, block_n // 2],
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
  b_left = async_copy.load_shared_relaxed(smem_b_left.index(0), dot_b)
  a_top = async_copy.load_shared_relaxed(smem_a_top.index(0), dot_a)
  gl.assume(iterations > 3)

  for _ in range(0, iterations - 2, 2):
    acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass="a")
    _wait_vmem(5)
    a_bottom = async_copy.load_shared_relaxed(
        smem_a_bottom.index(0), dot_a
    )
    async_copy.buffer_load_to_shared(
        smem_b_left.index(0), b_base, b_left_offsets
    )
    async_copy.commit_group()

    acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass="a")
    _wait_vmem(5)
    b_right = async_copy.load_shared_relaxed(
        smem_b_right.index(0), dot_b
    )
    async_copy.buffer_load_to_shared(
        smem_a_top.index(0), a_base, a_top_offsets
    )
    async_copy.commit_group()

    acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass="a")
    _wait_vmem(5)
    b_left = async_copy.load_shared_relaxed(smem_b_left.index(1), dot_b)
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(0), a_base, a_bottom_offsets
    )
    async_copy.commit_group()

    acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass="a")
    _wait_vmem(5)
    a_top = async_copy.load_shared_relaxed(smem_a_top.index(1), dot_a)
    async_copy.buffer_load_to_shared(
        smem_b_right.index(0), b_base, b_right_offsets
    )
    async_copy.commit_group()

    acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass="a")
    _wait_vmem(5)
    a_bottom = async_copy.load_shared_relaxed(
        smem_a_bottom.index(1), dot_a
    )
    async_copy.buffer_load_to_shared(
        smem_b_left.index(1), b_base, b_left_next
    )
    async_copy.commit_group()

    acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass="a")
    _wait_vmem(5)
    b_right = async_copy.load_shared_relaxed(
        smem_b_right.index(1), dot_b
    )
    async_copy.buffer_load_to_shared(
        smem_a_top.index(1), a_base, a_top_next
    )
    async_copy.commit_group()

    acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass="a")
    _wait_vmem(5)
    b_left = async_copy.load_shared_relaxed(smem_b_left.index(0), dot_b)
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(1), a_base, a_bottom_next
    )
    async_copy.commit_group()

    acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass="a")
    _wait_vmem(5)
    a_top = async_copy.load_shared_relaxed(smem_a_top.index(0), dot_a)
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
  offsets = n * offs_cm[:, None] + offs_cn[None, :]
  base = c_ptr + pid_m * block_m * n + pid_n * block_n
  bottom = base + (block_m // 2) * n
  right = block_n // 2

  acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass="a")
  _wait_vmem(5)
  local_index = (iterations - 2) % 2
  a_bottom = async_copy.load_shared_relaxed(
      smem_a_bottom.index(local_index), dot_a
  )
  acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass="a")
  _wait_vmem(4)
  b_right = async_copy.load_shared_relaxed(
      smem_b_right.index(local_index), dot_b
  )
  acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass="a")
  _wait_vmem(3)
  global_index = 1 - local_index
  b_left = async_copy.load_shared_relaxed(
      smem_b_left.index(global_index), dot_b
  )
  acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass="a")
  _wait_vmem(2)
  a_top = async_copy.load_shared_relaxed(
      smem_a_top.index(global_index), dot_a
  )

  acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass="a")
  _wait_vmem(1)
  a_bottom = async_copy.load_shared_relaxed(
      smem_a_bottom.index(global_index), dot_a
  )
  acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass="a")
  _wait_vmem(0)
  b_right = async_copy.load_shared_relaxed(
      smem_b_right.index(global_index), dot_b
  )
  c_tl = gl.convert_layout(
      acc_tl.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  buffer_store(ptr=base, offsets=offsets, stored_value=c_tl)
  acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass="a")
  c_bl = gl.convert_layout(
      acc_bl.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  buffer_store(ptr=bottom, offsets=offsets, stored_value=c_bl)
  acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass="a")
  c_tr = gl.convert_layout(
      acc_tr.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  buffer_store(ptr=base + right, offsets=offsets, stored_value=c_tr)
  c_br = gl.convert_layout(
      acc_br.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  buffer_store(ptr=bottom + right, offsets=offsets, stored_value=c_br)
  return pid_m
