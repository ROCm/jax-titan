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
"""Experimental gfx950 direct-to-LDS BF16 ``KM,KN`` wgrad tile."""

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import warp_pipeline_stage
from triton.experimental.gluon.language.amd.cdna4 import async_copy
from triton.experimental.gluon.language.amd.cdna4 import mfma

from jax_titan.ops.kernels.gluon_mori.a16w16_km_kn import get_pids

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 64
NUM_WARPS = 8
WARPS_M = gl.constexpr(2)
WARPS_N = gl.constexpr(4)
NUM_XCDS = 8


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
  """Computes one tile of physical ``A[K,M].T @ B[K,N]``."""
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

  # The low register and lane bases map to shared offsets 0..511. The fourth
  # register basis and the warp bases select whole, disjoint intervals.
  load_a: gl.constexpr = gl.DistributedLinearLayout(
      reg_bases=[[1, 0], [2, 0], [4, 0], [0, 4]],
      lane_bases=[
          [8, 0],
          [16, 0],
          [32, 0],
          [64, 0],
          [0, 1],
          [0, 2],
      ],
      warp_bases=[[0, 8], [0, 16], [0, 32]],
      block_bases=[],
      shape=[block_m // 2, block_k],
  )
  load_b: gl.constexpr = gl.DistributedLinearLayout(
      reg_bases=[[0, 1], [0, 2], [0, 4], [4, 0]],
      lane_bases=[
          [0, 8],
          [0, 16],
          [0, 32],
          [0, 64],
          [1, 0],
          [2, 0],
      ],
      warp_bases=[[8, 0], [16, 0], [32, 0]],
      block_bases=[],
      shape=[block_k, block_n // 2],
  )
  shared_a: gl.constexpr = gl.SwizzledSharedLayout(
      16, 1, 8, order=[0, 1]
  )
  shared_b: gl.constexpr = gl.SwizzledSharedLayout(
      16, 1, 8, order=[1, 0]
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
  async_copy.buffer_load_to_shared(
      smem_a_top.index(0), a_base, a_top_offsets
  )
  async_copy.buffer_load_to_shared(
      smem_a_bottom.index(0), a_base, a_bottom_offsets
  )
  async_copy.buffer_load_to_shared(
      smem_b_right.index(0), b_base, b_right_offsets
  )
  async_copy.commit_group()
  a_base += block_k * m
  b_base += block_k * n
  async_copy.wait_group(0)
  gl.assume(iterations > 3)

  for _ in tl.range(0, iterations - 2, 2):
    with warp_pipeline_stage("mem", priority=1):
      async_copy.buffer_load_to_shared(
          smem_b_left.index(1), b_base, b_left_offsets
      )
      async_copy.buffer_load_to_shared(
          smem_a_top.index(1), a_base, a_top_offsets
      )
      async_copy.commit_group()
      a_top = async_copy.load_shared_relaxed(smem_a_top.index(0), dot_a)
      b_left = async_copy.load_shared_relaxed(smem_b_left.index(0), dot_b)
    with warp_pipeline_stage("mfma", priority=0):
      acc_tl = mfma(a_top, b_left, acc_tl)
    with warp_pipeline_stage("mem", priority=1):
      async_copy.buffer_load_to_shared(
          smem_a_bottom.index(1), a_base, a_bottom_offsets
      )
      async_copy.buffer_load_to_shared(
          smem_b_right.index(1), b_base, b_right_offsets
      )
      async_copy.commit_group()
      b_right = async_copy.load_shared_relaxed(
          smem_b_right.index(0), dot_b
      )
    with warp_pipeline_stage("mfma", priority=0):
      acc_tr = mfma(a_top, b_right, acc_tr)
    with warp_pipeline_stage("mem", priority=1):
      a_bottom = async_copy.load_shared_relaxed(
          smem_a_bottom.index(0), dot_a
      )
    with warp_pipeline_stage("mfma", priority=0):
      acc_bl = mfma(a_bottom, b_left, acc_bl)
    with warp_pipeline_stage("mfma", priority=0):
      acc_br = mfma(a_bottom, b_right, acc_br)
    async_copy.wait_group(0)

    a_base += block_k * m
    b_base += block_k * n
    with warp_pipeline_stage("mem", priority=1):
      async_copy.buffer_load_to_shared(
          smem_b_left.index(0), b_base, b_left_offsets
      )
      async_copy.buffer_load_to_shared(
          smem_a_top.index(0), a_base, a_top_offsets
      )
      async_copy.commit_group()
      a_top = async_copy.load_shared_relaxed(smem_a_top.index(1), dot_a)
      b_left = async_copy.load_shared_relaxed(smem_b_left.index(1), dot_b)
    with warp_pipeline_stage("mfma", priority=0):
      acc_tl = mfma(a_top, b_left, acc_tl)
    with warp_pipeline_stage("mem", priority=1):
      async_copy.buffer_load_to_shared(
          smem_a_bottom.index(0), a_base, a_bottom_offsets
      )
      async_copy.buffer_load_to_shared(
          smem_b_right.index(0), b_base, b_right_offsets
      )
      async_copy.commit_group()
      b_right = async_copy.load_shared_relaxed(
          smem_b_right.index(1), dot_b
      )
    with warp_pipeline_stage("mfma", priority=0):
      acc_tr = mfma(a_top, b_right, acc_tr)
    with warp_pipeline_stage("mem", priority=1):
      a_bottom = async_copy.load_shared_relaxed(
          smem_a_bottom.index(1), dot_a
      )
    with warp_pipeline_stage("mfma", priority=0):
      acc_bl = mfma(a_bottom, b_left, acc_bl)
    with warp_pipeline_stage("mfma", priority=0):
      acc_br = mfma(a_bottom, b_right, acc_br)
    async_copy.wait_group(0)
    a_base += block_k * m
    b_base += block_k * n

  async_copy.buffer_load_to_shared(
      smem_b_left.index(1), b_base, b_left_offsets
  )
  async_copy.buffer_load_to_shared(
      smem_a_top.index(1), a_base, a_top_offsets
  )
  async_copy.commit_group()
  a_top = async_copy.load_shared_relaxed(smem_a_top.index(0), dot_a)
  b_left = async_copy.load_shared_relaxed(smem_b_left.index(0), dot_b)
  acc_tl = mfma(a_top, b_left, acc_tl)
  async_copy.buffer_load_to_shared(
      smem_a_bottom.index(1), a_base, a_bottom_offsets
  )
  async_copy.buffer_load_to_shared(
      smem_b_right.index(1), b_base, b_right_offsets
  )
  async_copy.commit_group()
  b_right = async_copy.load_shared_relaxed(smem_b_right.index(0), dot_b)
  acc_tr = mfma(a_top, b_right, acc_tr)
  a_bottom = async_copy.load_shared_relaxed(
      smem_a_bottom.index(0), dot_a
  )
  acc_bl = mfma(a_bottom, b_left, acc_bl)
  acc_br = mfma(a_bottom, b_right, acc_br)
  async_copy.wait_group(0)
  a_top = async_copy.load_shared_relaxed(smem_a_top.index(1), dot_a)
  b_left = async_copy.load_shared_relaxed(smem_b_left.index(1), dot_b)
  acc_tl = mfma(a_top, b_left, acc_tl)
  b_right = async_copy.load_shared_relaxed(smem_b_right.index(1), dot_b)
  acc_tr = mfma(a_top, b_right, acc_tr)
  a_bottom = async_copy.load_shared_relaxed(
      smem_a_bottom.index(1), dot_a
  )
  acc_bl = mfma(a_bottom, b_left, acc_bl)
  acc_br = mfma(a_bottom, b_right, acc_br)

  store_layout: gl.constexpr = gl.BlockedLayout(
      [4, 8], [4, 16], [WARPS_M, WARPS_N], [1, 0]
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
  c_tl = gl.convert_layout(
      acc_tl.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  gl.amd.cdna4.buffer_store(
      ptr=base,
      offsets=offsets,
      stored_value=c_tl,
  )
  c_bl = gl.convert_layout(
      acc_bl.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  gl.amd.cdna4.buffer_store(
      ptr=bottom,
      offsets=offsets,
      stored_value=c_bl,
  )
  c_tr = gl.convert_layout(
      acc_tr.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  gl.amd.cdna4.buffer_store(
      ptr=base + right,
      offsets=offsets,
      stored_value=c_tr,
  )
  c_br = gl.convert_layout(
      acc_br.to(c_ptr.dtype.element_ty), layout=store_layout
  )
  gl.amd.cdna4.buffer_store(
      ptr=bottom + right,
      offsets=offsets,
      stored_value=c_br,
  )
