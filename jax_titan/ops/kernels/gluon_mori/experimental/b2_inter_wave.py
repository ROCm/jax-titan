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
"""Frozen production-B2 eight-wave ``KM,KN`` comparison tile.

Derived from gfx950-gluon-tutorials commit c43c42f, whose gfx942 inter-wave
kernel was reconstructed for JAX-Titan's native activation-gradient layouts.
This production copy contains device code only: no PyTorch host wrapper and no
runtime dependency on the tutorial repository.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import warp_pipeline_stage
from triton.experimental.gluon.language.amd.cdna3 import (
    buffer_load,
    buffer_store,
    mfma,
)

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 64
NUM_WARPS = 8
WARPS_M = 2
WARPS_N = 4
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
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    grid_mn: gl.constexpr,
    num_xcds: gl.constexpr,
    group_size_m: gl.constexpr,
    tile_id,
):
  """Computes one BF16 tile of physical ``A[K,M].T @ B[K,N]``."""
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
      reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8]],
      lane_bases=[
          [16, 0],
          [32, 0],
          [64, 0],
          [128, 0],
          [0, 16],
          [0, 32],
      ],
      warp_bases=[[0, 1], [0, 2], [0, 4]],
      block_bases=[],
      shape=[block_m, block_k],
  )
  load_b: gl.constexpr = gl.DistributedLinearLayout(
      reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [8, 0]],
      lane_bases=[
          [0, 16],
          [0, 32],
          [0, 64],
          [0, 128],
          [16, 0],
          [32, 0],
      ],
      warp_bases=[[1, 0], [2, 0], [4, 0]],
      block_bases=[],
      shape=[block_k, block_n],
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
      transposed=True,
      warps_per_cta=[warps_m, warps_n],
  )
  dot_a: gl.constexpr = gl.DotOperandLayout(
      operand_index=0, parent=mfma_layout, k_width=8
  )
  dot_b: gl.constexpr = gl.DotOperandLayout(
      operand_index=1, parent=mfma_layout, k_width=8
  )
  smem_a = gl.allocate_shared_memory(
      a_ptr.dtype.element_ty, [block_m, block_k], shared_a
  )
  smem_b = gl.allocate_shared_memory(
      b_ptr.dtype.element_ty, [block_k, block_n], shared_b
  )
  offs_am = gl.arange(0, block_m, gl.SliceLayout(1, load_a))
  offs_ak = gl.arange(0, block_k, gl.SliceLayout(0, load_a))
  offs_bn = gl.arange(0, block_n, gl.SliceLayout(0, load_b))
  offs_bk = gl.arange(0, block_k, gl.SliceLayout(1, load_b))
  a_base = a_ptr + pid_m * block_m
  b_base = b_ptr + pid_n * block_n
  a_offsets = offs_am[:, None] + offs_ak[None, :] * m
  b_offsets = offs_bk[:, None] * n + offs_bn[None, :]
  acc_tl = gl.zeros(
      (block_m // 2, block_n // 2), gl.float32, mfma_layout
  )
  acc_tr = gl.zeros(
      (block_m // 2, block_n // 2), gl.float32, mfma_layout
  )
  acc_bl = gl.zeros(
      (block_m // 2, block_n // 2), gl.float32, mfma_layout
  )
  acc_br = gl.zeros(
      (block_m // 2, block_n // 2), gl.float32, mfma_layout
  )
  iterations: gl.constexpr = gl.cdiv(k, block_k)
  gl.assume(iterations > 1)
  global_b = buffer_load(ptr=b_base, offsets=b_offsets)
  global_a = buffer_load(ptr=a_base, offsets=a_offsets)
  a_base += block_k * m
  b_base += block_k * n
  smem_b.store(global_b)
  smem_a.store(global_a)
  b_left = smem_b.slice(0, block_n // 2, 1).load(dot_b)
  for _ in range(0, iterations - 1):
    with warp_pipeline_stage("mem", priority=1):
      global_b = buffer_load(ptr=b_base, offsets=b_offsets)
      a_top = smem_a.slice(0, block_m // 2, 0).load(dot_a)
    with warp_pipeline_stage("mfma", priority=0):
      acc_tl = mfma(a_top, b_left, acc_tl)
    with warp_pipeline_stage("mem", priority=1):
      global_a = buffer_load(ptr=a_base, offsets=a_offsets)
      b_right = smem_b.slice(
          block_n // 2, block_n // 2, 1
      ).load(dot_b)
    with warp_pipeline_stage("mfma", priority=0):
      acc_tr = mfma(a_top, b_right, acc_tr)
    with warp_pipeline_stage("mem", priority=1):
      a_bottom = smem_a.slice(
          block_m // 2, block_m // 2, 0
      ).load(dot_a)
      smem_b.store(global_b)
    with warp_pipeline_stage("mfma", priority=0):
      acc_bl = mfma(a_bottom, b_left, acc_bl)
    with warp_pipeline_stage("mem", priority=1):
      b_left = smem_b.slice(0, block_n // 2, 1).load(dot_b)
      smem_a.store(global_a)
      a_base += block_k * m
      b_base += block_k * n
    with warp_pipeline_stage("mfma", priority=0):
      acc_br = mfma(a_bottom, b_right, acc_br)
  a_top = smem_a.slice(0, block_m // 2, 0).load(dot_a)
  acc_tl = mfma(a_top, b_left, acc_tl)
  b_right = smem_b.slice(block_n // 2, block_n // 2, 1).load(dot_b)
  acc_tr = mfma(a_top, b_right, acc_tr)
  a_bottom = smem_a.slice(block_m // 2, block_m // 2, 0).load(dot_a)
  acc_bl = mfma(a_bottom, b_left, acc_bl)
  acc_br = mfma(a_bottom, b_right, acc_br)
  offs_cm = gl.arange(0, block_m // 2, gl.SliceLayout(1, mfma_layout))
  offs_cn = gl.arange(0, block_n // 2, gl.SliceLayout(0, mfma_layout))
  offsets = n * offs_cm[:, None] + offs_cn[None, :]
  base = c_ptr + pid_m * block_m * n + pid_n * block_n
  bottom = base + (block_m // 2) * n
  right = (block_n // 2)
  buffer_store(
      ptr=base,
      offsets=offsets,
      stored_value=acc_tl.to(c_ptr.dtype.element_ty),
  )
  buffer_store(
      ptr=bottom,
      offsets=offsets,
      stored_value=acc_bl.to(c_ptr.dtype.element_ty),
  )
  buffer_store(
      ptr=base + right,
      offsets=offsets,
      stored_value=acc_tr.to(c_ptr.dtype.element_ty),
  )
  buffer_store(
      ptr=bottom + right,
      offsets=offsets,
      stored_value=acc_br.to(c_ptr.dtype.element_ty),
  )
