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
"""Structured full-panel BF16 ``KM,KN`` weight-gradient experiment."""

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


@gluon.constexpr_function
def _make_layouts(block_m: int, block_n: int, block_k: int):
  load_half = gl.DistributedLinearLayout(
      reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0], [16, 0]],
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
  shared_panel = gl.PaddedSharedLayout(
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
  mfma_layout = gl.amd.AMDMFMALayout(
      version=5,
      instr_shape=[16, 16, 32],
      transposed=False,
      warps_per_cta=[WARPS_N, WARPS_M],
  )
  dot_lhs = gl.DotOperandLayout(
      operand_index=0, parent=mfma_layout, k_width=8
  )
  dot_rhs = gl.DotOperandLayout(
      operand_index=1, parent=mfma_layout, k_width=8
  )
  lhs_raw = gl.DistributedLinearLayout(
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
  rhs_raw = gl.DistributedLinearLayout(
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
  return load_half, shared_panel, mfma_layout, dot_lhs, dot_rhs, lhs_raw, rhs_raw


@gluon.jit
def _load_lhs(
    view,
    raw_layout: gl.constexpr,
    dot_layout: gl.constexpr,
):
  raw = async_copy.load_shared_relaxed(
      view.permute([1, 0]), raw_layout
  )
  return gl.convert_layout(raw, dot_layout)


@gluon.jit
def _load_rhs(
    view,
    raw_layout: gl.constexpr,
    dot_layout: gl.constexpr,
):
  raw = async_copy.load_shared_relaxed(view, raw_layout)
  return gl.convert_layout(raw, dot_layout)


@gluon.jit
def _copy_half(destination, base, offsets):
  async_copy.buffer_load_to_shared(destination, base, offsets)
  async_copy.commit_group()


@gluon.jit
def _store_quadrant(
    acc,
    c_ptr,
    n: gl.constexpr,
    half_n: gl.constexpr,
    half_m: gl.constexpr,
    offset_n: gl.constexpr,
    offset_m: gl.constexpr,
    mfma_layout: gl.constexpr,
):
  quadrant = gl.amd.slice(
      acc, [half_n, half_m], [offset_n, offset_m]
  )
  offs_n = gl.arange(
      0, half_n, gl.SliceLayout(1, mfma_layout)
  )
  offs_m = gl.arange(
      0, half_m, gl.SliceLayout(0, mfma_layout)
  )
  canonical_n = offs_n + offset_n
  canonical_m = offs_m + offset_m
  logical_n = ((canonical_n & 31) << 3) | (canonical_n >> 5)
  logical_m = ((canonical_m & 31) << 3) | (canonical_m >> 5)
  offsets = logical_n[:, None] + n * logical_m[None, :]
  buffer_store(
      ptr=c_ptr,
      offsets=offsets,
      stored_value=quadrant.to(c_ptr.dtype.element_ty),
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
    tile_id,
):
  """Computes one full-panel tile as ``(B.T @ A).T``."""
  layouts: gl.constexpr = _make_layouts(block_m, block_n, block_k)
  load_half: gl.constexpr = layouts[0]
  shared_panel: gl.constexpr = layouts[1]
  mfma_layout: gl.constexpr = layouts[2]
  dot_lhs: gl.constexpr = layouts[3]
  dot_rhs: gl.constexpr = layouts[4]
  lhs_raw: gl.constexpr = layouts[5]
  rhs_raw: gl.constexpr = layouts[6]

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
  smem_a = gl.allocate_shared_memory(
      a_ptr.dtype.element_ty, [2, block_k, block_m], shared_panel
  )
  smem_b = gl.allocate_shared_memory(
      b_ptr.dtype.element_ty, [2, block_k, block_n], shared_panel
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

  # Prologue: two K64 panels, four K32 copy groups per panel.
  for stage in gl.static_range(2):
    step_a = stage * block_k * m
    step_b = stage * block_k * n
    _copy_half(
        smem_a.index(stage).slice(0, block_k // 2, 0),
        a_base,
        a_offsets_0 + step_a,
    )
    _copy_half(
        smem_b.index(stage).slice(0, block_k // 2, 0),
        b_base,
        b_offsets_0 + step_b,
    )
    _copy_half(
        smem_a.index(stage).slice(block_k // 2, block_k // 2, 0),
        a_base,
        a_offsets_1 + step_a,
    )
    _copy_half(
        smem_b.index(stage).slice(block_k // 2, block_k // 2, 0),
        b_base,
        b_offsets_1 + step_b,
    )
  a_base += 2 * block_k * m
  b_base += 2 * block_k * n

  async_copy.wait_group(6)
  lhs = _load_lhs(
      smem_b.index(0).slice(0, block_k // 2, 0), lhs_raw, dot_lhs
  )
  rhs = _load_rhs(
      smem_a.index(0).slice(0, block_k // 2, 0), rhs_raw, dot_rhs
  )

  # Rolling loop: compute K0, refill K0, compute K1, refill K1.
  for iteration in range(0, iterations - 2):
    current = iteration % 2
    following = 1 - current
    acc = mfma(lhs, rhs, acc, cd_regclass="a")
    _copy_half(
        smem_a.index(current).slice(0, block_k // 2, 0),
        a_base,
        a_offsets_0,
    )
    _copy_half(
        smem_b.index(current).slice(0, block_k // 2, 0),
        b_base,
        b_offsets_0,
    )
    async_copy.wait_group(6)
    lhs = _load_lhs(
        smem_b.index(current).slice(block_k // 2, block_k // 2, 0),
        lhs_raw,
        dot_lhs,
    )
    rhs = _load_rhs(
        smem_a.index(current).slice(block_k // 2, block_k // 2, 0),
        rhs_raw,
        dot_rhs,
    )
    acc = mfma(lhs, rhs, acc, cd_regclass="a")
    _copy_half(
        smem_a.index(current).slice(block_k // 2, block_k // 2, 0),
        a_base,
        a_offsets_1,
    )
    _copy_half(
        smem_b.index(current).slice(block_k // 2, block_k // 2, 0),
        b_base,
        b_offsets_1,
    )
    async_copy.wait_group(6)
    lhs = _load_lhs(
        smem_b.index(following).slice(0, block_k // 2, 0),
        lhs_raw,
        dot_lhs,
    )
    rhs = _load_rhs(
        smem_a.index(following).slice(0, block_k // 2, 0),
        rhs_raw,
        dot_rhs,
    )
    a_base += block_k * m
    b_base += block_k * n

  # Drain the final two K64 panels without issuing masked global loads.
  first_stage: gl.constexpr = (iterations - 2) % 2
  second_stage: gl.constexpr = 1 - first_stage
  acc = mfma(lhs, rhs, acc, cd_regclass="a")
  async_copy.wait_group(4)
  lhs = _load_lhs(
      smem_b.index(first_stage).slice(block_k // 2, block_k // 2, 0),
      lhs_raw,
      dot_lhs,
  )
  rhs = _load_rhs(
      smem_a.index(first_stage).slice(block_k // 2, block_k // 2, 0),
      rhs_raw,
      dot_rhs,
  )
  acc = mfma(lhs, rhs, acc, cd_regclass="a")
  async_copy.wait_group(2)
  lhs = _load_lhs(
      smem_b.index(second_stage).slice(0, block_k // 2, 0),
      lhs_raw,
      dot_lhs,
  )
  rhs = _load_rhs(
      smem_a.index(second_stage).slice(0, block_k // 2, 0),
      rhs_raw,
      dot_rhs,
  )
  acc = mfma(lhs, rhs, acc, cd_regclass="a")
  async_copy.wait_group(0)
  lhs = _load_lhs(
      smem_b.index(second_stage).slice(
          block_k // 2, block_k // 2, 0
      ),
      lhs_raw,
      dot_lhs,
  )
  rhs = _load_rhs(
      smem_a.index(second_stage).slice(
          block_k // 2, block_k // 2, 0
      ),
      rhs_raw,
      dot_rhs,
  )
  acc = mfma(lhs, rhs, acc, cd_regclass="a")

  # Epilogue: convert and store one quadrant at a time to bound live VGPRs.
  base = c_ptr + pid_m * block_m * n + pid_n * block_n
  half_n: gl.constexpr = block_n // 2
  half_m: gl.constexpr = block_m // 2
  _store_quadrant(acc, base, n, half_n, half_m, 0, 0, mfma_layout)
  _store_quadrant(
      acc, base, n, half_n, half_m, half_n, 0, mfma_layout
  )
  _store_quadrant(
      acc, base, n, half_n, half_m, 0, half_m, mfma_layout
  )
  _store_quadrant(
      acc, base, n, half_n, half_m, half_n, half_m, mfma_layout
  )
