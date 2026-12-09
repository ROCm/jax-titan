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
"""High-level four-wave gfx950 BF16 ``KM,KN`` v9 experiment.

Derived from the intra-wave a16w16 v9 device body in
gfx950-gluon-tutorials commit c43c42f. The native ``KM,KN`` layouts come from
that branch's fa494ca specialization. This JAX-Titan-owned copy has no runtime
dependency on the tutorial repository.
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
    tile_major: gl.constexpr = False,
    publish: gl.constexpr = False,
    publish_offset: gl.constexpr = 0,
    publish_groups_per_row: gl.constexpr = 0,
    publish_tiles_per_group: gl.constexpr = 0,
    eight_waves: gl.constexpr = False,
):
  """Computes one row- or tile-major ``A[K,M].T @ B[K,N]`` tile."""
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
  if eight_waves:
    load_a: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [0, 4]],
        lane_bases=[
            [8, 0],
            [16, 0],
            [32, 0],
            [64, 0],
            [0, 16],
            [0, 32],
        ],
        warp_bases=[[0, 1], [0, 2], [0, 8]],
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
  else:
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
  if eight_waves:
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=False,
        warps_per_cta=[2, 4],
    )
  else:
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
  acc_regclass: gl.constexpr = "a"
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
    acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass=acc_regclass)
    _wait_vmem(5)
    a_bottom = async_copy.load_shared_relaxed(
        smem_a_bottom.index(0), dot_a
    )
    async_copy.buffer_load_to_shared(
        smem_b_left.index(0), b_base, b_left_offsets
    )
    async_copy.commit_group()

    acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass=acc_regclass)
    _wait_vmem(5)
    b_right = async_copy.load_shared_relaxed(
        smem_b_right.index(0), dot_b
    )
    async_copy.buffer_load_to_shared(
        smem_a_top.index(0), a_base, a_top_offsets
    )
    async_copy.commit_group()

    acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass=acc_regclass)
    _wait_vmem(5)
    b_left = async_copy.load_shared_relaxed(smem_b_left.index(1), dot_b)
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(0), a_base, a_bottom_offsets
    )
    async_copy.commit_group()

    acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass=acc_regclass)
    _wait_vmem(5)
    a_top = async_copy.load_shared_relaxed(smem_a_top.index(1), dot_a)
    async_copy.buffer_load_to_shared(
        smem_b_right.index(0), b_base, b_right_offsets
    )
    async_copy.commit_group()

    acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass=acc_regclass)
    _wait_vmem(5)
    a_bottom = async_copy.load_shared_relaxed(
        smem_a_bottom.index(1), dot_a
    )
    async_copy.buffer_load_to_shared(
        smem_b_left.index(1), b_base, b_left_next
    )
    async_copy.commit_group()

    acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass=acc_regclass)
    _wait_vmem(5)
    b_right = async_copy.load_shared_relaxed(
        smem_b_right.index(1), dot_b
    )
    async_copy.buffer_load_to_shared(
        smem_a_top.index(1), a_base, a_top_next
    )
    async_copy.commit_group()

    acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass=acc_regclass)
    _wait_vmem(5)
    b_left = async_copy.load_shared_relaxed(smem_b_left.index(0), dot_b)
    async_copy.buffer_load_to_shared(
        smem_a_bottom.index(1), a_base, a_bottom_next
    )
    async_copy.commit_group()

    acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass=acc_regclass)
    _wait_vmem(5)
    a_top = async_copy.load_shared_relaxed(smem_a_top.index(0), dot_a)
    async_copy.buffer_load_to_shared(
        smem_b_right.index(1), b_base, b_right_next
    )
    async_copy.commit_group()
    a_base += block_k * m * 2
    b_base += block_k * n * 2

  if eight_waves:
    offs_cm = gl.arange(
        0, block_m // 2, gl.SliceLayout(1, mfma_layout)
    )
    offs_cn = gl.arange(
        0, block_n // 2, gl.SliceLayout(0, mfma_layout)
    )
  else:
    store_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [4, 16], [4, 1], [1, 0]
    )
    offs_cm = gl.arange(
        0, block_m // 2, gl.SliceLayout(1, store_layout)
    )
    offs_cn = gl.arange(
        0, block_n // 2, gl.SliceLayout(0, store_layout)
    )
  if tile_major:
    num_pid_n: gl.constexpr = gl.cdiv(n, block_n)
    offsets = block_n * offs_cm[:, None] + offs_cn[None, :]
    base = (
        c_ptr
        + (pid_m * num_pid_n + pid_n) * block_m * block_n
    )
    bottom = base + (block_m // 2) * block_n
  else:
    offsets = n * offs_cm[:, None] + offs_cn[None, :]
    base = c_ptr + pid_m * block_m * n + pid_n * block_n
    bottom = base + (block_m // 2) * n
  right = block_n // 2

  acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass=acc_regclass)
  _wait_vmem(5)
  local_index = (iterations - 2) % 2
  a_bottom = async_copy.load_shared_relaxed(
      smem_a_bottom.index(local_index), dot_a
  )
  acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass=acc_regclass)
  _wait_vmem(4)
  b_right = async_copy.load_shared_relaxed(
      smem_b_right.index(local_index), dot_b
  )
  acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass=acc_regclass)
  _wait_vmem(3)
  global_index = 1 - local_index
  b_left = async_copy.load_shared_relaxed(
      smem_b_left.index(global_index), dot_b
  )
  acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass=acc_regclass)
  _wait_vmem(2)
  a_top = async_copy.load_shared_relaxed(
      smem_a_top.index(global_index), dot_a
  )

  acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass=acc_regclass)
  _wait_vmem(1)
  a_bottom = async_copy.load_shared_relaxed(
      smem_a_bottom.index(global_index), dot_a
  )
  acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass=acc_regclass)
  _wait_vmem(0)
  b_right = async_copy.load_shared_relaxed(
      smem_b_right.index(global_index), dot_b
  )
  if eight_waves:
    acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass=acc_regclass)
    acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass=acc_regclass)
    epilogue_shared: gl.constexpr = gl.PaddedSharedLayout(
        [[512, 16]],
        [
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
            [32, 0],
            [64, 0],
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
        ],
        [],
        [block_m // 2, block_n // 2],
    )
    epilogue = smem_a_top.reinterpret(
        shape=[block_m // 2, block_n // 2],
        layout=epilogue_shared,
    )
    epilogue_store: gl.constexpr = gl.BlockedLayout(
        [1, 8], [4, 16], [8, 1], [1, 0]
    )
    store_m = gl.arange(
        0, block_m // 2, gl.SliceLayout(1, epilogue_store)
    )
    store_n = gl.arange(
        0, block_n // 2, gl.SliceLayout(0, epilogue_store)
    )
    if tile_major:
      store_offsets = (
          block_n * store_m[:, None] + store_n[None, :]
      )
    else:
      store_offsets = n * store_m[:, None] + store_n[None, :]

    epilogue.store(acc_tl.to(c_ptr.dtype.element_ty))
    gl.barrier()
    buffer_store(
        ptr=base,
        offsets=store_offsets,
        stored_value=epilogue.load(epilogue_store),
    )
    gl.barrier()
    epilogue.store(acc_bl.to(c_ptr.dtype.element_ty))
    gl.barrier()
    buffer_store(
        ptr=bottom,
        offsets=store_offsets,
        stored_value=epilogue.load(epilogue_store),
    )
    gl.barrier()
    epilogue.store(acc_tr.to(c_ptr.dtype.element_ty))
    gl.barrier()
    buffer_store(
        ptr=base + right,
        offsets=store_offsets,
        stored_value=epilogue.load(epilogue_store),
    )
    gl.barrier()
    epilogue.store(acc_br.to(c_ptr.dtype.element_ty))
    gl.barrier()
    buffer_store(
        ptr=bottom + right,
        offsets=store_offsets,
        stored_value=epilogue.load(epilogue_store),
    )
  else:
    c_tl = gl.convert_layout(
        acc_tl.to(c_ptr.dtype.element_ty), layout=store_layout
    )
    buffer_store(ptr=base, offsets=offsets, stored_value=c_tl)
    acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass=acc_regclass)
    c_bl = gl.convert_layout(
        acc_bl.to(c_ptr.dtype.element_ty), layout=store_layout
    )
    buffer_store(ptr=bottom, offsets=offsets, stored_value=c_bl)
    acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass=acc_regclass)
    c_tr = gl.convert_layout(
        acc_tr.to(c_ptr.dtype.element_ty), layout=store_layout
    )
    buffer_store(ptr=base + right, offsets=offsets, stored_value=c_tr)
    c_br = gl.convert_layout(
        acc_br.to(c_ptr.dtype.element_ty), layout=store_layout
    )
    buffer_store(ptr=bottom + right, offsets=offsets, stored_value=c_br)
  if publish:
    gl.barrier()
    publish_m, publish_n = get_pids(
        m,
        n,
        block_m,
        block_n,
        grid_mn,
        num_xcds,
        group_size_m,
        tile_id,
    )
    publication_group = (
        publish_m * publish_groups_per_row
        + publish_n // publish_tiles_per_group
    )
    publish_ptr = (
        c_ptr.to(gl.uint64, bitcast=True) + publish_offset
    ).to(gl.pointer_type(gl.uint32), bitcast=True)
    gl.atomic_add(
        publish_ptr + publication_group,
        1,
        sem="release",
        scope="sys",
    )
  return pid_m
