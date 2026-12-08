"""Full-panel gfx950 BF16 ``KM,KN`` version-4 layout experiment.

The physical operands stay in their source ``[K,M]`` and ``[K,N]`` layouts.
Each producer copies a complete row-major K64 panel directly from global
memory to LDS. The consumer computes ``B.T @ A`` and writes its transpose.
Variant zero loads the version-4 operands directly. Variant one diagnoses the
otherwise hidden shared-memory relayout required to obtain b128 LDS reads.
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
WARPS_N = gl.constexpr(2)
WARPS_M = gl.constexpr(2)


@gluon.jit
def _get_pids(
    m,
    n,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    grid_mn: gl.constexpr,
    num_xcds: gl.constexpr,
    group_size_m: gl.constexpr,
    tile_id,
):
  num_pid_m = gl.cdiv(m, block_m)
  num_pid_n = gl.cdiv(n, block_n)
  pid = tile_id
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
  if depth == 6:
    gl.inline_asm("s_waitcnt vmcnt(24);", is_pure=False)
  elif depth == 4:
    gl.inline_asm("s_waitcnt vmcnt(16);", is_pure=False)
  elif depth == 2:
    gl.inline_asm("s_waitcnt vmcnt(8);", is_pure=False)
  else:
    gl.inline_asm("s_waitcnt vmcnt(0);", is_pure=False)
  gl.barrier()


@gluon.constexpr_function
def _make_layouts(block_m: int, block_n: int, block_k: int):
  load_half = gl.DistributedLinearLayout(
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
      version=4,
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
  return (
      load_half,
      shared_panel,
      mfma_layout,
      dot_lhs,
      dot_rhs,
      lhs_raw,
      rhs_raw,
  )


@gluon.jit
def _load_lhs(
    view,
    raw_layout: gl.constexpr,
    dot_layout: gl.constexpr,
    use_raw_layout: gl.constexpr,
):
  if use_raw_layout:
    raw = async_copy.load_shared_relaxed(
        view.permute([1, 0]), raw_layout
    )
    return gl.convert_layout(raw, dot_layout)
  return async_copy.load_shared_relaxed(
      view.permute([1, 0]), dot_layout
  )


@gluon.jit
def _load_rhs(
    view,
    raw_layout: gl.constexpr,
    dot_layout: gl.constexpr,
    use_raw_layout: gl.constexpr,
):
  if use_raw_layout:
    raw = async_copy.load_shared_relaxed(view, raw_layout)
    return gl.convert_layout(raw, dot_layout)
  return async_copy.load_shared_relaxed(view, dot_layout)


@gluon.jit
def _copy_half(destination, base, offsets):
  async_copy.buffer_load_to_shared(destination, base, offsets)
  async_copy.commit_group()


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
  """Computes a full ``256x256x64`` tile as ``(B.T @ A).T``."""
  layouts: gl.constexpr = _make_layouts(block_m, block_n, block_k)
  load_half: gl.constexpr = layouts[0]
  shared_panel: gl.constexpr = layouts[1]
  mfma_layout: gl.constexpr = layouts[2]
  dot_lhs: gl.constexpr = layouts[3]
  dot_rhs: gl.constexpr = layouts[4]
  lhs_raw: gl.constexpr = layouts[5]
  rhs_raw: gl.constexpr = layouts[6]
  use_raw_layout: gl.constexpr = layout_variant == 1

  pid_m, pid_n = _get_pids(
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

  _wait_vmem(6)
  lhs = _load_lhs(
      smem_b.index(0).slice(0, block_k // 2, 0),
      lhs_raw,
      dot_lhs,
      use_raw_layout,
  )
  rhs = _load_rhs(
      smem_a.index(0).slice(0, block_k // 2, 0),
      rhs_raw,
      dot_rhs,
      use_raw_layout,
  )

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
    _wait_vmem(6)
    lhs = _load_lhs(
        smem_b.index(current).slice(
            block_k // 2, block_k // 2, 0
        ),
        lhs_raw,
        dot_lhs,
        use_raw_layout,
    )
    rhs = _load_rhs(
        smem_a.index(current).slice(
            block_k // 2, block_k // 2, 0
        ),
        rhs_raw,
        dot_rhs,
        use_raw_layout,
    )
    acc = mfma(lhs, rhs, acc, cd_regclass="a")
    _copy_half(
        smem_a.index(current).slice(
            block_k // 2, block_k // 2, 0
        ),
        a_base,
        a_offsets_1,
    )
    _copy_half(
        smem_b.index(current).slice(
            block_k // 2, block_k // 2, 0
        ),
        b_base,
        b_offsets_1,
    )
    _wait_vmem(6)
    lhs = _load_lhs(
        smem_b.index(following).slice(0, block_k // 2, 0),
        lhs_raw,
        dot_lhs,
        use_raw_layout,
    )
    rhs = _load_rhs(
        smem_a.index(following).slice(0, block_k // 2, 0),
        rhs_raw,
        dot_rhs,
        use_raw_layout,
    )
    a_base += block_k * m
    b_base += block_k * n

  first_stage: gl.constexpr = (iterations - 2) % 2
  second_stage: gl.constexpr = 1 - first_stage
  acc = mfma(lhs, rhs, acc, cd_regclass="a")
  _wait_vmem(4)
  lhs = _load_lhs(
      smem_b.index(first_stage).slice(
          block_k // 2, block_k // 2, 0
      ),
      lhs_raw,
      dot_lhs,
      use_raw_layout,
  )
  rhs = _load_rhs(
      smem_a.index(first_stage).slice(
          block_k // 2, block_k // 2, 0
      ),
      rhs_raw,
      dot_rhs,
      use_raw_layout,
  )
  acc = mfma(lhs, rhs, acc, cd_regclass="a")
  _wait_vmem(2)
  lhs = _load_lhs(
      smem_b.index(second_stage).slice(0, block_k // 2, 0),
      lhs_raw,
      dot_lhs,
      use_raw_layout,
  )
  rhs = _load_rhs(
      smem_a.index(second_stage).slice(0, block_k // 2, 0),
      rhs_raw,
      dot_rhs,
      use_raw_layout,
  )
  acc = mfma(lhs, rhs, acc, cd_regclass="a")
  _wait_vmem(0)
  lhs = _load_lhs(
      smem_b.index(second_stage).slice(
          block_k // 2, block_k // 2, 0
      ),
      lhs_raw,
      dot_lhs,
      use_raw_layout,
  )
  rhs = _load_rhs(
      smem_a.index(second_stage).slice(
          block_k // 2, block_k // 2, 0
      ),
      rhs_raw,
      dot_rhs,
      use_raw_layout,
  )
  acc = mfma(lhs, rhs, acc, cd_regclass="a")

  offs_n = gl.arange(0, block_n, gl.SliceLayout(1, mfma_layout))
  offs_m = gl.arange(0, block_m, gl.SliceLayout(0, mfma_layout))
  offsets = offs_n[:, None] + n * offs_m[None, :]
  base = c_ptr + pid_m * block_m * n + pid_n * block_n
  buffer_store(
      ptr=base,
      offsets=offsets,
      stored_value=acc.to(c_ptr.dtype.element_ty),
  )
