"""MORI CCO resources and the shape-gated Gluon FSDP weight gradient."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_titan import ops
from jax_titan import parallel
from jax_titan.ops import registry


@pytest.fixture(autouse=True)
def _reset_ops():
  registry.reset_selections()
  ops.set_policy("")
  yield
  ops.set_policy("")


def test_mori_gluon_falls_back_without_an_fsdp_runtime():
  ops.set_policy("swiglu=mori_gluon")
  x = jnp.ones((2, 8), jnp.bfloat16)
  weights = (
      jnp.ones((8, 16), jnp.bfloat16),
      jnp.ones((8, 16), jnp.bfloat16),
      jnp.ones((16, 8), jnp.bfloat16),
  )
  np.testing.assert_allclose(
      ops.swiglu(x, *weights), ops.native.swiglu(x, *weights)
  )
  [selection] = ops.selections()
  assert selection.provider == "native"
  assert selection.skipped[0][0] == "mori_gluon"


def test_mori_plan_selection(monkeypatch):
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  assert mori.resolve_plan("balanced") == mori.PLANS["balanced"]
  monkeypatch.setenv("JAX_TITAN_MORI_PLAN", "eco")
  assert mori.resolve_plan("aggressive") == mori.PLANS["eco"]
  monkeypatch.delenv("JAX_TITAN_MORI_PLAN")
  with pytest.raises(ValueError, match="unknown MORI plan"):
    mori.resolve_plan("missing")
  for ratio, expected in (
      (1.0, "b2"),
      (0.9, "b2"),
      (0.7, "b2"),
      (None, "b2"),
  ):
    monkeypatch.setattr(
        mori, "_power_cap_ratio", lambda ratio=ratio: ratio
    )
    assert mori.resolve_plan() == mori.PLANS[expected]


def test_mori_production_wgrad_category():
  from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  problem = wgrad.GATE_UP_B2.problem
  assert problem.local_k == 8192
  assert problem.grid_mn == 896
  assert problem.rows_per_rank == 512
  assert problem.m_tiles_per_band == 2
  assert problem.tiles_per_band == 112
  assert problem.band_elements == 7_340_032
  assert problem.band_bytes == 14_680_064
  assert problem.required_arena_bytes < problem.arena_bytes
  assert wgrad.GATE_UP_B2.plan.workers == 248
  assert "gk65536:m4096:n14336" in wgrad.GATE_UP_B2.fingerprint
  assert mori.runtime_arena_bytes(mori.PLANS["b2"]) == 128 * 1024 * 1024
  assert (
      mori.runtime_arena_bytes(mori.PLANS["v9_fused"])
      == 256 * 1024 * 1024
  )
  assert (
      mori.runtime_arena_bytes(mori.PLANS["v9_async"])
      == 256 * 1024 * 1024
  )
  assert (
      mori.runtime_arena_bytes(mori.PLANS["v9_async_2call"])
      == 128 * 1024 * 1024
  )
  assert (
      mori.runtime_arena_bytes(mori.PLANS["v9_split_stream"])
      == 128 * 1024 * 1024
  )
  assert (
      mori.runtime_arena_bytes(mori.PLANS["v9_epilogue"])
      == 128 * 1024 * 1024
  )
  assert (
      mori.runtime_arena_bytes(mori.PLANS["v9_epilogue_drain"])
      == 128 * 1024 * 1024
  )
  assert (
      mori.runtime_arena_bytes(mori.PLANS["v9_epilogue_r128"])
      == 128 * 1024 * 1024
  )
  assert mori.runtime_arena_bytes(mori.PLANS["fixed"]) == 256 * 1024 * 1024


def test_mori_production_path_does_not_load_tutorial_modules():
  from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top

  assert wgrad.GATE_UP_B2.problem.name == "llama31_8b_gate_up"
  assert "_kernel_sources" not in wgrad.__dict__
  assert (
      "jax_titan/ops/kernels/gluon_mori"
      in str(wgrad.a16w16_km_kn.__file__)
  )


def test_mori_tile_stream_contract():
  from jax_titan.ops.kernels.gluon_mori.experimental import b2_intra_v9  # pylint: disable=g-import-not-at-top
  from jax_titan.ops.kernels.gluon_mori.experimental import mega_v9  # pylint: disable=g-import-not-at-top
  from jax_titan.ops.kernels.gluon_mori.experimental import native_v9_n128  # pylint: disable=g-import-not-at-top
  from jax_titan.ops.kernels.gluon_mori.experimental import native_v9_w8  # pylint: disable=g-import-not-at-top

  assert b2_intra_v9.STREAM_GROUP_BYTES >= 512 * 1024
  assert (
      b2_intra_v9.STREAM_MOVERS
      + b2_intra_v9.STREAM_RESIDENT_REDUCERS
      + b2_intra_v9.STREAM_BUILDERS
      == 256
  )
  assert b2_intra_v9.STREAM_REDUCERS == b2_intra_v9.N_TILES
  assert b2_intra_v9.STREAM_GRID == 304
  assert b2_intra_v9.SPLIT_MOVERS == 8
  assert b2_intra_v9.SPLIT_REDUCERS == 2 * b2_intra_v9.N_TILES
  assert b2_intra_v9.SPLIT_GRID == 120
  assert b2_intra_v9.EPILOGUE_WORKERS == 256
  assert (
      b2_intra_v9.EPILOGUE_LOCK_OFFSET + 8 * 4
      <= b2_intra_v9.PROBLEM.arena_bytes
  )
  assert mega_v9.WORKERS == mega_v9.REDUCE_TASKS == 224
  assert mega_v9.REDUCERS == 224
  assert mega_v9.GRID == 448
  assert mega_v9.LOCK_OFFSET + 8 * 4 <= mega_v9.ARENA_BYTES
  assert native_v9_n128.BLOCK_M == 256
  assert native_v9_n128.BLOCK_N == 128
  assert native_v9_n128.GRID_MN == 1792
  assert native_v9_w8.NUM_WARPS == 8
  assert native_v9_w8.BLOCK_M == native_v9_w8.BLOCK_N == 256
  assert native_v9_w8.GRID_MN == 896


def test_mori_production_swiglu_vjp_routes_only_gate(monkeypatch):
  from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  calls = []

  def gate_wgrad(x, dy, packet):
    calls.append((x.shape, dy.shape, packet.shape))
    return x.T @ dy

  monkeypatch.setattr(wgrad, "reduce_scatter", gate_wgrad)
  x = jnp.arange(24, dtype=jnp.bfloat16).reshape(3, 8) * 0.01
  weights = (
      jnp.arange(128, dtype=jnp.bfloat16).reshape(8, 16) * 0.001,
      jnp.arange(128, dtype=jnp.bfloat16).reshape(8, 16) * -0.001,
      jnp.arange(128, dtype=jnp.bfloat16).reshape(16, 8) * 0.001,
  )
  packet = jnp.zeros((8, 8), jnp.uint32)
  dy = jnp.full(x.shape, 0.25, jnp.bfloat16)
  with mori.bind_resources(packet, mori.PLANS["b2"]):
    actual_y, actual_vjp = jax.vjp(mori.swiglu, x, *weights)
    actual_grads = actual_vjp(dy)
  expected_y, expected_vjp = jax.vjp(ops.native.swiglu, x, *weights)
  expected_grads = expected_vjp(dy)
  np.testing.assert_allclose(actual_y, expected_y)
  jax.tree.map(
      lambda actual, expected: np.testing.assert_allclose(
          actual, expected, rtol=2e-2, atol=2e-2
      ),
      actual_grads,
      expected_grads,
  )
  assert calls == [((3, 8), (3, 16), (8, 8))]


@pytest.mark.gpu(8)
def test_mori_gluon_cco_sdma_epochs():
  pytest.importorskip("mori.cco")
  os.environ.setdefault("MORI_ENABLE_SDMA", "1")
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  devices = jax.devices()[:8]
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(8, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
  )
  runtime = mori.Runtime.create(devices, mesh)
  try:
    query = np.asarray(jax.jit(mori.resource_query)(runtime.packet))
    np.testing.assert_array_equal(
        query,
        np.asarray([[r, 8, r, 8] for r in range(8)], dtype=np.int32),
    )
    for epoch in range(1, 3):
      source = np.asarray(
          [
              [epoch * 100000 + rank * 1000 + i for i in range(256)]
              for rank in range(8)
          ],
          dtype=np.uint32,
      )
      placed = jax.device_put(source, sharding)
      received = np.asarray(
          jax.jit(
              lambda packet, x: mori.gluon_sdma_ring(packet, x, epoch)
          )(runtime.packet, placed)
      )
      expected = np.asarray(
          [source[(rank - 1) % 8] for rank in range(8)],
          dtype=np.uint32,
      )
      np.testing.assert_array_equal(received, expected)
      counts = np.asarray(jax.jit(mori.gluon_signal_count)(runtime.packet))
      np.testing.assert_array_equal(
          counts, np.full((8,), epoch, dtype=np.uint32)
      )
  finally:
    runtime.close()


@pytest.mark.gpu(8)
@pytest.mark.parametrize(
    "coop,signal_per_copy,num_warps,expected_signals",
    [
        (0, True, 1, 64),
        (1, False, 2, 2),
        (2, False, 2, 1),
    ],
    ids=("thread", "wave", "block"),
)
def test_mori_gluon_cco_sdma_scope(
    coop, signal_per_copy, num_warps, expected_signals
):
  pytest.importorskip("mori.cco")
  os.environ.setdefault("MORI_ENABLE_SDMA", "1")
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  devices = jax.devices()[:8]
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(8, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
  )
  runtime = mori.Runtime.create(devices, mesh)
  try:
    source = np.asarray(
        [[rank * 1000 + i for i in range(256)] for rank in range(8)],
        dtype=np.uint32,
    )
    placed = jax.device_put(source, sharding)
    received = np.asarray(
        jax.jit(
            lambda packet, x: mori.gluon_sdma_ring(
                packet,
                x,
                expected_signals,
                coop=coop,
                signal_per_copy=signal_per_copy,
                num_warps=num_warps,
            )
        )(runtime.packet, placed)
    )
    np.testing.assert_array_equal(
        received,
        np.asarray([source[(rank - 1) % 8] for rank in range(8)]),
    )
    counts = np.asarray(jax.jit(mori.gluon_signal_count)(runtime.packet))
    np.testing.assert_array_equal(
        counts,
        np.full((8,), expected_signals, dtype=np.uint32),
    )
  finally:
    runtime.close()


@pytest.mark.gpu
def test_mori_production_wgrad_tile():
  pytest.importorskip("mori.ir.gluon.cco")
  from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top

  key_x, key_dy = jax.random.split(jax.random.key(7))
  x = jax.random.normal(key_x, (8192, 4096), jnp.bfloat16) * 0.02
  dy = jax.random.normal(key_dy, (8192, 14336), jnp.bfloat16) * 0.02
  actual = jax.jit(
      wgrad.partial_local
  )(x, dy)
  async_actual = jax.jit(
      wgrad.partial_async_local
  )(x, dy)
  intra_actual = jax.jit(
      wgrad.partial_intra_flat_local
  )(x, dy)
  intra_readable_actual = jax.jit(
      wgrad.partial_intra_readable_local
  )(x, dy)
  intra_wide_actual = jax.jit(
      wgrad.partial_intra_wide_local
  )(x, dy)
  intra_persistent_actual = jax.jit(
      wgrad.partial_intra_local
  )(x, dy)
  expected = jax.jit(lambda a, b: a.T @ b)(x, dy)
  for candidate in (
      actual,
      async_actual,
      intra_actual,
      intra_readable_actual,
      intra_wide_actual,
      intra_persistent_actual,
  ):
    rel_l2 = (
        jnp.linalg.norm(
            candidate.astype(jnp.float32) - expected.astype(jnp.float32)
        )
        / jnp.linalg.norm(expected.astype(jnp.float32))
      )
    assert float(rel_l2) < 5e-4


@pytest.mark.gpu(8)
def test_mori_research_oracle_dw_and_reused_epochs():
  pytest.importorskip("mori.cco")
  os.environ.setdefault("MORI_ENABLE_SDMA", "1")
  from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  devices = jax.devices()[:8]
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(8, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
  )
  runtime = mori.Runtime.create(devices, mesh)
  try:
    x = jax.jit(
        lambda: jnp.full((65536, 4096), 0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    dy = jax.jit(
        lambda: jnp.full((65536, 14336), 0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    fused = jax.jit(
        _mori_gluon.dw_reduce_scatter, out_shardings=sharding
    )
    reference = jax.jit(lambda a, b: a.T @ b, out_shardings=sharding)
    expected = reference(x, dy)
    for _ in range(2):
      actual = fused(x, dy, runtime.packet)
      error = jax.jit(
          lambda a, b: jnp.max(
              jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))
          )
      )(actual, expected)
      assert float(error) <= 5e-4
  finally:
    runtime.close()


@pytest.mark.gpu(8)
def test_mori_production_wgrad_and_reused_epochs():
  pytest.importorskip("mori.cco")
  os.environ.setdefault("MORI_ENABLE_SDMA", "1")
  from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  devices = jax.devices()[:8]
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(8, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
  )
  runtime = mori.Runtime.create(
      devices, mesh, arena_bytes=wgrad.GATE_UP_B2.problem.arena_bytes
  )
  try:
    x = jax.jit(
        lambda: (
            1.0
            + (
                jnp.arange(65536, dtype=jnp.float32)[:, None] % 17
            )
            * 0.01
            + (
                jnp.arange(4096, dtype=jnp.float32)[None, :] % 13
            )
            * 0.005
        ).astype(jnp.bfloat16)
        * jnp.asarray(0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    dy = jax.jit(
        lambda: (
            1.0
            + (
                jnp.arange(65536, dtype=jnp.float32)[:, None] % 19
            )
            * 0.01
            + (
                jnp.arange(14336, dtype=jnp.float32)[None, :] % 11
            )
            * 0.005
        ).astype(jnp.bfloat16)
        * jnp.asarray(0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    fused = jax.jit(
        wgrad.reduce_scatter,
        out_shardings=sharding,
    ).lower(x, dy, runtime.packet).compile()
    hlo = fused.as_text()
    assert hlo.count('custom_call_target="triton_kernel_call_ffi"') == 3
    assert "reduce-scatter" not in hlo
    reference = jax.jit(
        jax.shard_map(
            lambda local_x, local_dy: jax.lax.psum_scatter(
                local_x.T @ local_dy,
                parallel.DATA_AXIS,
                scatter_dimension=0,
                tiled=True,
            ),
            mesh=mesh,
            in_specs=(
                jax.sharding.PartitionSpec(parallel.DATA_AXIS, None),
                jax.sharding.PartitionSpec(parallel.DATA_AXIS, None),
            ),
            out_specs=jax.sharding.PartitionSpec(
                parallel.DATA_AXIS, None
            ),
            axis_names={parallel.DATA_AXIS},
        )
    )
    for scale in (1.0, 0.5):
      scaled = jax.jit(
          lambda value: value * jnp.asarray(scale, value.dtype),
          out_shardings=sharding,
      )(x)
      expected = reference(scaled, dy)
      actual = fused(scaled, dy, runtime.packet)
      rel_l2, max_abs = jax.jit(
          lambda got, want: (
              jnp.linalg.norm(
                  got.astype(jnp.float32) - want.astype(jnp.float32)
              )
              / jnp.linalg.norm(want.astype(jnp.float32)),
              jnp.max(
                  jnp.abs(
                      got.astype(jnp.float32) - want.astype(jnp.float32)
                  )
              ),
          )
      )(actual, expected)
      assert float(rel_l2) < 5e-3
      assert float(max_abs) <= 4.883e-4
  finally:
    runtime.close()


@pytest.mark.gpu(8)
def test_mori_research_one_launch_dw_and_reused_epochs():
  pytest.importorskip("mori.cco")
  os.environ.setdefault("MORI_ENABLE_SDMA", "1")
  jax.config.update("jax_enable_compilation_cache", False)
  from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  devices = jax.devices()[:8]
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(8, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
  )
  runtime = mori.Runtime.create(
      devices,
      mesh,
      arena_bytes=mori.runtime_arena_bytes(mori.PLANS["fixed"]),
  )
  try:
    x = jax.jit(
        lambda: jnp.full((65536, 4096), 0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    dy = jax.jit(
        lambda: jnp.full((65536, 14336), 0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    fused = jax.jit(
        lambda a, b, packet: _mori_gluon.dw_reduce_scatter_role_switch(
            a, b, packet, workers=224, reduce_block=2048
        ),
        out_shardings=sharding,
    )
    expected = jax.jit(lambda a, b: a.T @ b, out_shardings=sharding)(
        x, dy
    )
    for _ in range(2):
      actual = fused(x, dy, runtime.packet)
      error = jax.jit(
          lambda a, b: jnp.max(
              jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))
          )
      )(actual, expected)
      assert float(error) <= 5e-4
  finally:
    runtime.close()
