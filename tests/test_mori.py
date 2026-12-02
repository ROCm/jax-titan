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
      (1.0, "eco"),
      (0.9, "eco"),
      (0.7, "fixed"),
      (None, "eco"),
  ):
    monkeypatch.setattr(
        mori, "_power_cap_ratio", lambda ratio=ratio: ratio
    )
    assert mori.resolve_plan() == mori.PLANS[expected]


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
def test_mori_gluon_persistent_dw():
  pytest.importorskip("mori.ir.gluon.cco")
  from jax_titan.ops.providers import _mori_gluon  # pylint: disable=g-import-not-at-top

  key_x, key_dy = jax.random.split(jax.random.key(7))
  x = jax.random.normal(key_x, (8192, 4096), jnp.bfloat16) * 0.02
  dy = jax.random.normal(key_dy, (8192, 14336), jnp.bfloat16) * 0.02
  actual = jax.jit(
      lambda a, b: _mori_gluon._dw_partial_persistent(a, b, 248)
  )(x, dy)
  expected = jax.jit(lambda a, b: a.T @ b)(x, dy)
  rel_l2 = (
      jnp.linalg.norm(
          actual.astype(jnp.float32) - expected.astype(jnp.float32)
      )
      / jnp.linalg.norm(expected.astype(jnp.float32))
  )
  assert float(rel_l2) < 5e-4


@pytest.mark.gpu(8)
def test_mori_gluon_exact_dw_and_reused_epochs():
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
def test_mori_gluon_pathb_dw_and_reused_epochs():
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
        _mori_gluon.dw_reduce_scatter_pathb,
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


@pytest.mark.gpu(8)
def test_mori_gluon_one_launch_dw_and_reused_epochs():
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
  runtime = mori.Runtime.create(
      devices, mesh, arena_bytes=mori.runtime_arena_bytes()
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
