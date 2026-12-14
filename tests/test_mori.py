"""The MORI CCO runtime and the Gluon FSDP gate-weight gradient provider."""

import jax
from jax.experimental.compilation_cache import compilation_cache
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


def _wgrad():
  pytest.importorskip("jax_triton")
  pytest.importorskip("mori.ir.gluon")
  from jax_titan.ops.kernels.gluon_mori import wgrad  # pylint: disable=g-import-not-at-top

  return wgrad


_ROWS = jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)


def _gpu_mesh():
  devices = jax.devices()[:8]
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(8, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  return devices, mesh, jax.sharding.NamedSharding(mesh, _ROWS)


def _pattern(sharding, columns, row_period, column_period):
  return jax.jit(
      lambda: (
          1.0
          + (jnp.arange(65536, dtype=jnp.float32)[:, None] % row_period) * 0.01
          + (jnp.arange(columns, dtype=jnp.float32)[None, :] % column_period) * 0.005
      ).astype(jnp.bfloat16) * jnp.asarray(0.001, jnp.bfloat16),
      out_shardings=sharding,
  )()


def _fp32_reduce_scatter(mesh, sharding):
  return jax.jit(
      jax.shard_map(
          lambda local_x, local_dy: jax.lax.psum_scatter(
              local_x.astype(jnp.float32).T @ local_dy.astype(jnp.float32),
              parallel.DATA_AXIS,
              scatter_dimension=0,
              tiled=True,
          ),
          mesh=mesh,
          in_specs=(_ROWS, _ROWS),
          out_specs=_ROWS,
          check_vma=False,
      ),
      out_shardings=sharding,
  )


def _assert_close(actual, expected):
  actual = actual.astype(jnp.float32)
  rel_l2 = jnp.linalg.norm(actual - expected) / jnp.linalg.norm(expected)
  max_rel = jnp.max(jnp.abs(actual - expected) / jnp.abs(expected))
  assert float(rel_l2) < 2.5e-3
  assert float(max_rel) <= 2**-7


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


def test_gate_up_geometry_and_arena_layout():
  wgrad = _wgrad()
  problem = wgrad.GATE_UP
  assert problem.local_k == 8192
  assert (problem.m_tiles, problem.n_tiles, problem.grid_mn) == (16, 56, 896)
  assert (problem.rows_per_rank, problem.chunks_per_band) == (512, 2)
  assert problem.chunk_bytes == 7_340_032
  assert problem.band_bytes == 14_680_064
  assert problem.staging_bytes == 117_440_512
  assert problem.receive_bytes == 2 * problem.staging_bytes
  offsets = (problem.done_offset, problem.calls_offset, problem.lock_offset,
             problem.reduced_offset)
  assert offsets == (234_881_280, 234_881_344, 234_881_600, 234_881_856)
  assert problem.required_arena_bytes <= problem.arena_bytes == 256 * 1024 * 1024
  assert (wgrad.WORKERS, wgrad.REDUCERS, wgrad.REDUCE_BLOCK) == (256, 128, 1024)
  with pytest.raises(ValueError, match="arena layout exceeds"):
    wgrad.Problem("wide", global_k=65536, m=4096, n=28672)


def test_swiglu_vjp_routes_only_the_gate_gradient(monkeypatch):
  wgrad = _wgrad()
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
  with mori.bind_resources(packet):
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
def test_mori_gluon_wgrad_matches_fp32_over_repeated_calls():
  wgrad = _wgrad()
  pytest.importorskip("mori.cco")
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  devices, mesh, sharding = _gpu_mesh()
  # custom_partitioning compiles the kernels inside XLA's partitioner, so
  # JAX's persistent-cache key does not cover them. JAX decides whether to use
  # the cache once per process unless the cache is reset.
  cache = jax.config.jax_enable_compilation_cache
  jax.config.update("jax_enable_compilation_cache", False)
  compilation_cache.reset_cache()
  runtime = mori.Runtime.create(devices, mesh)
  try:
    x = _pattern(sharding, 4096, 17, 13)
    dy = _pattern(sharding, 14336, 19, 11)
    fused = jax.jit(
        wgrad.reduce_scatter, out_shardings=sharding
    ).lower(x, dy, runtime.packet).compile()
    hlo = fused.as_text()
    assert hlo.count('custom_call_target="triton_kernel_call_ffi"') == 2
    assert "reduce-scatter" not in hlo
    reference = _fp32_reduce_scatter(mesh, sharding)
    # Each scale is a new call on the same arena; a chunk read before its
    # SDMA lands would be off by far more than one BF16 ulp (2**-7).
    for scale in (1.0, 0.5, -2.0, 1.0):
      scaled = jax.jit(
          lambda value, scale=scale: value * jnp.asarray(scale, value.dtype),
          out_shardings=sharding,
      )(x)
      _assert_close(fused(scaled, dy, runtime.packet), reference(scaled, dy))
  finally:
    runtime.close()
    jax.config.update("jax_enable_compilation_cache", cache)
    compilation_cache.reset_cache()


@pytest.mark.gpu(8)
def test_mori_gluon_wgrad_keeps_bands_a_late_rank_still_reads():
  wgrad = _wgrad()
  pytest.importorskip("mori.cco")
  from jax_titan.ops.providers import mori  # pylint: disable=g-import-not-at-top

  devices, mesh, sharding = _gpu_mesh()

  def after(packet, value):
    # Adds zero, but no launch that takes the result can run before `value`.
    return packet + jnp.isnan(value[0, 0]).astype(packet.dtype)

  def two_calls(a, b_first, b_second, packet):
    # pylint: disable=protected-access
    partial = wgrad._local_partial(a, b_first, packet)
    # Rank 0 alone reduces late, so its peers start the second call and put
    # its chunks into rank 0's arena while rank 0 has not yet read the first.
    spins = jnp.where(jax.lax.axis_index(parallel.DATA_AXIS) == 0, 48, 0)
    delay = jax.lax.fori_loop(
        0, spins, lambda _, v: jnp.tanh(v @ v * 1e-3),
        partial[:, :4096].astype(jnp.float32))
    first = wgrad._local_wait_reduce(partial, after(packet, delay))
    second = wgrad._local_reduce_scatter(a, b_second, after(packet, first))
    return first, second

  runtime = mori.Runtime.create(devices, mesh)
  try:
    x = _pattern(sharding, 4096, 17, 13)
    dy = _pattern(sharding, 14336, 19, 11)
    dy_twice = jax.jit(
        lambda value: value * jnp.asarray(2, value.dtype), out_shardings=sharding
    )(dy)
    program = jax.jit(jax.shard_map(
        two_calls, mesh=mesh, in_specs=(_ROWS,) * 4, out_specs=(_ROWS, _ROWS),
        check_vma=False))
    first, second = program(x, dy, dy_twice, runtime.packet)
    reference = _fp32_reduce_scatter(mesh, sharding)
    _assert_close(first, reference(x, dy))
    _assert_close(second, reference(x, dy_twice))
  finally:
    runtime.close()
