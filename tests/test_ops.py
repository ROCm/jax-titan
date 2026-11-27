"""Operator policy, dispatch and fallback, the conformance harness, and --ops."""

import json
import pathlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_titan import ops
from jax_titan.ops import conformance
from jax_titan.ops import registry
from jax_titan.ops.partitioned import partitioned

REPO = pathlib.Path(__file__).resolve().parents[1]


def _fake(supports=None):
  def rms_norm(x, weight, eps):
    return 2 * ops.native.rms_norm(x, weight, eps)
  return {"rms_norm": ops.Impl(rms_norm, "fake kernel", supports or registry._always)}


@pytest.fixture(autouse=True)
def _clean():
  registry.reset_selections()
  ops.set_policy("")
  yield
  ops.set_policy("")
  for name in [n for n in registry._PROVIDERS if n.startswith("fake")]:
    del registry._PROVIDERS[name]


def test_parse_policy():
  ops.register(ops.Provider("fake", _fake))
  p = ops.Policy.parse("attention=fake:native, rms_norm=fake,stage1.attention=native")
  assert p.prefs == {"attention": ("fake", "native"), "rms_norm": ("fake",)}
  assert p.stages == {1: {"attention": ("native",)}}
  assert p.for_stage(1).prefs["attention"] == ("native",)
  assert p.for_stage(0).prefs["attention"] == ("fake", "native")
  assert ops.Policy.parse(str(p)) == p
  for bad in ("attention", "attention=", "=native", "stagex.attention=native"):
    with pytest.raises(ValueError):
      ops.Policy.parse(bad)
  with pytest.raises(ValueError, match="unknown operator provider"):
    ops.Policy.parse("attention=nope")


def test_dispatch_prefers_and_records():
  ops.register(ops.Provider("fake", _fake))
  x, w = jnp.ones((2, 8)), jnp.ones((8,))
  ops.set_policy("rms_norm=fake")
  np.testing.assert_allclose(ops.rms_norm(x, w, 1e-6), 2 * ops.native.rms_norm(x, w, 1e-6))
  [s] = ops.selections()
  assert (s.op, s.provider, s.kernel_origin, s.skipped) == ("rms_norm", "fake", "fake kernel", ())
  assert s.signature == "float32[2, 8] float32[8]"
  assert "rms_norm -> fake (fake kernel)" in ops.summary()


def test_falls_back_with_reasons():
  ops.register(ops.Provider("fake_picky", lambda: _fake(lambda x, w, eps: "too picky")))

  def broken():
    raise ImportError("no such library")

  ops.register(ops.Provider("fake_broken", broken))
  ops.set_policy("rms_norm=fake_broken:fake_picky,attention=fake_picky")
  x, w = jnp.ones((2, 8)), jnp.ones((8,))
  np.testing.assert_allclose(ops.rms_norm(x, w, 1e-6), ops.native.rms_norm(x, w, 1e-6))
  q = jnp.ones((1, 4, 2, 8))
  ops.attention(q, q, q)
  by_op = {s.op: s for s in ops.selections()}
  assert by_op["rms_norm"].provider == "native"
  assert by_op["rms_norm"].skipped == (("fake_broken", "ImportError: no such library"),
                                       ("fake_picky", "too picky"))
  assert by_op["attention"].skipped == (("fake_picky", "has no attention"),)


def test_scoped_and_stage_policies():
  ops.register(ops.Provider("fake", _fake))
  x, w = jnp.ones((2, 8)), jnp.ones((8,))
  with ops.policy("rms_norm=fake"):
    ops.rms_norm(x, w, 1e-6)
  ops.rms_norm(x, w, 1e-6)
  assert [s.provider for s in ops.selections()] == ["fake", "native"]

  registry.reset_selections()
  ops.set_policy("rms_norm=fake,stage1.rms_norm=native")
  stage0 = ops.for_stage(lambda x: ops.rms_norm(x, w, 1e-6), 0)
  stage1 = ops.for_stage(lambda x: ops.rms_norm(x, w, 1e-6), 1)
  np.testing.assert_allclose(jax.jit(stage0)(x), 2 * jax.jit(stage1)(x))
  assert [s.provider for s in ops.selections()] == ["fake", "native"]


def test_gluon_intra_prepares_transposed_swiglu_compute_weights():
  one = (
      jnp.arange(32, dtype=jnp.float32).reshape(4, 8),
      jnp.arange(32, dtype=jnp.float32).reshape(4, 8),
      jnp.arange(32, dtype=jnp.float32).reshape(8, 4),
  )
  weights = tuple(jnp.stack((w, w)) for w in one)
  ops.set_policy("swiglu=gluon_intra")
  fn, regular = ops.prepare_swiglu(*one, jnp.bfloat16)
  assert fn is ops.swiglu
  assert [w.shape for w in regular] == [(4, 8), (4, 8), (8, 4)]

  selected = []

  def prepare(*args):
    fn, prepared = ops.prepare_swiglu(*args, jnp.bfloat16)
    selected.append(fn)
    return prepared

  prepared = jax.vmap(prepare)(*weights)
  assert selected == [ops.swiglu_transposed]
  assert [w.shape for w in prepared] == [(2, 8, 4), (2, 8, 4), (2, 4, 8)]
  for original, packed in zip(weights, prepared):
    np.testing.assert_array_equal(
        packed, jnp.swapaxes(original, -1, -2).astype(jnp.bfloat16))


@pytest.mark.parametrize("shape", [(5, 4), (2, 5, 4)], ids=["shared", "per-sample"])
def test_native_rope_rotates_pairs(shape):
  rng = np.random.default_rng(0)
  x = rng.standard_normal((2, 5, 3, 8)).astype(np.float32)
  angles = rng.standard_normal(shape).astype(np.float32)
  y = ops.native.rope(jnp.asarray(x), jnp.cos(angles), jnp.sin(angles))
  z = (x[..., :4] + 1j * x[..., 4:]) * np.expand_dims(np.exp(1j * angles), -2)
  np.testing.assert_allclose(y, np.concatenate([z.real, z.imag], axis=-1), rtol=1e-5, atol=1e-5)


def test_native_attention_takes_a_mask():
  rng = np.random.default_rng(0)
  q, k, v = (rng.standard_normal((2, 6, 2, 4)).astype(np.float32) for _ in range(3))
  # The first sample's first two positions are one segment and attend only to each other.
  segment = np.array([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
  mask = (segment[:, :, None] == segment[:, None, :])[:, None]
  y = ops.attention(jnp.asarray(q), jnp.asarray(k), jnp.asarray(v), causal=False, mask=mask)
  logits = np.where(mask, np.einsum("bqhd,bkhd->bhqk", q, k) * 0.5, -np.inf)
  weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
  weights /= weights.sum(axis=-1, keepdims=True)
  np.testing.assert_allclose(y, np.einsum("bhqk,bkhd->bqhd", weights, v), rtol=1e-5, atol=1e-5)


def _mesh(shape, names):
  return jax.sharding.Mesh(np.asarray(jax.devices()[:np.prod(shape)]).reshape(shape), names)


def _placed(x, mesh, *spec):
  return jax.device_put(x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec)))


def test_partitioned_rows_shard_and_missing_factors_are_summed():
  mesh = _mesh((4, 2), ("data", "model"))
  op = partitioned(lambda x, w, p: (x * w * p[0], jnp.sum(x, axis=0)),
                   (("r", "n"), ("n",)), (("r", "n"), ("n",)), replicated=("n",))
  x = jnp.arange(64.0).reshape(8, 8)
  w = jnp.linspace(1.0, 2.0, 8)
  y, column_sums = jax.jit(lambda x, w: op(x, w, (2.0,)))(_placed(x, mesh, "data", "model"), w)
  np.testing.assert_allclose(y, x * w * 2)
  np.testing.assert_allclose(column_sums, x.sum(axis=0))
  assert y.sharding.spec[0] in ("data", ("data",))


def test_partitioned_contraction_is_summed_or_gathered():
  mesh = _mesh((4,), ("data",))
  op = partitioned(lambda a, b, p: a @ b.T, (("r", "k"), ("c", "k")), (("r", "c"),))
  rng = np.random.default_rng(0)
  a = jnp.asarray(rng.standard_normal((16, 32)), jnp.float32)
  b = jnp.asarray(rng.standard_normal((8, 32)), jnp.float32)
  f = jax.jit(lambda a, b: op(a, b, ()))
  b_k = _placed(b, mesh, None, "data")
  np.testing.assert_allclose(f(_placed(a, mesh, None, "data"), b_k), a @ b.T, rtol=1e-4)
  np.testing.assert_allclose(f(_placed(a, mesh, "data", None), b_k), a @ b.T, rtol=1e-4)


def test_triton_providers_fall_back_off_gpu():
  ops.set_policy("rms_norm=triton,rope=triton,linear=gluon:gluon_intra")
  x = jnp.ones((2, 8, 4, 16))
  ops.rms_norm(x, jnp.ones(16), 1e-6)
  ops.rope(x, jnp.ones((8, 8)), jnp.zeros((8, 8)))
  ops.linear(x, jnp.ones((16, 32)))
  for s in ops.selections():
    assert s.provider == "native"
    assert s.skipped[0][0] in ("triton", "gluon") and s.skipped[0][1], s
    if s.op == "linear":
      assert [p for p, _ in s.skipped] == ["gluon", "gluon_intra"], s


def test_conformance_native_on_cpu():
  rows = conformance.run(["native"], ["single", "vmap", "sharded"], quick=True)
  assert rows and all(r["status"] == "pass" for r in rows), rows


@pytest.mark.gpu
def test_conformance_native_on_gpu():
  rows = conformance.run(["native"], ["single", "vmap"], quick=True)
  assert rows and all(r["status"] == "pass" for r in rows), rows


_QUANTIZED = pytest.mark.parametrize("provider, qtype", [
    ("xla_fp8", "f8E4M3FN"), ("xla_mxfp8", "f8E4M3FN"), ("xla_mxfp4", "f4E2M1FN")])


def _check_quantized(provider, qtype, modes, quick):
  rows = conformance.run([provider], modes, quick=quick, ops_filter={"linear", "swiglu"})
  assert rows and all(r["status"] == "pass" for r in rows), rows
  x, w = jnp.ones((64, 256), jnp.bfloat16), jnp.ones((256, 128), jnp.bfloat16)
  with ops.policy(f"linear={provider}"):
    assert qtype in jax.jit(lambda x, w: ops.linear(x, w)).lower(x, w).as_text()


@_QUANTIZED
def test_xla_quantized_on_cpu(provider, qtype):
  _check_quantized(provider, qtype, ["single", "sharded"], quick=True)


@pytest.mark.gpu
@_QUANTIZED
def test_xla_quantized_on_gpu(provider, qtype):
  # The Llama 3.1 8B sizes of the conformance cases.
  _check_quantized(provider, qtype, ["single"], quick=False)


def test_trainer_records_ops(tmp_path):
  log = tmp_path / "log.jsonl"
  result = subprocess.run(
      [sys.executable, "-m", "jax_titan.trainer.train", "--platform=cpu", "--model=llama3-test",
       "--data=synthetic", "--seq_len=64", "--microbatches=2", "--microbatch_size=4",
       "--steps=2", "--warmup_steps=1", "--ops=attention=te:native,stage1.rms_norm=native",
       f"--checkpoint_dir={tmp_path / 'ckpt'}", f"--log_file={log}"],
      capture_output=True, text=True, check=False, cwd=REPO,
  )
  assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
  assert "attention -> native (XLA)" in result.stdout
  metas = [json.loads(p.read_text()) for p in (tmp_path / "ckpt" / "2" / "meta").iterdir()
           if p.is_file() and p.read_text().lstrip().startswith("{")]
  meta = next(m for m in metas if "ops" in m)
  assert {s["op"] for s in meta["ops"]} == {"attention", "rms_norm", "swiglu", "linear", "rope"}
