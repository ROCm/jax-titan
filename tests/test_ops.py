"""Operator policy, dispatch and fallback, recipes and regions, the conformance
harness, and --ops."""

import dataclasses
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
from jax_titan.ops import delayed
from jax_titan.ops import registry
from jax_titan.ops.partitioned import partitioned

REPO = pathlib.Path(__file__).resolve().parents[1]


def _fake(supports=None):
  def rms_norm(x, weight, eps):
    return 2 * ops.native.rms_norm(x, weight, eps)
  return {"rms_norm": ops.Impl(rms_norm, "fake kernel", supports or registry._always)}


def _fake_gemm(factor, supports=None):
  def linear(x, w):
    return factor * ops.native.linear(x, w)
  return lambda: {"linear": ops.Impl(linear, f"fake x{factor}", supports or registry._always)}


@pytest.fixture(autouse=True)
def _clean():
  registry.reset_selections()
  ops.set_policy("")
  yield
  ops.set_policy("")
  for key in [k for k in registry._PROVIDERS if k[0].startswith("fake")]:
    del registry._PROVIDERS[key]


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


@pytest.mark.parametrize("old, new", [
    ("xla_mxfp8", "write --quantization=mxfp8"),
    ("te_fp8", "write --quantization=fp8 --ops=linear=te,swiglu=te"),
    ("aiter_mxfp4", "write --quantization=mxfp4 --ops=linear=aiter,swiglu=aiter"),
])
def test_old_provider_names_are_refused(old, new):
  with pytest.raises(ValueError, match=f"operator provider '{old}' is gone: {new}"):
    ops.Policy.parse(f"linear={old}")


def test_region_by_name_prefix_and_flags():
  p = ops.Policy(recipe="mxfp8", default_region=("attn", "mlp"), include=("router",),
                 exclude=("attn.o",))
  assert [p.quantizes(n) for n in ("attn.q", "attn.o", "mlp", "mlp.1", "router", "lm_head")] == [
      True, False, True, True, True, False]
  assert not p.quantizes("attnx") and not p.quantizes(None)
  assert not dataclasses.replace(p, recipe=None).quantizes("attn.q")


def test_stage_entries_read_per_stage():
  p = ops.Policy(recipe="fp8", default_region=("attn",),
                 exclude=("attn.o", "stage0.attn.k", "stage1"))
  assert p.for_stage(0).exclude == ("attn.o", "attn.k")
  assert p.for_stage(1).exclude == ("attn.o", "")
  assert p.for_stage(2).exclude == ("attn.o",)
  assert [p.for_stage(s).quantizes("attn.k") for s in range(3)] == [False, False, True]
  assert p.for_stage(1).stage == 1 and p.for_stage(1).recipe == "fp8"


def test_merged_takes_the_recipe_with_its_region():
  base = ops.Policy(recipe="fp8", default_region=("attn",), exclude=("attn.o",))
  assert base.merged(ops.Policy.parse("attention=native")).exclude == ("attn.o",)
  other = base.merged(ops.Policy(recipe="mxfp4", default_region=("mlp",)))
  assert (other.recipe, other.default_region, other.exclude) == ("mxfp4", ("mlp",), ())


def test_dispatch_quantizes_named_calls_on_the_recipes_backends():
  ops.register(ops.Provider("fake", _fake_gemm(3.0), "fp8"))
  ops.register(ops.Provider("fake_bf16", _fake_gemm(5.0)))
  x, w = jnp.ones((2, 4)), jnp.ones((4, 8))
  with ops.policy(ops.Policy({"linear": ("fake_bf16", "fake")}, recipe="fp8",
                             default_region=("attn",))):
    np.testing.assert_allclose(ops.linear(x, w, name="attn.q"), 3 * x @ w)
    np.testing.assert_allclose(ops.linear(x, w, name="lm_head"), 5 * x @ w)
    np.testing.assert_allclose(ops.linear(x, w), 5 * x @ w)
  by_name = {s.name: s for s in ops.selections()}
  assert (by_name["attn.q"].provider, by_name["attn.q"].recipe) == ("fake", "fp8")
  assert by_name["attn.q"].skipped == (("fake_bf16", "has no fp8 implementations"),)
  assert (by_name["lm_head"].provider, by_name["lm_head"].recipe) == ("fake_bf16", None)
  assert "linear attn.q -> fake fp8 (fake x3.0)" in ops.summary()
  assert "linear -> fake_bf16 (fake x5.0)" in ops.summary()


def test_a_quantized_call_no_named_backend_runs_stops_the_run():
  ops.register(ops.Provider("fake_picky", _fake_gemm(3.0, lambda x, w: "too picky"), "fp8"))
  ops.register(ops.Provider("fake", _fake_gemm(7.0), "fp8"))
  x, w = jnp.ones((2, 4)), jnp.ones((4, 8))
  region = dict(recipe="fp8", default_region=("attn",))
  with ops.policy(ops.Policy({"linear": ("fake_picky",)}, **region)):
    with pytest.raises(ValueError, match="(?s)--quantization=fp8 cannot run on attn.q:\n"
                       "  fake_picky: too picky\nLeave it in BF16 with "
                       "--quantization_exclude=attn.q."):
      ops.linear(x, w, name="attn.q")
  with ops.policy(ops.Policy({"linear": ("fake_picky", "fake")}, **region)):
    np.testing.assert_allclose(ops.linear(x, w, name="attn.q"), 7 * x @ w)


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
  # pylint: disable-next=unexpected-keyword-arg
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
  ops.set_policy("rms_norm=triton,rope=triton,linear=gluon")
  x = jnp.ones((2, 8, 4, 16))
  ops.rms_norm(x, jnp.ones(16), 1e-6)
  ops.rope(x, jnp.ones((8, 8)), jnp.zeros((8, 8)))
  ops.linear(x, jnp.ones((16, 32)))
  for s in ops.selections():
    assert s.provider == "native"
    assert s.skipped[0][0] in ("triton", "gluon") and s.skipped[0][1], s


def test_conformance_native_on_cpu():
  rows = conformance.run(["native"], ["single", "vmap", "sharded"], quick=True)
  assert rows and all(r["status"] == "pass" for r in rows), rows


@pytest.mark.gpu
def test_conformance_native_on_gpu():
  rows = conformance.run(["native"], ["single", "vmap"], quick=True)
  assert rows and all(r["status"] == "pass" for r in rows), rows


_QUANTIZED = pytest.mark.parametrize("recipe, qtype", [
    ("fp8", "f8E4M3FN"), ("fp8_delayed", "f8E4M3FN"), ("mxfp8", "f8E4M3FN"),
    ("mxfp4", "f4E2M1FN"), ("fp8_block", "f8E4M3FN"), ("fp8_block_pow2", "f8E4M3FN")])


def _check_quantized(recipe, qtype, modes, quick):
  rows = conformance.run(["xla"], modes, quick=quick, ops_filter={"linear", "swiglu"},
                         recipe=recipe)
  assert rows and all(r["status"] == "pass" for r in rows), rows
  x, w = jnp.ones((64, 256), jnp.bfloat16), jnp.ones((256, 128), jnp.bfloat16)
  state = {"state": delayed.new()} if recipe == "fp8_delayed" else {}
  with ops.policy(ops.Policy(recipe=recipe, default_region=("w",))):
    assert qtype in jax.jit(lambda x, w: ops.linear(x, w, name="w", **state)).lower(x, w).as_text()
    assert qtype not in jax.jit(lambda x, w: ops.linear(x, w)).lower(x, w).as_text()


def _linear_vjp(recipe, x, w, g, state=None):
  """The output of a quantized linear layer and its gradients for the cotangent `g`: of x
  and w, and of the state when it has one."""
  extra = () if state is None else (state,)

  def fb(x, w, *extra):
    y, pullback = jax.vjp(
        lambda x, w, *s: ops.linear(x, w, name="w", **({"state": s[0]} if s else {})),
        x, w, *extra)
    return y, pullback(g)

  with ops.policy(ops.Policy(recipe=recipe, default_region=("w",))):
    return jax.jit(fb)(x, w, *extra)


def test_xla_fp8_delayed_scaled_by_the_amaxes_of_the_step_is_fp8():
  rng = np.random.default_rng(0)
  x = jnp.asarray(rng.standard_normal((64, 256)), jnp.bfloat16)
  w = jnp.asarray(rng.standard_normal((256, 128)) * 0.05, jnp.bfloat16)
  g = jnp.asarray(rng.standard_normal((64, 128)), jnp.bfloat16)
  formats = (jnp.float8_e4m3fn, jnp.float8_e4m3fn, jnp.float8_e5m2)
  scale = [float(jnp.finfo(f).max) / jnp.max(jnp.abs(t)).astype(jnp.float32)
           for t, f in zip((x, w, g), formats)]
  y, (dx, dw) = _linear_vjp("fp8", x, w, g)
  y2, (dx2, dw2, _) = _linear_vjp("fp8_delayed", x, w, g,
                                  {**delayed.new(), "scale": jnp.stack(scale)})
  for a, b in ((y, y2), (dx, dx2), (dw, dw2)):
    np.testing.assert_array_equal(np.asarray(a, np.float32), np.asarray(b, np.float32))
  # A new state casts with scales of 1 and clips what is above the range.
  y3, (dx3, dw3, _) = _linear_vjp("fp8_delayed", 1000 * x, w, g, delayed.new())
  assert all(np.isfinite(np.asarray(a, np.float32)).all() for a in (y3, dx3, dw3))


def test_xla_fp8_delayed_declines_where_its_amax_is_not_the_tensors():
  rows = conformance.run(["xla"], ["vmap", "manual"], quick=True, ops_filter={"linear"},
                         recipe="fp8_delayed")
  assert {r["mode"]: (r["status"], r["reason"]) for r in rows} == {
      "vmap": ("skip", "xla: under jax.vmap its state would be summed over the copies"),
      "manual": ("skip", "xla: inside a manual computation its amax would be one device's")}


@_QUANTIZED
def test_xla_quantized_on_cpu(recipe, qtype):
  _check_quantized(recipe, qtype, ["single", "sharded", "fsdp_k", "fsdp_n"], quick=True)


@pytest.mark.gpu
@_QUANTIZED
def test_xla_quantized_on_gpu(recipe, qtype):
  # The Llama 3.1 8B sizes of the conformance cases.
  _check_quantized(recipe, qtype, ["single"], quick=False)


@pytest.mark.gpu
@pytest.mark.parametrize("recipe", ["fp8", "fp8_delayed", "mxfp8"])
def test_te_quantized_on_gpu(recipe):
  pytest.importorskip("transformer_engine")
  rows = conformance.run(["te"], ["single"], quick=False, ops_filter={"linear", "swiglu"},
                         recipe=recipe)
  assert rows and all(r["status"] == "pass" for r in rows), rows


@pytest.mark.gpu
def test_aiter_mxfp4_on_gpu():
  pytest.importorskip("jax_aiter")
  rows, small = (conformance.run(["aiter"], ["single"], quick=quick, recipe="mxfp4",
                                 ops_filter={"linear", "swiglu"}) for quick in (False, True))
  assert rows and all(r["status"] == "pass" for r in rows), rows
  # Its kernels are wrong where they sum over other than a multiple of 256.
  assert small and all("a multiple of 256 tokens, not 64" in r["reason"] for r in small), small


def test_fp8_block_gradients_pass_through_the_quantization():
  """The product and its gradient are those of the BF16 GEMM of the dequantized
  operands."""
  from jax_titan.ops.providers import xla  # pylint: disable=g-import-not-at-top

  rng = np.random.default_rng(2)
  x = jnp.asarray(rng.standard_normal((2, 8, 256)), jnp.bfloat16)
  w = jnp.asarray(rng.standard_normal((256, 320)) / 16, jnp.bfloat16)
  ct = jnp.asarray(rng.standard_normal((2, 8, 320)), jnp.float32)
  qx, sx = xla.quantize_input_groups(x)
  qw, sw = xla.quantize_weight_blocks(w)
  xd = (qx.astype(jnp.float32) * sx).astype(jnp.bfloat16).reshape(x.shape)
  scales = jnp.repeat(jnp.repeat(sw, 128, axis=0), 128, axis=1)[:, :320]
  wd = (qw.astype(jnp.float32) * scales).astype(jnp.bfloat16)

  def loss(linear):
    return lambda x, w: jnp.sum(linear(x, w).astype(jnp.float32) * ct)

  linear = xla.fp8_block()["linear"].fn
  np.testing.assert_array_equal(linear(x, w), xd @ wd)
  for got, want in zip(jax.grad(loss(linear), argnums=(0, 1))(x, w),
                       jax.grad(loss(jnp.matmul), argnums=(0, 1))(xd, wd)):
    np.testing.assert_array_equal(got, want)


def test_fp8_block_needs_whole_groups_of_inputs_alone():
  from jax_titan.ops.providers import xla  # pylint: disable=g-import-not-at-top

  supports = xla.fp8_block()["swiglu"].supports
  x = jnp.zeros((3, 256), jnp.bfloat16)
  assert supports(x, jnp.zeros((256, 320)), jnp.zeros((256, 320)), jnp.zeros((320, 256))) == (
      "needs input dimensions that are multiples of 128, not [256, 256, 320]")
  assert supports(x, jnp.zeros((256, 384)), jnp.zeros((256, 384)), jnp.zeros((384, 256))) is None
  assert supports(x.astype(jnp.float32), jnp.zeros((256, 384)), jnp.zeros((256, 384)),
                  jnp.zeros((384, 256))) == "needs bf16 x, not float32"


def test_trainer_records_ops(tmp_path):
  log = tmp_path / "log.jsonl"
  result = subprocess.run(
      [sys.executable, "-m", "jax_titan.trainer.train", "--platform=cpu", "--model=llama3-test",
       "--data_parallel=8", "--data=synthetic", "--seq_len=64", "--microbatches=2",
       "--microbatch_size=4", "--steps=2", "--warmup_steps=1", "--ops=attention=te:native",
       f"--checkpoint_dir={tmp_path / 'ckpt'}", f"--log_file={log}"],
      capture_output=True, text=True, check=False, cwd=REPO,
  )
  assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
  assert "attention -> native (XLA)" in result.stdout
  metas = [json.loads(p.read_text()) for p in (tmp_path / "ckpt" / "2" / "meta").iterdir()
           if p.is_file() and p.read_text().lstrip().startswith("{")]
  meta = next(m for m in metas if "ops" in m)
  assert {s["op"] for s in meta["ops"]} == {"attention", "rms_norm", "swiglu", "linear", "rope"}
