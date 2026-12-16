"""Quantized GEMMs compiled by XLA, for `linear` and the three in `swiglu`.

`fp8()`: per-tensor current scaling; each operand is divided by its largest
magnitude over the largest E4M3 value and cast to E4M3, the incoming gradient
to E5M2. `fp8_delayed()`: the same formats, each operand scaled by the state of
its GEMM from earlier steps (`jax_titan.ops.delayed`). `mxfp8()` and `mxfp4()`:
MaxText's `jax_mxfp8` and `jax_mxfp4`, `jax.nn.scaled_dot_general` with E4M3
or E2M1 data in blocks of 32 along the contracting dimension and an E8M0 scale
per block, for the gradient too. XLA runs every GEMM on hipBLASLt or on its
Triton GEMMs.
"""

import math

import jax
import jax.numpy as jnp

from jax_titan.ops import delayed
from jax_titan.ops import registry
from jax_titan.ops.registry import Impl


def _quantize(x, dtype):
  fmax = float(jnp.finfo(dtype).max)
  amax = jnp.max(jnp.abs(x)).astype(jnp.float32)
  inverse = jnp.where(amax > 0, fmax / amax, 1.0)
  return jnp.clip(x.astype(jnp.float32) * inverse, -fmax, fmax).astype(dtype), 1 / inverse


def _dot(a, b, contract, scale, dtype):
  y = jax.lax.dot_general(a, b, (contract, ((), ())), preferred_element_type=dtype)
  return (y.astype(jnp.float32) * scale).astype(dtype)


@jax.custom_vjp
def _fp8_dot(x, w):
  return _fp8_fwd(x, w)[0]


def _fp8_fwd(x, w):
  xq, sx = _quantize(x, jnp.float8_e4m3fn)
  wq, sw = _quantize(w, jnp.float8_e4m3fn)
  return _dot(xq, wq, ((1,), (0,)), sx * sw, x.dtype), (xq, sx, wq, sw)


def _fp8_bwd(residuals, g):
  xq, sx, wq, sw = residuals
  gq, sg = _quantize(g, jnp.float8_e5m2)
  return (_dot(gq, wq, ((1,), (1,)), sg * sw, g.dtype),
          _dot(xq, gq, ((0,), (0,)), sx * sg, g.dtype))


_fp8_dot.defvjp(_fp8_fwd, _fp8_bwd)


def _fp8_linear(x, w):
  y = _fp8_dot(x.reshape(-1, x.shape[-1]), w.astype(x.dtype))
  return y.reshape(*x.shape[:-1], w.shape[-1])


@jax.custom_vjp
def _delayed_dot(x, w, state):
  return _delayed_fwd(x, w, state)[0]


def _delayed_fwd(x, w, state):
  scale, history = state["scale"], state["history"]
  xq = delayed.cast(x, scale[0], jnp.float8_e4m3fn)
  wq = delayed.cast(w, scale[1], jnp.float8_e4m3fn)
  seen_x = delayed.update(scale[0], history[0], delayed.amax(x), jnp.float8_e4m3fn)
  seen_w = delayed.update(scale[1], history[1], delayed.amax(w), jnp.float8_e4m3fn)
  y = _dot(xq, wq, ((1,), (0,)), (1 / scale[0]) * (1 / scale[1]), x.dtype)
  return y, (xq, wq, scale, history[2], seen_x, seen_w)


def _delayed_bwd(residuals, g):
  xq, wq, scale, history_g, seen_x, seen_w = residuals
  gq = delayed.cast(g, scale[2], jnp.float8_e5m2)
  seen_g = delayed.update(scale[2], history_g, delayed.amax(g), jnp.float8_e5m2)
  # The gradient of the state is the state after this step.
  after = {"scale": jnp.stack([seen_x[0], seen_w[0], seen_g[0]]),
           "history": jnp.stack([seen_x[1], seen_w[1], seen_g[1]])}
  return (_dot(gq, wq, ((1,), (1,)), (1 / scale[2]) * (1 / scale[1]), g.dtype),
          _dot(xq, gq, ((0,), (0,)), (1 / scale[0]) * (1 / scale[2]), g.dtype),
          after)


_delayed_dot.defvjp(_delayed_fwd, _delayed_bwd)


def _delayed_linear(x, w, *, state):
  y = _delayed_dot(x.reshape(-1, x.shape[-1]), w.astype(x.dtype), state)
  return y.reshape(*x.shape[:-1], w.shape[-1])


def _delayed_swiglu(x, w_gate, w_up, w_down, *, state):
  gate, up, down = state
  hidden = jax.nn.silu(_delayed_linear(x, w_gate, state=gate)) * _delayed_linear(x, w_up, state=up)
  return _delayed_linear(hidden, w_down, state=down)


def _supports(block):
  def supports(x, *ws):
    if x.dtype != jnp.bfloat16:
      return f"needs bf16 x, not {x.dtype}"
    if any(w.ndim != 2 for w in ws):
      return "needs 2-D weights"
    rows = math.prod(x.shape[:-1])
    if any(n % block for n in (rows, *(n for w in ws for n in w.shape))):
      shapes = ", ".join(str(list(w.shape)) for w in ws)
      weights = "a weight" if len(ws) == 1 else "weights"
      return f"{rows} rows and {weights} of {shapes} are not all multiples of {block}"
    return None
  return supports


def _delayed_supports(x, *ws):
  # The state holds the amax of the whole tensor, once per step.
  if registry.under_vmap(x, *ws):
    return "under jax.vmap its state would be summed over the copies"
  if registry.in_manual_computation():
    return "inside a manual computation its amax would be one device's"
  return _supports(1)(x, *ws)


def _impls(linear, origin, block=1):
  def swiglu(x, w_gate, w_up, w_down):
    return linear(jax.nn.silu(linear(x, w_gate)) * linear(x, w_up), w_down)

  supports = _supports(block)
  return {"linear": Impl(linear, origin, supports), "swiglu": Impl(swiglu, origin, supports)}


def fp8():
  return _impls(_fp8_linear, "XLA FP8 current-scaling GEMM (hipBLASLt or Triton)")


def fp8_delayed():
  origin = "XLA FP8 delayed-scaling GEMM (hipBLASLt or Triton)"
  return {"linear": Impl(_delayed_linear, origin, _delayed_supports),
          "swiglu": Impl(_delayed_swiglu, origin, _delayed_supports)}


def _mx(mode):
  config = jax.nn.get_scaled_dot_general_config(mode)

  def linear(x, w):
    return jax.nn.scaled_dot_general(
        x, w.astype(x.dtype), (((x.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=x.dtype, configs=[config] * 3)

  return _impls(linear, f"XLA {mode.upper()} scaled dot (hipBLASLt or Triton)", config.block_size)


def mxfp8():
  return _mx("mxfp8")


def mxfp4():
  return _mx("mxfp4")
