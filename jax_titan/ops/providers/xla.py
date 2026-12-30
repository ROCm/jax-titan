"""Quantized GEMMs compiled by XLA, for `linear` and the three in `swiglu`.

`fp8()`: per-tensor current scaling; each operand is divided by its largest
magnitude over the largest E4M3 value and cast to E4M3, the incoming gradient
to E5M2. `fp8_delayed()`: the same formats, each operand scaled by the state of
its GEMM from earlier steps (`jax_titan.ops.delayed`). `mxfp8()` and `mxfp4()`:
MaxText's `jax_mxfp8` and `jax_mxfp4`, `jax.nn.scaled_dot_general` with E4M3
or E2M1 data in blocks of 32 along the contracting dimension and an E8M0 scale
per block, for the gradient too. XLA runs every GEMM on hipBLASLt or on its
Triton GEMMs.

`fp8_block()` and `fp8_block_pow2()` match a rollout's quantization rather
than speed: vLLM's `fp8_per_block`, with power-of-two scales for the second.
Weights are quantized to E4M3 by 128x128 block, as AtomRL's
`_per_block_cast_to_fp8` quantizes them, and activations by token and group of
128 inputs, as vLLM's `per_token_group_quant_fp8` does. Both are dequantized
for a BF16 GEMM, so the forward has the rollout's quantization error but for
rounding the dequantized values to BF16, which power-of-two scales leave
exact. The gradient passes through the quantization unchanged.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan.ops import delayed
from jax_titan.ops import registry
from jax_titan.ops.registry import Impl


def _amax(x):
  return jnp.max(jnp.abs(x)).astype(jnp.float32)


def _cast(x, scale, dtype):
  """`x` times `scale`, clipped to the range of `dtype` and cast to it."""
  fmax = float(jnp.finfo(dtype).max)
  return jnp.clip(x.astype(jnp.float32) * scale, -fmax, fmax).astype(dtype)


def _quantize(x, dtype):
  amax = _amax(x)
  inverse = jnp.where(amax > 0, float(jnp.finfo(dtype).max) / amax, 1.0)
  return _cast(x, inverse, dtype), 1 / inverse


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
  xq = _cast(x, scale[0], jnp.float8_e4m3fn)
  wq = _cast(w, scale[1], jnp.float8_e4m3fn)
  seen_x = delayed.update(scale[0], history[0], _amax(x), jnp.float8_e4m3fn)
  seen_w = delayed.update(scale[1], history[1], _amax(w), jnp.float8_e4m3fn)
  y = _dot(xq, wq, ((1,), (0,)), (1 / scale[0]) * (1 / scale[1]), x.dtype)
  return y, (xq, wq, scale, history[2], seen_x, seen_w)


def _delayed_bwd(residuals, g):
  xq, wq, scale, history_g, seen_x, seen_w = residuals
  gq = _cast(g, scale[2], jnp.float8_e5m2)
  seen_g = delayed.update(scale[2], history_g, _amax(g), jnp.float8_e5m2)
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


def _impls(linear, origin, block=1, supports=None):
  def swiglu(x, w_gate, w_up, w_down):
    return linear(jax.nn.silu(linear(x, w_gate)) * linear(x, w_up), w_down)

  supports = supports or _supports(block)
  return {"linear": Impl(linear, origin, supports), "swiglu": Impl(swiglu, origin, supports)}


def fp8():
  return _impls(_fp8_linear, "XLA FP8 current-scaling GEMM (hipBLASLt or Triton)")


def fp8_delayed():
  origin = "XLA FP8 delayed-scaling GEMM (hipBLASLt or Triton)"
  return {"linear": Impl(_delayed_linear, origin, _delayed_supports),
          "swiglu": Impl(delayed.swiglu(_delayed_linear), origin, _delayed_supports)}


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


BLOCK = 128
_E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)


def _rounded_up_to_power_of_two(scale):
  # exp2(ceil(log2(scale))), but from the exponent: a log2 one ulp off at a
  # power of two, a scale that BF16 blocks have (1.75 * 2**k / 448), doubles it.
  mantissa, exponent = jnp.frexp(scale)
  return jnp.ldexp(jnp.ones_like(scale), jnp.where(mantissa == 0.5, exponent - 1, exponent))


def quantize_weight_blocks(w, pow2: bool = False):
  """w [in, out] in E4M3 by 128x128 block, and each block's fp32 scale.

  The scale is the block's largest magnitude, at least 1e-12, over 448,
  rounded up to a power of two with `pow2`; the values are multiplied by its
  fp32 reciprocal. AtomRL's `_per_block_cast_to_fp8` quantizes the [out, in]
  weight it sends a rollout so. With fp32 scales, vLLM's online quantization of
  BF16 weights rounds the same; with power-of-two ones, it rounds again the
  values of fp32 ones.
  """
  k, n = w.shape
  padded = jnp.pad(w, ((0, -k % BLOCK), (0, -n % BLOCK)))
  blocks = padded.reshape(padded.shape[0] // BLOCK, BLOCK, padded.shape[1] // BLOCK, BLOCK)
  amax = jnp.maximum(jnp.max(jnp.abs(blocks), axis=(1, 3)).astype(jnp.float32), 1e-12)
  scale = amax / _E4M3_MAX
  if pow2:
    scale = _rounded_up_to_power_of_two(scale)
  q = jnp.clip(blocks.astype(jnp.float32) * (1 / scale)[:, None, :, None], -_E4M3_MAX, _E4M3_MAX)
  return q.astype(jnp.float8_e4m3fn).reshape(padded.shape)[:k, :n], scale


def quantize_input_groups(x, pow2: bool = False):
  """x [..., in] in E4M3 by token and group of 128 inputs, and each group's fp32
  scale [..., in // 128, 1].

  The scale is the group's largest magnitude, at least 1e-10, times 1/448,
  rounded up to a power of two with `pow2`; the values are divided by it.
  vLLM's `per_token_group_quant_fp8` quantizes `fp8_per_block`'s activations
  so, with power-of-two scales where AtomRL turns them on.
  """
  groups = x.reshape(*x.shape[:-1], x.shape[-1] // BLOCK, BLOCK).astype(jnp.float32)
  amax = jnp.maximum(jnp.max(jnp.abs(groups), axis=-1, keepdims=True), 1e-10)
  scale = amax * np.float32(1 / _E4M3_MAX)
  if pow2:
    scale = _rounded_up_to_power_of_two(scale)
  return jnp.clip(groups / scale, -_E4M3_MAX, _E4M3_MAX).astype(jnp.float8_e4m3fn), scale


def _straight_through(qdq):
  """`qdq` with the gradient of the identity."""
  fn = jax.custom_vjp(qdq)
  fn.defvjp(lambda x: (qdq(x), None), lambda _, g: (g,))
  return fn


def _fp8_block(pow2):
  def weight(w):
    q, scale = quantize_weight_blocks(w, pow2)
    k, n = w.shape
    scales = jnp.repeat(jnp.repeat(scale, BLOCK, axis=0), BLOCK, axis=1)[:k, :n]
    return (q.astype(jnp.float32) * scales).astype(w.dtype)

  def inputs(x):
    q, scale = quantize_input_groups(x, pow2)
    return (q.astype(jnp.float32) * scale).astype(x.dtype).reshape(x.shape)

  weight, inputs = _straight_through(weight), _straight_through(inputs)

  def linear(x, w):
    return inputs(x) @ weight(w.astype(x.dtype))

  def supports(x, *ws):
    if x.dtype != jnp.bfloat16:
      return f"needs bf16 x, not {x.dtype}"
    if any(w.ndim != 2 for w in ws):
      return "needs 2-D weights"
    if any(w.shape[0] % BLOCK for w in ws):
      return (f"needs input dimensions that are multiples of {BLOCK}, not "
              f"{[w.shape[0] for w in ws]}")
    return None

  scales = "power-of-two scales" if pow2 else "fp32 scales"
  return _impls(linear, f"XLA BF16 GEMM of FP8 block-quantized operands ({scales})",
                supports=supports)


def fp8_block():
  return _fp8_block(pow2=False)


def fp8_block_pow2():
  return _fp8_block(pow2=True)
