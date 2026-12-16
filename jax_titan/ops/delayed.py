"""The state of `--quantization=fp8_delayed`, for one GEMM: a scale and an amax
history for each of X, W and G, rows 0, 1 and 2, in float32.

The layout and the update are those of Transformer Engine's delayed scaling
(`DelayedScaleQuantizer`), so `te` takes the state as it is. A step casts each
tensor times its scale; then it writes the tensor's amax into entry 0 of the
history, sets the scale to the largest value of the format over the largest
entry of the history, keeping the old scale while that entry is zero or not
finite, rolls the history by one and clears entry 0. A new state has scales of
1 and empty histories.
"""

import jax
import jax.numpy as jnp

HISTORY = 1024
# The formats of X, W and G.
FORMATS = (jnp.float8_e4m3fn, jnp.float8_e4m3fn, jnp.float8_e5m2)


def shapes(lead: tuple[int, ...] = ()) -> dict:
  """ShapeDtypeStructs of a state, with leading dimensions `lead`."""
  return {"scale": jax.ShapeDtypeStruct((*lead, 3), jnp.float32),
          "history": jax.ShapeDtypeStruct((*lead, 3, HISTORY), jnp.float32)}


def new(lead: tuple[int, ...] = ()) -> dict:
  """A new state, with leading dimensions `lead`."""
  return {"scale": jnp.ones((*lead, 3), jnp.float32),
          "history": jnp.zeros((*lead, 3, HISTORY), jnp.float32)}


def cast(x, scale, dtype):
  """`x` times `scale`, clipped to the range of `dtype` and cast to it."""
  fmax = float(jnp.finfo(dtype).max)
  return jnp.clip(x.astype(jnp.float32) * scale, -fmax, fmax).astype(dtype)


def amax(x):
  return jnp.max(jnp.abs(x)).astype(jnp.float32)


def update(scale, history, seen, dtype):
  """The scale and the history of one tensor after a step whose amax was `seen`."""
  history = history.at[0].set(seen)
  top = jnp.max(history)
  scale = jnp.where((top > 0) & jnp.isfinite(top), float(jnp.finfo(dtype).max) / top, scale)
  return scale, jnp.roll(history, -1).at[0].set(0.0)
