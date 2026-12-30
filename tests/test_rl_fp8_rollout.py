"""The FP8 block recipes round as an FP8 rollout does: weights as AtomRL
quantizes those it sends vLLM, and activations as vLLM's `fp8_per_block`
quantizes them. The weights' check needs torch and AtomRL."""

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from jax_titan.ops.providers import xla


def _block_weight():
  """A bf16 weight [in 256, out 320]: rows of different magnitudes, a partial
  block of outputs, a block of zeros, and a block whose largest magnitude is
  1.75 * 2**-3, so that its scale is 2**-11 exactly."""
  rng = np.random.default_rng(0)
  w = rng.standard_normal((256, 320)) * 2.0 ** rng.integers(-12, 4, (256, 1))
  w[:128, :128] = 0
  w[128:, :128] = rng.uniform(-0.2, 0.2, (128, 128))
  w[200, 50] = 0.21875
  return w.astype(ml_dtypes.bfloat16)


@pytest.mark.parametrize("pow2", [False, True])
def test_the_weights_are_the_ones_atomrl_sends(pow2):
  torch = pytest.importorskip("torch")
  quantizer = pytest.importorskip("atomrl.engine.inference.fp8_weight_quantizer")

  w = _block_weight()
  q, scale = xla.quantize_weight_blocks(jnp.asarray(w), pow2)
  want_q, want_scale = quantizer._per_block_cast_to_fp8(
      torch.from_numpy(w.T.astype(np.float32)).to(torch.bfloat16), pow2_scales=pow2)
  assert want_q.dtype == torch.float8_e4m3fn
  np.testing.assert_array_equal(np.asarray(scale).T, want_scale.numpy())
  np.testing.assert_array_equal(np.asarray(q).T.view(np.uint8), want_q.view(torch.uint8).numpy())
  assert float(scale[1, 0]) == 2.0 ** -11


@pytest.mark.parametrize("pow2", [False, True])
def test_the_inputs_are_quantized_as_vllm_quantizes_them(pow2):
  """vLLM's per_token_group_quant_fp8, written out: per token and 128 inputs,
  the largest magnitude, at least 1e-10, times 1/448, rounded up to a power of
  two under AtomRL's patch; x is divided by it."""
  rng = np.random.default_rng(1)
  x = rng.standard_normal((4, 3, 256)) * 2.0 ** rng.integers(-10, 6, (4, 3, 1))
  x[0, 0, :128] = 0
  x[1, 2, 128:] = rng.uniform(-1.5, 1.5, 128)
  x[1, 2, 200] = -1.75
  x = x.astype(ml_dtypes.bfloat16)
  q, scale = xla.quantize_input_groups(jnp.asarray(x), pow2)

  groups = x.astype(np.float32).reshape(4, 3, 2, 128)
  want = np.maximum(np.abs(groups).max(-1, keepdims=True), np.float32(1e-10)) * np.float32(1 / 448)
  if pow2:
    want = np.exp2(np.ceil(np.log2(want)))
    assert want[1, 2, 1, 0] == 2.0 ** -8
  np.testing.assert_array_equal(np.asarray(scale), want)
  np.testing.assert_array_equal(np.asarray(q).view(np.uint8),
                                np.clip(groups / want, -448, 448).astype(
                                    ml_dtypes.float8_e4m3fn).view(np.uint8))
