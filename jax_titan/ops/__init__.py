"""Semantic operators. Models call these instead of a kernel library.

Each op runs on the provider the current policy prefers (see
`jax_titan.ops.registry`), and on `native` JAX by default:

  ops.set_policy("attention=te:aiter,linear=te")

A policy with a recipe of quantization also runs each call of `linear` and
`swiglu` whose name is in its region on a provider of that recipe, `xla`
unless the policy names another:

  with ops.policy(ops.Policy(recipe="mxfp8", default_region=("attn", "mlp"))):
    ops.linear(x, w, name="attn.q")   # MXFP8 on xla

A call that `fp8_delayed` quantizes also takes the state of its GEMMs
(`jax_titan.ops.delayed`), which the model passes as `state`.

Built-in providers: `native`; `te` (ROCm Transformer Engine), in BF16 and for
the recipes `fp8`, `fp8_delayed` and `mxfp8`; `aiter` (JAX-AITER), in BF16 and
for `mxfp4`; `triton` (AITER's Triton kernels) and `gluon` (gfx950 Gluon GEMMs),
both through JAX-Triton; `flydsl` (FlyDSL GEMMs compiled ahead of time, through
XLA's FFI);
`xla` (GEMMs that XLA compiles from quantized operands) for `fp8`,
`fp8_delayed`, `mxfp8` and `mxfp4`, and for `fp8_block` and `fp8_block_pow2`
BF16 GEMMs with the FP8 rounding of a quantized rollout. Packages can add more,
in BF16, under the `jax_titan.ops_providers` entry-point group.
"""

import importlib

from jax_titan.ops import native as _native
from jax_titan.ops import registry
from jax_titan.ops.registry import Impl
from jax_titan.ops.registry import Policy
from jax_titan.ops.registry import Provider
from jax_titan.ops.registry import check_region
from jax_titan.ops.registry import current_policy
from jax_titan.ops.registry import for_stage
from jax_titan.ops.registry import policy
from jax_titan.ops.registry import register
from jax_titan.ops.registry import reset_selections
from jax_titan.ops.registry import selections
from jax_titan.ops.registry import set_policy
from jax_titan.ops.registry import summary


def _native_impls():
  return {
      "attention": Impl(_native.attention, "XLA"),
      "rms_norm": Impl(_native.rms_norm, "XLA"),
      "swiglu": Impl(_native.swiglu, "XLA"),
      "linear": Impl(_native.linear, "XLA"),
      "rope": Impl(_native.rope, "XLA"),
  }


def _lazy(module: str, factory: str):
  return lambda: getattr(importlib.import_module(module), factory)()


register(Provider(registry.NATIVE, _native_impls))
for _name, _recipe, _module, _factory in (
    ("te", None, "jax_titan.ops.providers.te", "bf16"),
    ("te", "fp8", "jax_titan.ops.providers.te", "fp8"),
    ("te", "fp8_delayed", "jax_titan.ops.providers.te", "fp8_delayed"),
    ("te", "mxfp8", "jax_titan.ops.providers.te", "mxfp8"),
    ("aiter", None, "jax_titan.ops.providers.aiter", "bf16"),
    ("aiter", "mxfp4", "jax_titan.ops.providers.aiter", "mxfp4"),
    ("triton", None, "jax_titan.ops.providers.triton", "aiter"),
    ("gluon", None, "jax_titan.ops.providers.triton", "gluon"),
    ("flydsl", None, "jax_titan.ops.providers.flydsl", "bf16"),
    ("xla", "fp8", "jax_titan.ops.providers.xla", "fp8"),
    ("xla", "fp8_delayed", "jax_titan.ops.providers.xla", "fp8_delayed"),
    ("xla", "mxfp8", "jax_titan.ops.providers.xla", "mxfp8"),
    ("xla", "mxfp4", "jax_titan.ops.providers.xla", "mxfp4"),
    ("xla", "fp8_block", "jax_titan.ops.providers.xla", "fp8_block"),
    ("xla", "fp8_block_pow2", "jax_titan.ops.providers.xla", "fp8_block_pow2"),
):
  register(Provider(_name, _lazy(_module, _factory), _recipe))


def attention(q, k, v, *, causal: bool = True, scale: float | None = None, mask=None):
  """Attention over [batch, seq, heads, head_dim]; k and v may have fewer heads.

  `scale` defaults to head_dim ** -0.5. `mask` is boolean, [batch or 1, heads
  or 1, seq, seq], and true where a query position attends to a key position.
  """
  masked = {} if mask is None else {"mask": mask}
  return registry.dispatch("attention", q, k, v, causal=causal, scale=scale, **masked)


def rms_norm(x, weight, eps: float):
  return registry.dispatch("rms_norm", x, weight, eps)


def swiglu(x, w_gate, w_up, w_down, *, name: str | None = None, state=None):
  """silu(x @ w_gate) * (x @ w_up), times w_down.

  `name` names the three linear layers in the policy's region, as one. `state`
  is the state of each of the three GEMMs under `fp8_delayed`, as `linear`'s.
  """
  return registry.dispatch("swiglu", x, w_gate, w_up, w_down, name=name, state=state)


def linear(x, w, *, name: str | None = None, state=None):
  """x [..., in] times w [in, out].

  `name` names the linear layer in the policy's region; a call without one
  is never quantized. `state` is the state of the GEMM when `fp8_delayed`
  quantizes the call, and None otherwise; its gradient is the state after the
  step. Each state belongs to one call, once per step, whose output reaches the loss:
  gradients add up, and an unused call's gradient is zero.
  """
  return registry.dispatch("linear", x, w, name=name, state=state)


def rope(x, cos, sin):
  """Rotary embedding on [batch, seq, heads, head_dim], split-halves layout.

  `cos` and `sin` are [seq, head_dim // 2], or [batch, seq, head_dim // 2]
  when positions differ between samples.
  """
  return registry.dispatch("rope", x, cos, sin)


__all__ = [
    "Impl", "Policy", "Provider", "attention", "check_region", "current_policy", "for_stage",
    "linear", "policy", "register", "reset_selections", "rms_norm", "rope", "selections",
    "set_policy", "summary", "swiglu",
]
