"""Semantic operators. Models call these instead of a kernel library.

Each op runs on the provider the current policy prefers (see
`jax_titan.ops.registry`), and on `native` JAX by default:

  ops.set_policy("attention=te:aiter,linear=te_mxfp8")

Built-in providers: `native`; `te`, `te_mxfp8` and `te_fp8` (ROCm Transformer
Engine); `aiter` and `aiter_mxfp4` (JAX-AITER); `triton` (AITER's Triton
kernels), `gluon` (gfx950's inter-wave Gluon GEMM) and `gluon_intra`
(gfx950's compiler-scheduled intra-wave Gluon GEMM), all through JAX-Triton;
`flydsl` (FlyDSL GEMMs compiled ahead of time, through XLA's FFI); `xla_fp8`,
`xla_mxfp8` and `xla_mxfp4` (quantized GEMMs compiled by XLA). Packages can add
more under the `jax_titan.ops_providers` entry-point group.
"""

import importlib

import jax.numpy as jnp

from jax_titan.ops import native as _native
from jax_titan.ops import registry
from jax_titan.ops.registry import Impl
from jax_titan.ops.registry import Policy
from jax_titan.ops.registry import Provider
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
      "swiglu_transposed": Impl(_native.swiglu_transposed, "XLA"),
      "linear": Impl(_native.linear, "XLA"),
      "rope": Impl(_native.rope, "XLA"),
  }


def _lazy(module: str, factory: str):
  return lambda: getattr(importlib.import_module(module), factory)()


register(Provider(registry.NATIVE, _native_impls))
for _name, _module, _factory in (
    ("te", "jax_titan.ops.providers.te", "bf16"),
    ("te_mxfp8", "jax_titan.ops.providers.te", "mxfp8"),
    ("te_fp8", "jax_titan.ops.providers.te", "fp8"),
    ("aiter", "jax_titan.ops.providers.aiter", "bf16"),
    ("aiter_mxfp4", "jax_titan.ops.providers.aiter", "mxfp4"),
    ("triton", "jax_titan.ops.providers.triton", "aiter"),
    ("gluon", "jax_titan.ops.providers.triton", "gluon"),
    ("gluon_intra", "jax_titan.ops.providers.triton", "gluon_intra"),
    ("flydsl", "jax_titan.ops.providers.flydsl", "bf16"),
    ("xla_fp8", "jax_titan.ops.providers.xla", "fp8"),
    ("xla_mxfp8", "jax_titan.ops.providers.xla", "mxfp8"),
    ("xla_mxfp4", "jax_titan.ops.providers.xla", "mxfp4"),
):
  register(Provider(_name, _lazy(_module, _factory)))


def attention(q, k, v, *, causal: bool = True, scale: float | None = None, mask=None):
  """Attention over [batch, seq, heads, head_dim]; k and v may have fewer heads.

  `scale` defaults to head_dim ** -0.5. `mask` is boolean, [batch or 1, heads
  or 1, seq, seq], and true where a query position attends to a key position.
  """
  masked = {} if mask is None else {"mask": mask}
  return registry.dispatch("attention", q, k, v, causal=causal, scale=scale, **masked)


def rms_norm(x, weight, eps: float):
  return registry.dispatch("rms_norm", x, weight, eps)


def swiglu(x, w_gate, w_up, w_down):
  """silu(x @ w_gate) * (x @ w_up), times w_down."""
  return registry.dispatch("swiglu", x, w_gate, w_up, w_down)


def swiglu_transposed(x, w_gate_t, w_up_t, w_down_t):
  """SwiGLU with gate, up and down weights stored [out, in]."""
  providers = current_policy().prefs.get("swiglu", ())
  if not providers:
    return registry.dispatch(
        "swiglu_transposed", x, w_gate_t, w_up_t, w_down_t)
  with policy(Policy({"swiglu_transposed": providers})):
    return registry.dispatch(
        "swiglu_transposed", x, w_gate_t, w_up_t, w_down_t)


def prepare_swiglu(w_gate, w_up, w_down, dtype):
  """Return the semantic SwiGLU function and its temporary compute weights."""
  providers = current_policy().prefs.get("swiglu", ())
  if (providers[:1] == ("gluon_intra",)
      and registry.under_vmap(w_gate, w_up, w_down)):
    weights = tuple(
        jnp.swapaxes(w, -1, -2).astype(dtype)
        for w in (w_gate, w_up, w_down)
    )
    return swiglu_transposed, weights
  return swiglu, tuple(w.astype(dtype) for w in (w_gate, w_up, w_down))


def linear(x, w):
  """x [..., in] times w [in, out]."""
  return registry.dispatch("linear", x, w)


def rope(x, cos, sin):
  """Rotary embedding on [batch, seq, heads, head_dim], split-halves layout.

  `cos` and `sin` are [seq, head_dim // 2], or [batch, seq, head_dim // 2]
  when positions differ between samples.
  """
  return registry.dispatch("rope", x, cos, sin)


__all__ = [
    "Impl", "Policy", "Provider", "attention", "current_policy", "for_stage", "linear",
    "policy", "prepare_swiglu", "register", "reset_selections", "rms_norm", "rope",
    "selections", "set_policy", "summary", "swiglu", "swiglu_transposed",
]
