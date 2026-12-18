"""Llama 3 decoder with parameters grouped by pipeline stage.

Architecture and configurations follow MaxText's `decoder_block: llama2` and its
`configs/models/llama3*.yml`: pre-norm RMSNorm, RoPE, grouped-query attention
and a SwiGLU MLP.
"""

from collections.abc import Callable, Sequence
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan import ops
from jax_titan.models import losses


@dataclasses.dataclass(frozen=True)
class Llama31RopeScaling:
  """Llama 3.1's RoPE frequency scaling for contexts past `original_context`."""

  factor: float = 8.0
  low_freq_factor: float = 1.0
  high_freq_factor: float = 4.0
  original_context: int = 8192


@dataclasses.dataclass(frozen=True)
class LlamaConfig:
  vocab_size: int
  emb_dim: int
  num_layers: int
  num_query_heads: int
  num_kv_heads: int
  head_dim: int
  mlp_dim: int
  norm_eps: float = 1e-5
  rope_theta: float = 500_000.0
  rope_scaling: Llama31RopeScaling | None = None

  def num_params(self) -> int:
    e, f, d = self.emb_dim, self.mlp_dim, self.head_dim
    attn = e * d * (2 * self.num_query_heads + 2 * self.num_kv_heads)
    per_layer = attn + 3 * e * f + 2 * e
    return self.num_layers * per_layer + 2 * self.vocab_size * e + e

  def flops_per_token(self, seq_len: int) -> float:
    """Training FLOPs per token: 6N for weights plus causal attention."""
    non_embedding = self.num_params() - self.vocab_size * self.emb_dim
    attn = 6 * self.num_layers * self.num_query_heads * self.head_dim * seq_len
    return 6 * non_embedding + attn


CONFIGS = {
    "llama3.1-8b": LlamaConfig(
        vocab_size=128256, emb_dim=4096, num_layers=32, num_query_heads=32,
        num_kv_heads=8, head_dim=128, mlp_dim=14336,
        rope_scaling=Llama31RopeScaling(),
    ),
    "llama3-test": LlamaConfig(
        vocab_size=128256, emb_dim=256, num_layers=4, num_query_heads=8,
        num_kv_heads=2, head_dim=32, mlp_dim=512,
    ),
}


def _normal(key, shape, std):
  return std * jax.random.normal(key, shape, jnp.float32)


def stage_layer_counts(
    cfg: LlamaConfig, num_stages: int, layers: Sequence[int] | None = None
) -> tuple[int, ...]:
  """Decoder layers per stage: `layers` if given, else an even split."""
  if layers is None:
    if cfg.num_layers % num_stages:
      raise ValueError(f"{cfg.num_layers} layers do not split evenly into {num_stages} stages")
    return (cfg.num_layers // num_stages,) * num_stages
  if len(layers) != num_stages or sum(layers) != cfg.num_layers or min(layers) < 1:
    raise ValueError(f"stage layers {tuple(layers)} do not split {cfg.num_layers} layers into {num_stages} stages")
  return tuple(layers)


def init_stage_params(
    cfg: LlamaConfig,
    key: jax.Array,
    stage: int,
    num_stages: int,
    layers: Sequence[int] | None = None,
) -> dict:
  """Returns fp32 parameters for one pipeline stage.

  `layers` gives the decoder layers of each stage; the default splits them
  evenly. The last stage also holds the output head, so giving it fewer
  layers balances the stages.

  A layer draws its weights from `key` and its index in the whole model, so a
  stage draws only its own layers and `key` gives the same weights for every
  cut.
  """
  counts = stage_layer_counts(cfg, num_stages, layers)
  first, n = sum(counts[:stage]), counts[stage]
  e, f, d = cfg.emb_dim, cfg.mlp_dim, cfg.head_dim
  hq, hkv = cfg.num_query_heads, cfg.num_kv_heads
  ks = jax.random.split(key, 9)
  out_std = 0.02 / (2 * cfg.num_layers) ** 0.5

  def stacked(k, shape, std):
    layer_keys = jax.vmap(lambda layer: jax.random.fold_in(k, layer))(first + jnp.arange(n))
    return jax.vmap(lambda layer_key: _normal(layer_key, shape, std))(layer_keys)

  params = {
      "layers": {
          "attn_norm": jnp.ones((n, e), jnp.float32),
          "wq": stacked(ks[0], (e, hq * d), 0.02),
          "wk": stacked(ks[1], (e, hkv * d), 0.02),
          "wv": stacked(ks[2], (e, hkv * d), 0.02),
          "wo": stacked(ks[3], (hq * d, e), out_std),
          "mlp_norm": jnp.ones((n, e), jnp.float32),
          "w_gate": stacked(ks[4], (e, f), 0.02),
          "w_up": stacked(ks[5], (e, f), 0.02),
          "w_down": stacked(ks[6], (f, e), out_std),
      }
  }
  if stage == 0:
    params["embed"] = _normal(ks[7], (cfg.vocab_size, e), 0.02)
  if stage == num_stages - 1:
    params["final_norm"] = jnp.ones((e,), jnp.float32)
    params["lm_head"] = _normal(ks[8], (e, cfg.vocab_size), 0.02)
  return params


_LAYER_AXES = {
    "attn_norm": ("embed",),
    "wq": ("embed", "heads"),
    "wk": ("embed", "kv_heads"),
    "wv": ("embed", "kv_heads"),
    "wo": ("heads", "embed"),
    "mlp_norm": ("embed",),
    "w_gate": ("embed", "mlp"),
    "w_up": ("embed", "mlp"),
    "w_down": ("mlp", "embed"),
}
_OTHER_AXES = {
    "embed": ("vocab_in", "embed"),
    "final_norm": ("embed",),
    "lm_head": ("embed", "vocab"),
}


def logical_axes(path: tuple, leaf) -> tuple | None:
  """Logical axes of a parameter, or of an optimizer-state leaf mirroring one.

  Returns None for leaves that are not parameter-shaped, such as step counts.
  """
  keys = [k.key for k in path if isinstance(k, jax.tree_util.DictKey)]
  if not keys:
    return None
  if "layers" in keys[:-1]:
    axes = ("layers",) + _LAYER_AXES.get(keys[-1], ())
  else:
    axes = _OTHER_AXES.get(keys[-1], ())
  return axes if len(axes) == getattr(leaf, "ndim", -1) else None


def decays(path: tuple, leaf) -> bool:
  """Whether a parameter takes weight decay: every one but the norms' weights."""
  del leaf
  return path[-1].key not in ("attn_norm", "mlp_norm", "final_norm")


def _rope_freqs(cfg: LlamaConfig) -> jax.Array:
  dim = cfg.head_dim
  freqs = cfg.rope_theta ** (-jnp.arange(0, dim, 2, dtype=jnp.float32) / dim)
  s = cfg.rope_scaling
  if s is None:
    return freqs
  wavelen = 2 * jnp.pi / freqs
  smooth = (s.original_context / wavelen - s.low_freq_factor) / (s.high_freq_factor - s.low_freq_factor)
  blended = (1 - smooth) * freqs / s.factor + smooth * freqs
  scaled = jnp.where(wavelen > s.original_context / s.low_freq_factor, freqs / s.factor, blended)
  return jnp.where(wavelen < s.original_context / s.high_freq_factor, freqs, scaled)


def _rope_tables(cfg: LlamaConfig, seq: int) -> tuple[jax.Array, jax.Array]:
  """cos and sin of the rotary angles, [seq, head_dim // 2]."""
  angles = jnp.arange(seq, dtype=jnp.float32)[:, None] * _rope_freqs(cfg)[None, :]
  return jnp.cos(angles), jnp.sin(angles)


# The linear layers of a decoder layer, by weight, with the names their calls carry.
_LINEAR = {"wq": "attn.q", "wk": "attn.k", "wv": "attn.v", "wo": "attn.o",
           "w_gate": "mlp", "w_up": "mlp", "w_down": "mlp"}


def _decoder_layer(cfg: LlamaConfig, h: jax.Array, p: dict, state: dict | None = None
                   ) -> jax.Array:
  """One decoder layer; `state` holds the fp8_delayed state of its linear layers in the
  region, by weight."""
  b, s, _ = h.shape
  state = state or {}
  x = ops.rms_norm(h, p["attn_norm"], cfg.norm_eps)
  q = ops.linear(x, p["wq"], name="attn.q", state=state.get("wq")).reshape(
      b, s, cfg.num_query_heads, cfg.head_dim)
  k = ops.linear(x, p["wk"], name="attn.k", state=state.get("wk")).reshape(
      b, s, cfg.num_kv_heads, cfg.head_dim)
  v = ops.linear(x, p["wv"], name="attn.v", state=state.get("wv")).reshape(
      b, s, cfg.num_kv_heads, cfg.head_dim)
  cos, sin = _rope_tables(cfg, s)
  q, k = ops.rope(q, cos, sin), ops.rope(k, cos, sin)
  attn = ops.attention(q, k, v).reshape(b, s, cfg.num_query_heads * cfg.head_dim)
  h = h + ops.linear(attn, p["wo"], name="attn.o", state=state.get("wo"))
  x = ops.rms_norm(h, p["mlp_norm"], cfg.norm_eps)
  mlp = (state["w_gate"], state["w_up"], state["w_down"]) if "w_gate" in state else None
  return h + ops.swiglu(x, p["w_gate"], p["w_up"], p["w_down"], name="mlp", state=mlp)


def _run_layers(
    cfg: LlamaConfig, layers: dict, h: jax.Array, remat: bool, compute_dtype,
    state: dict | None = None,
):
  """The decoder layers, scanned; `state`, stacked like the weights, is scanned with them,
  so that each decoder layer has its own."""
  def body(carry, xs):
    p, s = xs if state else (xs, None)
    return _decoder_layer(cfg, carry, p, s), None

  if remat:
    body = jax.checkpoint(body, policy=jax.checkpoint_policies.nothing_saveable)
  # Casting inside the rematerialized body instead costs a second cast in
  # the backward pass: on MI355X, 2-3% slower and 5-10 GiB more per GPU.
  layers = jax.tree.map(lambda w: w.astype(compute_dtype), layers)
  h, _ = jax.lax.scan(body, h, (layers, state) if state else layers)
  return h


def stage_forward(
    params: dict,
    inputs: jax.Array,
    targets: jax.Array | None,
    *,
    cfg: LlamaConfig,
    stage: int,
    num_stages: int,
    remat: bool = True,
    constrain=None,
    compute_dtype=jnp.bfloat16,
) -> jax.Array:
  """Runs one stage: token ids in for stage 0, a loss out for the last stage.

  `constrain` places a sharding constraint on activations at stage boundaries.
  Under fp8_delayed, `params["delayed_state"]` holds the states of
  `Model.delayed_state_layers`.
  """
  if stage == 0:
    h = params["embed"][inputs].astype(compute_dtype)
  else:
    h = inputs
  if constrain is not None:
    h = constrain(h)
  h = _run_layers(cfg, params["layers"], h, remat, compute_dtype, params.get("delayed_state"))
  if stage < num_stages - 1:
    return constrain(h) if constrain is not None else h
  h = ops.rms_norm(h, params["final_norm"], cfg.norm_eps)
  logits = jnp.einsum(
      "bse,ev->bsv", h, params["lm_head"].astype(compute_dtype),
      preferred_element_type=jnp.float32,
  )
  return losses.cross_entropy(logits, targets)


class Model:
  """Llama, cut into `num_stages` stages of `layers` decoder layers each, even
  by default. Stage 0 embeds the tokens, and the last stage holds the output
  head and returns the loss.

  Parameters are fp32; the model computes in `dtype`. `constrain`, when given,
  is applied to the hidden states at the boundaries of a stage.
  """

  logical_axes = staticmethod(logical_axes)
  decays = staticmethod(decays)
  # The linear layers that a recipe of quantization covers unless the run says otherwise: all
  # of them; the output head is an einsum, which no recipe reaches.
  default_region = ("attn", "mlp")

  def __init__(self, config: LlamaConfig, *, num_stages: int = 1,
               layers: Sequence[int] | None = None, dtype=jnp.bfloat16, remat: bool = True,
               constrain: Callable | None = None):
    self.config = config
    self.num_stages = num_stages
    self.layers = stage_layer_counts(config, num_stages, layers)
    self.dtype = dtype
    self._remat = remat
    self._constrain = constrain

  def init(self, seed: int = 0) -> tuple[dict, ...]:
    """The parameters of each stage, randomly initialized: the same weights
    for every cut of the model."""
    key = jax.random.key(seed)
    return tuple(
        init_stage_params(self.config, key, i, self.num_stages, self.layers)
        for i in range(self.num_stages))

  def abstract(self, seed: int = 0) -> tuple[dict, ...]:
    """ShapeDtypeStructs of `init(seed)`, without initializing."""
    return jax.eval_shape(lambda: self.init(seed))

  def stage_fns(self) -> list[Callable[..., jax.Array]]:
    """One function per stage, `fn(params, x)`; the last one is
    `fn(params, x, targets)` and returns the loss."""
    last = self.num_stages - 1
    fns = []
    for i in range(self.num_stages):
      fn = functools.partial(
          stage_forward, cfg=self.config, stage=i, num_stages=self.num_stages,
          remat=self._remat, constrain=self._constrain, compute_dtype=self.dtype)
      fns.append(fn if i == last else functools.partial(_without_targets, fn))
    return fns

  def delayed_state_layers(self, quantizes: Callable[[int, str], bool]
                           ) -> tuple[dict[str, int], ...]:
    """For fp8_delayed: for each stage, the weights of the linear layers whose name
    `quantizes(stage, name)` covers, each with the number of decoder layers that stack it.
    Each of them has one state per decoder layer (`jax_titan.ops.delayed`), which the stage
    function finds, stacked like the weights, in `params["delayed_state"]`."""
    return tuple({w: n for w, name in _LINEAR.items() if quantizes(i, name)}
                 for i, n in enumerate(self.layers))

  def merge(self, stage_params: Sequence[dict]) -> dict:
    """The parameters of the one-stage model, on the host, from stage
    parameters on whatever meshes."""
    return {
        "layers": {
            k: np.concatenate([np.asarray(p["layers"][k]) for p in stage_params])
            for k in _LAYER_AXES},
        "embed": np.asarray(stage_params[0]["embed"]),
        "final_norm": np.asarray(stage_params[-1]["final_norm"]),
        "lm_head": np.asarray(stage_params[-1]["lm_head"]),
    }


def _without_targets(fn, params, x):
  return fn(params, x, None)
