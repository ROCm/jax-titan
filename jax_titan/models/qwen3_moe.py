"""Qwen3 with a mixture of experts, the decoder of Hugging Face's `Qwen3MoeForCausalLM`.

Each layer is RMSNorm, grouped-query attention with RMSNorm on each head's
queries and keys and rotary embeddings in the split-halves layout, then RMSNorm
and a set of experts, each a SwiGLU MLP. A router scores the experts for a
token, and the token's output is that of the `num_experts_per_tok` experts with
the highest scores, added with their scores for weights, which `norm_topk_prob`
scales to sum to one.

Parameters are those of a published checkpoint, such as
`Qwen/Qwen3-30B-A3B-Thinking-2507`, with kernels as [in, out] and layers and
experts stacked; `tensors_from_params` gives them back under the checkpoint's
names. Every token goes through every expert here, weighted by zero outside
its router's choice: the checkpoint's result at the cost of all experts.

Written after transformers' implementation (`qwen3_moe`; Apache-2.0).
"""

from collections.abc import Callable, Sequence
import dataclasses
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan import ops
from jax_titan.models import losses
from jax_titan.models import weights as weights_lib


@dataclasses.dataclass(frozen=True)
class Qwen3MoeConfig:
  """The fields of a checkpoint's `config.json` that the model reads; the
  defaults are Qwen3-30B-A3B's."""

  vocab_size: int = 151936
  hidden_size: int = 2048
  num_hidden_layers: int = 48
  num_attention_heads: int = 32
  num_key_value_heads: int = 4
  head_dim: int = 128
  moe_intermediate_size: int = 768
  num_experts: int = 128
  num_experts_per_tok: int = 8
  norm_topk_prob: bool = True
  rms_norm_eps: float = 1e-6
  rope_theta: float = 10_000_000.0

  def __post_init__(self):
    if not 1 <= self.num_experts_per_tok <= self.num_experts:
      raise ValueError(
          f"a router cannot pick {self.num_experts_per_tok} of {self.num_experts} experts")

  def num_params(self) -> int:
    e, f, d, x = self.hidden_size, self.moe_intermediate_size, self.head_dim, self.num_experts
    attention = 2 * e * d * (self.num_attention_heads + self.num_key_value_heads) + 2 * d
    per_layer = attention + e * x + 3 * e * f * x + 2 * e
    return self.num_hidden_layers * per_layer + 2 * self.vocab_size * e + e

  def flops_per_token(self, seq_len: int) -> float:
    """Training FLOPs per token as the model is defined: 6 per weight a token
    meets, its router's experts only, plus attention."""
    e, f, d = self.hidden_size, self.moe_intermediate_size, self.head_dim
    wide, narrow = self.num_attention_heads * d, self.num_key_value_heads * d
    experts = 3 * e * f * self.num_experts_per_tok
    rest = 2 * e * (wide + narrow) + e * self.num_experts
    per_layer = rest + experts + wide * seq_len
    return 6.0 * (self.num_hidden_layers * per_layer + e * self.vocab_size)


CONFIGS = {"qwen3-30b-a3b": Qwen3MoeConfig()}

# The variant of transformers' model that this module computes: per field of the config, its
# value here, which is also what transformers takes a `config.json` without the field to mean.
_VARIANT = {
    "model_type": "qwen3_moe", "hidden_act": "silu", "attention_bias": False,
    "use_sliding_window": False, "decoder_sparse_step": 1, "tie_word_embeddings": False,
}
# What transformers takes a `config.json` without the field to mean, where that is not the
# default of `Qwen3MoeConfig`.
_ABSENT = {"num_hidden_layers": 24, "norm_topk_prob": False}


def pretrained_config(path) -> Qwen3MoeConfig:
  """The config of a published checkpoint, from the `config.json` beside its
  weights. A config of another variant of transformers' model is refused."""

  def fields(values):
    rope = {**(values.get("rope_scaling") or {}), **(values.get("rope_parameters") or {})}
    other = {k: values[k] for k, ours in _VARIANT.items() if values.get(k, ours) != ours}
    if values.get("mlp_only_layers"):
      other["mlp_only_layers"] = values["mlp_only_layers"]
    if rope.get("rope_type", rope.get("type", "default")) != "default":
      other["rope_type"] = rope.get("rope_type", rope.get("type"))
    if other:
      raise NotImplementedError(f"{path}: a variant of the model that is not implemented: {other}")
    theta = rope.get("rope_theta", values.get("rope_theta"))
    if theta is None:
      raise ValueError(f"{path}: its config.json gives no rope_theta")
    head_dim = values.get("hidden_size", 2048) // values.get("num_attention_heads", 32)
    return {**_ABSENT, "head_dim": head_dim, **values, "rope_theta": float(theta)}

  return weights_lib.config(Qwen3MoeConfig, path, fields)


def _normal(key, shape, std):
  return std * jax.random.normal(key, shape, jnp.float32)


def init_params(cfg: Qwen3MoeConfig, key: jax.Array) -> dict:
  """Random fp32 parameters, layers and experts stacked.

  Kernels are normal with a standard deviation of 0.02; those that write to
  the residual stream, a layer's output projection and its experts' down
  projections, are scaled by (2 * layers) ** -0.5, as Llama's are. Norm weights
  are one. A layer draws its weights from `key` and its index.
  """
  n, e, f, d = cfg.num_hidden_layers, cfg.hidden_size, cfg.moe_intermediate_size, cfg.head_dim
  q, kv, x = cfg.num_attention_heads * d, cfg.num_key_value_heads * d, cfg.num_experts
  ks = jax.random.split(key, 10)
  out_std = 0.02 / (2 * n) ** 0.5

  def stacked(k, shape, std=0.02):
    layer_keys = jax.vmap(lambda layer: jax.random.fold_in(k, layer))(jnp.arange(n))
    return jax.vmap(lambda layer_key: _normal(layer_key, shape, std))(layer_keys)

  return {
      "embed": _normal(ks[8], (cfg.vocab_size, e), 0.02),
      "layers": {
          "attn_norm": jnp.ones((n, e), jnp.float32),
          "wq": stacked(ks[0], (e, q)),
          "wk": stacked(ks[1], (e, kv)),
          "wv": stacked(ks[2], (e, kv)),
          "q_norm": jnp.ones((n, d), jnp.float32),
          "k_norm": jnp.ones((n, d), jnp.float32),
          "wo": stacked(ks[3], (q, e), out_std),
          "mlp_norm": jnp.ones((n, e), jnp.float32),
          "w_router": stacked(ks[4], (e, x)),
          "w_gate": stacked(ks[5], (x, e, f)),
          "w_up": stacked(ks[6], (x, e, f)),
          "w_down": stacked(ks[7], (x, f, e), out_std),
      },
      "final_norm": jnp.ones((e,), jnp.float32),
      "lm_head": _normal(ks[9], (e, cfg.vocab_size), 0.02),
  }


_LAYER_AXES = {
    "attn_norm": ("embed",),
    "wq": ("embed", "heads"),
    "wk": ("embed", "kv_heads"),
    "wv": ("embed", "kv_heads"),
    "q_norm": ("head_dim",),
    "k_norm": ("head_dim",),
    "wo": ("heads", "embed"),
    "mlp_norm": ("embed",),
    "w_router": ("embed", "experts"),
    "w_gate": ("experts", "embed", "mlp"),
    "w_up": ("experts", "embed", "mlp"),
    "w_down": ("experts", "mlp", "embed"),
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
  return path[-1].key not in ("attn_norm", "q_norm", "k_norm", "mlp_norm", "final_norm")


def _rope_tables(cfg: Qwen3MoeConfig, tokens: int) -> tuple[np.ndarray, np.ndarray]:
  """cos and sin of the rotary angles, [tokens, head_dim // 2] in fp32.

  On the host, with transformers' fp32 arithmetic: inside a compiled program
  XLA folds the frequencies to other last bits.
  """
  d = cfg.head_dim
  exponent = np.arange(0, d, 2, dtype=np.float32) / np.float32(d)
  power = np.power(np.float64(cfg.rope_theta), exponent.astype(np.float64)).astype(np.float32)
  angles = np.arange(tokens, dtype=np.float32)[:, None] * (np.float32(1.0) / power)
  return np.cos(angles), np.sin(angles)


def _experts(cfg: Qwen3MoeConfig, x: jax.Array, p: dict) -> jax.Array:
  """The routed experts on the normed input: every expert's output for every
  token, weighted by the token's share of the expert."""
  scores = jax.nn.softmax(
      ops.linear(x, p["w_router"], name="router").astype(jnp.float32), axis=-1)
  top, chosen = jax.lax.top_k(scores, cfg.num_experts_per_tok)
  if cfg.norm_topk_prob:
    top = top / jnp.sum(top, axis=-1, keepdims=True)
  # [batch, tokens, experts]: a token's share of each expert, zero for those not chosen.
  chosen = jax.nn.one_hot(chosen, cfg.num_experts, dtype=x.dtype)
  share = jnp.sum(chosen * top.astype(x.dtype)[..., None], axis=-2)
  gate = jnp.einsum("bte,xef->btxf", x, p["w_gate"])
  up = jnp.einsum("bte,xef->btxf", x, p["w_up"])
  return jnp.einsum("btxf,xfe->bte", jax.nn.silu(gate) * up * share[..., None], p["w_down"])


def _layer(cfg: Qwen3MoeConfig, h: jax.Array, p: dict, cos, sin) -> jax.Array:
  b, s, _ = h.shape
  d, eps = cfg.head_dim, cfg.rms_norm_eps
  x = ops.rms_norm(h, p["attn_norm"], eps)
  q = ops.linear(x, p["wq"], name="attn.q").reshape(b, s, cfg.num_attention_heads, d)
  k = ops.linear(x, p["wk"], name="attn.k").reshape(b, s, cfg.num_key_value_heads, d)
  v = ops.linear(x, p["wv"], name="attn.v").reshape(b, s, cfg.num_key_value_heads, d)
  q, k = ops.rms_norm(q, p["q_norm"], eps), ops.rms_norm(k, p["k_norm"], eps)
  q, k = ops.rope(q, cos, sin), ops.rope(k, cos, sin)
  attn = ops.attention(q, k, v).reshape(b, s, -1)
  h = h + ops.linear(attn, p["wo"], name="attn.o")
  return h + _experts(cfg, ops.rms_norm(h, p["mlp_norm"], eps), p)


def forward(cfg: Qwen3MoeConfig, params: dict, tokens: jax.Array, *, dtype=jnp.bfloat16,
            remat: bool = False, constrain: Callable = lambda h: h) -> jax.Array:
  """Logits [batch, tokens, vocab_size] of the next token at every position, in fp32.

  `constrain` is applied to the hidden states after the embedding and after
  every layer.
  """
  h = constrain(params["embed"][tokens].astype(dtype))
  cos, sin = _rope_tables(cfg, tokens.shape[1])

  def body(h, p):
    return constrain(_layer(cfg, h, p, cos, sin)), None

  if remat:
    body = jax.checkpoint(body, policy=jax.checkpoint_policies.nothing_saveable)
  h, _ = jax.lax.scan(body, h, jax.tree.map(lambda w: w.astype(dtype), params["layers"]))
  h = ops.rms_norm(h, params["final_norm"], cfg.rms_norm_eps)
  return jnp.einsum("bse,ev->bsv", h, params["lm_head"].astype(dtype),
                    preferred_element_type=jnp.float32)


# A parameter: the checkpoint's name for it, under `model.layers.<layer>.` for a layer's and
# with the expert's number at `{}`, and whether it is a kernel, which the checkpoint stores as
# [out, in].
_LAYER = {
    "attn_norm": ("input_layernorm", False),
    "wq": ("self_attn.q_proj", True),
    "wk": ("self_attn.k_proj", True),
    "wv": ("self_attn.v_proj", True),
    "q_norm": ("self_attn.q_norm", False),
    "k_norm": ("self_attn.k_norm", False),
    "wo": ("self_attn.o_proj", True),
    "mlp_norm": ("post_attention_layernorm", False),
    "w_router": ("mlp.gate", True),
    "w_gate": ("mlp.experts.{}.gate_proj", True),
    "w_up": ("mlp.experts.{}.up_proj", True),
    "w_down": ("mlp.experts.{}.down_proj", True),
}
_OTHER = {
    "embed": ("model.embed_tokens", False),
    "final_norm": ("model.norm", False),
    "lm_head": ("lm_head", True),
}
_STORED_DTYPES = (np.dtype(np.float16), np.dtype(np.float32), np.dtype(jnp.bfloat16))


def _stored(tensors: dict, cfg: Qwen3MoeConfig, key: str, layer: bool) -> np.ndarray:
  """Parameter `key` as the checkpoint stores it: a layer's stacked over the
  layers, and an expert's over the experts too. A quantized checkpoint, whose
  weights are not their stored values, is refused."""
  if layer:
    name = _LAYER[key][0]
    experts = cfg.num_experts if "{}" in name else 1
    first = tensors[f"model.layers.0.{name.format(0)}.weight"]
    out = np.empty((cfg.num_hidden_layers, experts) + first.shape, first.dtype)
    for i in range(cfg.num_hidden_layers):
      for x in range(experts):
        out[i, x] = tensors[f"model.layers.{i}.{name.format(x)}.weight"]
    out = out if "{}" in name else out[:, 0]
  else:
    out = np.asarray(tensors[_OTHER[key][0] + ".weight"])
  if out.dtype not in _STORED_DTYPES:
    raise NotImplementedError(
        f"{key} is stored as {out.dtype}: this reader takes float16, bfloat16 and float32 weights")
  return out


def params_from_tensors(tensors: dict, cfg: Qwen3MoeConfig) -> dict:
  """`init_params`-shaped fp32 parameters, on the host, from tensors named as
  the published checkpoint names them: every expert on its own."""

  def leaf(key, table):
    stored = _stored(tensors, cfg, key, table is _LAYER).astype(np.float32)
    return np.swapaxes(stored, -1, -2) if table[key][1] else stored

  return {**{key: leaf(key, _OTHER) for key in _OTHER},
          "layers": {key: leaf(key, _LAYER) for key in _LAYER}}


def tensors_from_params(params: dict, cfg: Qwen3MoeConfig) -> dict[str, np.ndarray]:
  """The tensors of `init_params`-shaped parameters under the names and in the
  layout of the published checkpoint, in the parameters' dtype."""
  tensors = {}
  for key, (name, kernel) in _OTHER.items():
    value = np.asarray(params[key])
    tensors[name + ".weight"] = value.T if kernel else value
  for key, (name, kernel) in _LAYER.items():
    stacked = np.asarray(params["layers"][key])
    if kernel:
      stacked = np.swapaxes(stacked, -1, -2)
    for i in range(cfg.num_hidden_layers):
      for x in range(cfg.num_experts if "{}" in name else 1):
        value = stacked[i, x] if "{}" in name else stacked[i]
        tensors[f"model.layers.{i}.{name.format(x)}.weight"] = value
  return tensors


def save(path, cfg: Qwen3MoeConfig, params: dict) -> None:
  """Writes `init_params`-shaped parameters as a checkpoint in the published
  layout, `model.safetensors` and `config.json`, which `Model.place` and
  transformers read."""
  path = pathlib.Path(path)
  path.mkdir(parents=True, exist_ok=True)
  config = {"architectures": ["Qwen3MoeForCausalLM"], **_VARIANT, "mlp_only_layers": [],
            **dataclasses.asdict(cfg)}
  (path / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
  # transformers reads a safetensors file only when its header names the framework it is for.
  weights_lib.write(path / "model.safetensors", tensors_from_params(params, cfg), {"format": "pt"})


def _stored_sharding(sharding, ndim: int):
  """The sharding of a kernel as the checkpoint stores it, its last two
  dimensions the other way round, for a kernel that goes on `sharding`."""
  if not isinstance(sharding, jax.sharding.NamedSharding):
    return sharding
  spec = tuple(sharding.spec) + (None,) * (ndim - len(sharding.spec))
  spec = jax.sharding.PartitionSpec(*spec[:-2], spec[-1], spec[-2])
  return jax.sharding.NamedSharding(sharding.mesh, spec)


def _placed(stored: np.ndarray, kernel: bool, sharding, dtype) -> jax.Array:
  """`stored` on `sharding` in `dtype`, a kernel as [in, out]. The host only
  hands over the stored values; the devices turn and cast them."""
  if not kernel:
    return jax.jit(lambda w: w.astype(dtype), out_shardings=sharding)(
        jax.device_put(stored, sharding))
  put = jax.device_put(stored, _stored_sharding(sharding, stored.ndim))
  return jax.jit(lambda w: jnp.swapaxes(w, -1, -2).astype(dtype), out_shardings=sharding)(put)


class Model:
  """Qwen3 with a mixture of experts as one stage, under data parallelism or FSDP.

  Parameters are fp32; the model computes in `dtype`. `constrain`, when
  given, is applied to the hidden states after the embedding and after every
  layer.
  """

  logical_axes = staticmethod(logical_axes)
  decays = staticmethod(decays)
  # The linear layers that a recipe of quantization covers unless the run says otherwise: the
  # projections of attention. The router computes in BF16; the experts and the output head are
  # einsums, which no recipe reaches.
  default_region = ("attn",)

  def __init__(self, config: Qwen3MoeConfig, *, dtype=jnp.bfloat16, remat: bool = True,
               constrain: Callable | None = None):
    self.config = config
    self.dtype = dtype
    self._remat = remat
    self._constrain = constrain or (lambda h: h)

  def init(self, seed: int = 0) -> tuple[dict]:
    """The parameters of the one stage, randomly initialized."""
    return (init_params(self.config, jax.random.key(seed)),)

  def abstract(self, seed: int = 0) -> tuple[dict]:
    """ShapeDtypeStructs of `init(seed)`, without initializing."""
    return jax.eval_shape(lambda: self.init(seed))

  def forward(self, params: dict, tokens: jax.Array) -> jax.Array:
    """Logits [batch, tokens, vocab_size] of the next token at every position."""
    return forward(self.config, params, tokens, dtype=self.dtype, remat=self._remat,
                   constrain=self._constrain)

  def stage_fns(self) -> list[Callable[..., jax.Array]]:
    """The one stage function, `fn(params, tokens, targets)`, which returns the
    mean loss of the next tokens `targets`."""
    return [lambda p, x, t: losses.cross_entropy(self.forward(p, x), t)]

  def merge(self, stage_params: Sequence[dict]) -> dict:
    """The parameters on the host, as `load` reads them."""
    (params,) = stage_params
    return jax.tree.map(np.asarray, params)

  def load(self, path: str) -> tuple[dict]:
    """The parameters, on one device, that `jax_titan.models.weights.save_params` wrote."""
    device = jax.sharding.make_single_device_sharding(jax.local_devices()[0])
    target = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=device), self.abstract()[0])
    return (weights_lib.restore_params(path, target),)

  def place(self, path: str, targets: Sequence[dict]) -> tuple[dict]:
    """The parameters of the published weights at `path`, each read straight
    onto the sharding and in the dtype of its entry in `targets`, one tree of
    ShapeDtypeStructs shaped like `abstract()`'s."""
    tensors, cfg = weights_lib.read(path), self.config
    (target,) = targets

    def leaf(key, table, t):
      return _placed(_stored(tensors, cfg, key, table is _LAYER), table[key][1], t.sharding,
                     t.dtype)

    stage = {key: leaf(key, _OTHER, t) for key, t in target.items() if key != "layers"}
    stage["layers"] = {key: leaf(key, _LAYER, t) for key, t in target["layers"].items()}
    return (stage,)
