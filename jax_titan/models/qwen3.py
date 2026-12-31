"""Qwen3, the dense decoder of Hugging Face's `Qwen3ForCausalLM`, on `jax_titan.ops`.

Each layer is RMSNorm, grouped-query attention with RMSNorm on each head's
queries and keys and rotary embeddings in the split-halves layout, then RMSNorm
and a SwiGLU MLP. Attention's projections are `ops.linear` and the MLP is
`ops.swiglu`, named as Llama names them (`attn.q`, `attn.k`, `attn.v`,
`attn.o`, `mlp`), so the ops policy in effect where the model is traced picks
their backend, and its recipe of quantization those in its region. The
embedding, the norms and the output head stay in the compute dtype; under
`tie_word_embeddings` the output head is the embedding.

The parameters are nested dicts of fp32 arrays, with the layers stacked along a
first axis that `lax.scan` runs over. `Model.load` reads them from a checkpoint
in the layout Hugging Face publishes, and `Model.hf_tensors` writes them back.

This is the model of `jax_titan.rl`'s AtomRL actor, not one of `--model`'s: it
returns logits over packed rows, not a loss over pipeline stages.
"""

from collections.abc import Callable, Iterator, Mapping
import dataclasses
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan import ops
from jax_titan import parallel
from jax_titan.models import weights


@dataclasses.dataclass(frozen=True)
class Qwen3Config:
  """The fields of a Qwen3 `config.json` that the model reads, by their names there."""

  vocab_size: int
  hidden_size: int
  num_hidden_layers: int
  num_attention_heads: int
  num_key_value_heads: int
  head_dim: int
  intermediate_size: int
  rms_norm_eps: float = 1e-6
  rope_theta: float = 1_000_000.0
  tie_word_embeddings: bool = False


def config_from_hf(values: Mapping) -> Qwen3Config:
  """The config of a Qwen3 `config.json`, as a dict.

  A config of what this model does not compute is refused: another model type
  or activation, biases in attention, sliding-window attention, or scaled
  rotary embeddings.
  """
  if values.get("model_type") != "qwen3":
    raise NotImplementedError(
        f"model_type {values.get('model_type')!r}: this is the dense Qwen3 decoder, 'qwen3'")
  rope = {**(values.get("rope_scaling") or {}), **(values.get("rope_parameters") or {})}
  unsupported = {
      f"hidden_act {values.get('hidden_act')!r}": values.get("hidden_act", "silu") != "silu",
      "attention_bias": bool(values.get("attention_bias")),
      "use_sliding_window": bool(values.get("use_sliding_window")),
      f"rope_type {rope.get('rope_type', rope.get('type'))!r}":
          rope.get("rope_type", rope.get("type", "default")) != "default",
  }
  if any(unsupported.values()):
    raise NotImplementedError(
        "JAX-Titan's Qwen3 does not compute the "
        + ", ".join(name for name, refused in unsupported.items() if refused) + " of this config")
  heads = int(values["num_attention_heads"])
  return Qwen3Config(
      vocab_size=int(values["vocab_size"]),
      hidden_size=int(values["hidden_size"]),
      num_hidden_layers=int(values["num_hidden_layers"]),
      num_attention_heads=heads,
      num_key_value_heads=int(values.get("num_key_value_heads") or heads),
      head_dim=int(values.get("head_dim") or int(values["hidden_size"]) // heads),
      intermediate_size=int(values["intermediate_size"]),
      rms_norm_eps=float(values.get("rms_norm_eps", 1e-6)),
      rope_theta=float(rope.get("rope_theta", values.get("rope_theta", 1_000_000.0))),
      tie_word_embeddings=bool(values.get("tie_word_embeddings", False)),
  )


def pretrained_config(path) -> Qwen3Config:
  """The config of the checkpoint at `path`, a directory or its `config.json`."""
  path = pathlib.Path(path)
  return config_from_hf(json.loads((path / "config.json" if path.is_dir() else path).read_text()))


# Each layer's parameters: their names under `model.layers.<i>.` in a published
# checkpoint, whether they are transposed there ([out, in] for our [in, out]),
# and their logical axes.
_LAYER = {
    "attn_norm": ("input_layernorm.weight", False, ("embed",)),
    "wq": ("self_attn.q_proj.weight", True, ("embed", "heads")),
    "wk": ("self_attn.k_proj.weight", True, ("embed", "kv_heads")),
    "wv": ("self_attn.v_proj.weight", True, ("embed", "kv_heads")),
    "q_norm": ("self_attn.q_norm.weight", False, ("head_dim",)),
    "k_norm": ("self_attn.k_norm.weight", False, ("head_dim",)),
    "wo": ("self_attn.o_proj.weight", True, ("heads", "embed")),
    "mlp_norm": ("post_attention_layernorm.weight", False, ("embed",)),
    "w_gate": ("mlp.gate_proj.weight", True, ("embed", "mlp")),
    "w_up": ("mlp.up_proj.weight", True, ("embed", "mlp")),
    "w_down": ("mlp.down_proj.weight", True, ("mlp", "embed")),
}
# The other parameters, likewise; `lm_head` is absent under tied embeddings.
_OTHER = {
    "embed": ("model.embed_tokens.weight", False, ("vocab_in", "embed")),
    "final_norm": ("model.norm.weight", False, ("embed",)),
    "lm_head": ("lm_head.weight", True, ("embed", "vocab")),
}


def init_params(cfg: Qwen3Config, key: jax.Array) -> dict:
  """Random fp32 parameters, drawn as Llama's are."""
  n, e, f, d = cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.head_dim
  q, kv = cfg.num_attention_heads * d, cfg.num_key_value_heads * d
  keys = iter(jax.random.split(key, 9))
  out_std = 0.02 / (2 * n) ** 0.5

  def normal(shape, std=0.02):
    return std * jax.random.normal(next(keys), shape, jnp.float32)

  params = {
      "embed": normal((cfg.vocab_size, e)),
      "layers": {
          "attn_norm": jnp.ones((n, e)),
          "wq": normal((n, e, q)),
          "wk": normal((n, e, kv)),
          "wv": normal((n, e, kv)),
          "q_norm": jnp.ones((n, d)),
          "k_norm": jnp.ones((n, d)),
          "wo": normal((n, q, e), out_std),
          "mlp_norm": jnp.ones((n, e)),
          "w_gate": normal((n, e, f)),
          "w_up": normal((n, e, f)),
          "w_down": normal((n, f, e), out_std),
      },
      "final_norm": jnp.ones((e,)),
  }
  if not cfg.tie_word_embeddings:
    params["lm_head"] = normal((e, cfg.vocab_size))
  return params


def logical_axes(path: tuple, leaf) -> tuple | None:
  """Logical axes of a parameter, or of an optimizer-state leaf mirroring one.

  Returns None for leaves that are not parameter-shaped, such as step counts.
  """
  keys = [k.key for k in path if isinstance(k, jax.tree_util.DictKey)]
  if not keys:
    return None
  if "layers" in keys[:-1]:
    axes = ("layers",) + _LAYER[keys[-1]][2] if keys[-1] in _LAYER else ()
  else:
    axes = _OTHER[keys[-1]][2] if keys[-1] in _OTHER else ()
  return axes if len(axes) == getattr(leaf, "ndim", -1) else None


def hf_names(cfg: Qwen3Config) -> list[str]:
  """The names of the tensors of a published checkpoint of `cfg`."""
  names = ["model.embed_tokens.weight", "model.norm.weight"]
  names += [f"model.layers.{i}.{name}"
            for i in range(cfg.num_hidden_layers) for name, _, _ in _LAYER.values()]
  return names if cfg.tie_word_embeddings else names + ["lm_head.weight"]


def params_from_hf(cfg: Qwen3Config, tensors: Mapping[str, np.ndarray],
                   place: Callable[[np.ndarray, tuple], object] = lambda array, keys: array
                   ) -> dict:
  """The parameters of `tensors`, named and laid out as a published checkpoint has them.

  `place(array, keys)` makes the parameter at `keys` of its array on the host,
  in the checkpoint's dtype; by default the parameter is that array. Tensors
  the model has no parameter for are refused, but for the output head of a
  checkpoint with tied embeddings.
  """
  expected = set(hf_names(cfg))
  missing = sorted(expected - set(tensors))
  ignored = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
  extra = sorted(set(tensors) - expected - ignored)
  if missing or extra:
    raise ValueError(f"not a Qwen3 checkpoint of this config: missing {missing[:4]}"
                     f"{'...' if len(missing) > 4 else ''}, unexpected {extra[:4]}"
                     f"{'...' if len(extra) > 4 else ''}")

  def read(name, transposed):
    array = np.asarray(tensors[name])
    return array.T if transposed else array

  params = {"layers": {}}
  for key, (name, transposed, _) in _OTHER.items():
    if key != "lm_head" or not cfg.tie_word_embeddings:
      params[key] = place(read(name, transposed), (key,))
  for key, (name, transposed, _) in _LAYER.items():
    stacked = np.stack([read(f"model.layers.{i}.{name}", transposed)
                        for i in range(cfg.num_hidden_layers)])
    params["layers"][key] = place(stacked, ("layers", key))
  return params


@jax.custom_vjp
def _head(h: jax.Array, head: jax.Array) -> jax.Array:
  """h [batch, seq, embed] times head [embed, vocab]: logits in fp32, whose
  gradient goes back in h's dtype, as when logits in h's dtype are cast to fp32.
  In fp32, it would make the two GEMMs of the backward fp32 ones, against the
  whole vocabulary."""
  return jnp.einsum("bse,ev->bsv", h, head, preferred_element_type=jnp.float32)


def _head_fwd(h, head):
  return _head(h, head), (h, head)


def _head_bwd(residuals, g):
  h, head = residuals
  g = g.astype(h.dtype)
  return jnp.einsum("bsv,ev->bse", g, head), jnp.einsum("bse,bsv->ev", h, g)


_head.defvjp(_head_fwd, _head_bwd)


def _rope_tables(cfg: Qwen3Config, positions: jax.Array) -> tuple[jax.Array, jax.Array]:
  """cos and sin [batch, seq, head_dim // 2] of each token's position, with
  Hugging Face's fp32 frequencies."""
  d = cfg.head_dim
  inv_freq = 1.0 / (np.float32(cfg.rope_theta) ** (np.arange(0, d, 2, dtype=np.float32) / d))
  angles = positions.astype(jnp.float32)[..., None] * inv_freq
  return jnp.cos(angles), jnp.sin(angles)


def _layer(cfg: Qwen3Config, h, p, mask, cos, sin, named: bool = True):
  """One decoder layer. Unless `named`, its linear layers carry no name, which
  keeps them out of every region."""
  b, s, _ = h.shape
  d, eps = cfg.head_dim, cfg.rms_norm_eps
  name = (lambda n: n) if named else (lambda n: None)
  x = ops.rms_norm(h, p["attn_norm"], eps)
  q = ops.linear(x, p["wq"], name=name("attn.q")).reshape(b, s, cfg.num_attention_heads, d)
  k = ops.linear(x, p["wk"], name=name("attn.k")).reshape(b, s, cfg.num_key_value_heads, d)
  v = ops.linear(x, p["wv"], name=name("attn.v")).reshape(b, s, cfg.num_key_value_heads, d)
  q, k = ops.rms_norm(q, p["q_norm"], eps), ops.rms_norm(k, p["k_norm"], eps)
  q, k = ops.rope(q, cos, sin), ops.rope(k, cos, sin)
  attn = ops.attention(q, k, v, causal=True, mask=mask).reshape(b, s, -1)
  h = h + ops.linear(attn, p["wo"], name=name("attn.o"))
  x = ops.rms_norm(h, p["mlp_norm"], eps)
  return h + ops.swiglu(x, p["w_gate"], p["w_up"], p["w_down"], name=name("mlp"))


class Model:
  """Qwen3 for `jax_titan.rl.policy.Policy`: logits over packed rows, and the
  parameters' shardings, loading and export.

  `dtype` is the compute dtype that the fp32 parameters are cast to. The linear
  layers of the first and the last of `unquantized_layers` carry no name, so no
  recipe reaches them, as a quantized rollout keeps its first and last layers
  in BF16. `constrain`, when given, places a sharding constraint on the
  activations after the embedding and after each layer: under FSDP, without
  it, they can take the sharding of the embedding table's features, and each
  layer then moves activations between devices rather than gathering weights.
  """

  # The linear layers that a recipe of quantization covers unless told otherwise: all of them;
  # the output head is an einsum, which no recipe reaches.
  default_region = ("attn", "mlp")

  def __init__(self, config: Qwen3Config, *, dtype=jnp.bfloat16, remat: bool = True,
               unquantized_layers: tuple[int, int] = (0, 0), constrain: Callable | None = None):
    first, last = unquantized_layers
    if first < 0 or last < 0 or first + last > config.num_hidden_layers:
      raise ValueError(f"unquantized_layers {unquantized_layers}: a first and a last count of "
                       f"the model's {config.num_hidden_layers} layers")
    self.config = config
    self.dtype = jnp.dtype(dtype)
    self.remat = remat
    self.unquantized_layers = (first, last)
    self._constrain = constrain or (lambda h: h)

  def init(self, seed: int = 0, shardings=None) -> dict:
    """Random fp32 parameters, drawn on the devices with `shardings`."""
    return jax.jit(lambda: init_params(self.config, jax.random.key(seed)),
                   out_shardings=shardings)()

  def abstract(self) -> dict:
    return jax.eval_shape(lambda: init_params(self.config, jax.random.key(0)))

  def shardings(self, mesh: jax.sharding.Mesh, *, fsdp: bool = True) -> dict:
    """The parameters' shardings over `mesh`, FSDP along its data axis."""
    specs = parallel.tree_specs(self.abstract(), logical_axes, mesh.shape, fsdp=fsdp)
    return jax.tree.map(lambda s: jax.sharding.NamedSharding(mesh, s), specs)

  def load(self, path, shardings: dict) -> dict:
    """The fp32 parameters of the safetensors checkpoint at `path`, a file or a
    directory, with `shardings`. Each tensor is sharded in its own dtype and
    widened on the devices."""

    def place(array, keys):
      sharding = shardings[keys[0]] if len(keys) == 1 else shardings[keys[0]][keys[1]]
      return jax.jit(lambda a: a.astype(jnp.float32), out_shardings=sharding)(
          jax.device_put(array, sharding))

    return params_from_hf(self.config, weights.read(path), place)

  def hf_tensors(self, params: dict, dtype="bfloat16") -> Iterator[tuple[str, np.ndarray]]:
    """(name, array) of every tensor of a published checkpoint of `params`, in
    `dtype`. Arrays are cast and transposed on the devices, so only `dtype`
    leaves them."""
    dtype = jnp.dtype(dtype)
    cast = jax.jit(lambda x: x.astype(dtype))
    cast_transposed = jax.jit(lambda x: jnp.swapaxes(x, -1, -2).astype(dtype))
    for key, (name, transposed, _) in _OTHER.items():
      if key in params:
        yield name, np.asarray((cast_transposed if transposed else cast)(params[key]))
    for key, (name, transposed, _) in _LAYER.items():
      stacked = np.asarray((cast_transposed if transposed else cast)(params["layers"][key]))
      for i, layer in enumerate(stacked):
        yield f"model.layers.{i}.{name}", layer

  def logits(self, params: dict, tokens: jax.Array, positions: jax.Array,
             segments: jax.Array) -> tuple[jax.Array, None]:
    """Logits [batch, seq, vocab] in fp32, and no auxiliary output.

    The rows hold packed sequences: a token attends to the tokens before it of
    its segment, and its position is the one within its sequence.
    """
    cfg = self.config
    h = self._constrain(params["embed"][tokens].astype(self.dtype))
    cos, sin = _rope_tables(cfg, positions)
    mask = (segments[:, :, None] == segments[:, None, :])[:, None]
    layers = jax.tree.map(lambda w: w.astype(self.dtype), params["layers"])
    h = self._layers(h, layers, mask, cos, sin)
    h = ops.rms_norm(h, params["final_norm"], cfg.rms_norm_eps)
    head = params["embed"].T if cfg.tie_word_embeddings else params["lm_head"]
    return _head(h, head.astype(self.dtype)), None

  def _layers(self, h, layers, mask, cos, sin):
    first, last = self.unquantized_layers
    n = self.config.num_hidden_layers
    for start, stop, named in ((0, first, False), (first, n - last, True), (n - last, n, False)):
      if start == stop:
        continue

      def body(h, p, named=named):
        return self._constrain(_layer(self.config, h, p, mask, cos, sin, named)), None

      if self.remat:
        body = jax.checkpoint(body, policy=jax.checkpoint_policies.nothing_saveable)
      part = jax.tree.map(lambda w, start=start, stop=stop: w[start:stop], layers)
      h, _ = jax.lax.scan(body, h, part)
    return h
