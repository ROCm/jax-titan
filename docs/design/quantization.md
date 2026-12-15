# RFC: quantization

How a training run computes the GEMMs of its linear layers in 8 or 4 bits: the formats and scales
that a recipe fixes, the linear layers it applies to, and the kernel library that runs them. On
`main` quantization is six operator providers that `--ops` names, such as `xla_mxfp8` (3.5). Every
section is a proposal, and no code implements it yet.

## Contents

- [Overview](#overview)
- [1. Recipes](#1-recipes)
  - [1.1 The flag](#11-the-flag)
  - [1.2 The three GEMMs of a recipe](#12-the-three-gemms-of-a-recipe)
  - [1.3 BF16 as the wide format](#13-bf16-as-the-wide-format)
- [2. The region](#2-the-region)
  - [2.1 The flags](#21-the-flags)
  - [2.2 From the flags to the program](#22-from-the-flags-to-the-program)
    - [2.2.1 The policy](#221-the-policy)
    - [2.2.2 Quantization of a linear layer](#222-quantization-of-a-linear-layer)
    - [2.2.3 The default region](#223-the-default-region)
    - [2.2.4 Includes and excludes](#224-includes-and-excludes)
    - [2.2.5 A linear layer the recipe cannot run on](#225-a-linear-layer-the-recipe-cannot-run-on)
- [3. Backends](#3-backends)
  - [3.1 The flag](#31-the-flag)
  - [3.2 From the flags to the program](#32-from-the-flags-to-the-program)
  - [3.3 A backend's part](#33-a-backends-part)
  - [3.4 One recipe on several backends](#34-one-recipe-on-several-backends)
  - [3.5 Today's provider names](#35-todays-provider-names)
- [4. Quantization and parallelism](#4-quantization-and-parallelism)
  - [4.1 SPMD: DP, FSDP and TP](#41-spmd-dp-fsdp-and-tp)
  - [4.2 MPMD: PP](#42-mpmd-pp)
- [5. The linear layers of each model](#5-the-linear-layers-of-each-model)
- [6. Limits and open choices](#6-limits-and-open-choices)
  - [6.1 Limits](#61-limits)
  - [6.2 Open choices](#62-open-choices)

## Overview

A run that quantizes says three things, each with flags of its own:

- The **recipe** says what the numbers of a quantized GEMM are.
- The **region** says which linear layers of the model take the recipe.
- The **backend** says which kernel library quantizes and runs them.

The table below gives who says each, and with which flag.

<p align="center">
  <img src="../images/quantization.png" width="760" alt="Overview of the design. The JAX-Titan trainer takes a model's name and the flags of quantization. Quantization is what a run says, each with flags of its own: the recipe, which is the numbers; the region, which is the linear layers; and the backend, which is the library. The operators run, for every linear layer, a quantized GEMM or the BF16 one. The step is one program of JAX JIT or Shardy MPMD, which XLA, Transformer Engine and AITER run on ROCm.">
</p>

| | What it says | Who says it | Flag |
|---|---|---|---|
| **Recipe** | the format each operand of a GEMM is cast to, and the scale it is divided by first | the user | `--quantization` (1) |
| **Region** | the linear layers of the model that the recipe applies to | the model by default, the user by name | `--quantization_include`, `--quantization_exclude` (2) |
| **Backend** | the kernel library that quantizes the operands and runs the GEMM | the user; `xla` by default for a quantized GEMM | `--ops` (3) |

A linear layer is one GEMM of a model with a weight of its own, such as the query projection of
attention or the output head. Today one provider name holds the recipe and the backend together
(`xla_mxfp8`, `te_fp8`), and the region is whatever a model routes through `ops.linear` and
`ops.swiglu`. Without `--quantization` a run computes in BF16, as it does today.

Sections 1 to 3 take the three in turn. Section 4 has what parallelism changes, section 5 the linear
layers of each model, and section 6 what the design leaves out and what is open.

## 1. Recipes

A linear layer computes `Y = XW` from an activation X [M, K] and a weight W [K, N]. With G the
gradient of the loss with respect to Y, its backward pass computes the input gradient `dX = GWᵀ`
and the weight gradient `dW = XᵀG`. A recipe fixes, for X, W and G, the format each is cast to
before a GEMM and the scale it is divided by first. The GEMM runs on the cast values, and its
result is multiplied by the scales and returned in BF16.

### 1.1 The flag

`--quantization` names the recipe of the run. There are three, the three that `main` has.

| `--quantization=` | X and W | G | One scale covers | Megatron-Core, `fp8_recipe` | MaxText, `quantization` |
|---|---|---|---|---|---|
| not written | BF16 | BF16 | | | |
| `fp8` | E4M3 | E5M2 | the whole tensor | `tensorwise`, format `hybrid` | `te_fp8_currentscaling` |
| `mxfp8` | E4M3 | E4M3 | a block of 32 values along the contracted dimension | `mxfp8`, format `e4m3` | `jax_mxfp8`, `te_mxfp8` |
| `mxfp4` | E2M1 | E2M1 | the same | none | `jax_mxfp4` |

- **The scale comes from the tensor being cast,** in all three: its largest magnitude divided by
  the largest value of the format. In `fp8` it is one FP32 number. In `mxfp8` and `mxfp4` it is
  rounded up to a power of two and stored in 8 bits (E8M0), one for every block.
- **One recipe for a run.** Every linear layer of the region takes it (2), in the training step
  and in the evaluation step. The generation commands take none.
- **Nothing quantized is kept.** Parameters and optimizer state stay FP32, and every step
  quantizes the current values again. A checkpoint is the same under every recipe, so a run
  resumes under another one.
- **The recipes are fixed.** A user chooses among the three and defines none (6.1).
- **What a recipe costs in loss** was measured on Llama 3.1 8B over 500 steps
  ([../quantization_vs_maxtext.md](../quantization_vs_maxtext.md)): `fp8` ends 2.36% above BF16,
  `mxfp8` 0.86% and `mxfp4` 1.05%, where a second BF16 seed ends 1.27% from the first.
- **MaxText's names are those of its v0.2.7.** The release that JAX-Titan pins, v0.2.5, has neither
  `jax_mxfp8` nor `jax_mxfp4`. MaxText's own `fp8` takes its scale from earlier steps.

### 1.2 The three GEMMs of a recipe

Each of the three GEMMs contracts another dimension. A recipe says what each one takes:

| GEMM | Contracts | `fp8` | `mxfp8` and `mxfp4` |
|---|---|---|---|
| `Y = XW` | K | X and W, each cast with its scale | X and W, cast in blocks along K |
| `dX = GWᵀ` | N | G, cast with its scale; the W of the forward pass | G and W, cast in blocks along N |
| `dW = XᵀG` | M | the X of the forward pass and the same G | X and G, cast in blocks along M |

- **`fp8` casts each tensor once.** X and W are cast for the forward pass and used again in the
  backward pass, which casts G once for its two GEMMs.
- **The MX recipes cast each tensor twice,** once along each dimension it is contracted in, since
  a block follows the contracted dimension.
- **The MX recipes need M, K and N to be multiples of 32,** each being the contracted dimension of
  one of the three GEMMs.
- **The backward pass ignores the rounding:** a gradient passes through a cast as through the
  identity.

The recipe `fp8` as the backend `xla` computes it. `_dot` is the GEMM on the cast values, times
the scales:

```python
# jax_titan/ops/providers/xla.py (unchanged from main)
def _quantize(x, dtype):
  fmax = float(jnp.finfo(dtype).max)
  amax = jnp.max(jnp.abs(x)).astype(jnp.float32)
  inverse = jnp.where(amax > 0, fmax / amax, 1.0)
  return jnp.clip(x.astype(jnp.float32) * inverse, -fmax, fmax).astype(dtype), 1 / inverse
...
def _fp8_fwd(x, w):
  xq, sx = _quantize(x, jnp.float8_e4m3fn)
  wq, sw = _quantize(w, jnp.float8_e4m3fn)
  return _dot(xq, wq, ((1,), (0,)), sx * sw, x.dtype), (xq, sx, wq, sw)


def _fp8_bwd(residuals, g):
  xq, sx, wq, sw = residuals
  gq, sg = _quantize(g, jnp.float8_e5m2)
  return (_dot(gq, wq, ((1,), (1,)), sg * sw, g.dtype),
          _dot(xq, gq, ((0,), (0,)), sx * sg, g.dtype))
```

### 1.3 BF16 as the wide format

A recipe quantizes BF16 values. A quantized GEMM takes X and W in BF16 and returns BF16, and
whatever is outside the region computes as it does without the flag.

- **BF16 is the default of `--dtype`,** the format a model computes in. Parameters and optimizer
  state are FP32, and a model casts its parameters to BF16 before its layers.
- **A recipe with another `--dtype` is refused** when the run starts:
  `--quantization=mxfp8 takes --dtype=bfloat16, not float32`. Today such a run goes on. With
  `float32` every quantized provider declines and the GEMMs run in FP32, and with `float16` the
  providers of TE accept the call.
- **There is no FP16 recipe.** JAX-Titan has no loss scaling, and this design adds none.

## 2. The region

The region is the set of linear layers that the recipe applies to. A linear layer is three GEMMs
in training (1.2), which are quantized together or not at all. A model says which of its linear
layers a recipe covers by default, and two flags add to that and take away from it by name.
Megatron-Core and MaxText are configured the same way: the framework sets a default, and a user
names what differs from it.

### 2.1 The flags

Both flags take names of linear layers, which a model gives (2.2.3).

| Flag | Default | What it sets | Megatron-Core | MaxText |
|---|---|---|---|---|
| `--quantization_include=NAMES` | none | linear layers added to the model's default region, such as the output head of Command A+ | `fp8_output_proj`, an MXFP8 output head | `quantize_logits_proj`, in its Qwix recipes |
| `--quantization_exclude=NAMES` | none | linear layers taken out of the region, which compute in BF16 | a rule for a module with no recipe; `first_last_layers_bf16` | `unquantized_modules`; `quantize_router_proj`, in its Qwix recipes |

An entry is a name, a prefix of names or a stage:

- **`attn.o`** is the linear layer of that name, in every stage.
- **`attn`** is every linear layer whose name begins with `attn.`.
- **`stage0`** is every linear layer of stage 0, and **`stage0.attn.o`** that one in stage 0 alone.

A stage is a run of consecutive layers that a model is cut into. `--num_stages` and
`--stage_layers` set the cut, and a model that is not cut is one stage. The region of a stage is
the model's default, plus what `--quantization_include` names, minus what `--quantization_exclude`
names. There are no wildcards. Either flag without `--quantization` is refused.

After `python -m jax_titan.trainer.train --model=llama3.1-8b`:

```
--quantization=mxfp8                                    Llama's default region (5)
--quantization=mxfp8 --quantization_exclude=attn.o      the output projection of attention stays BF16
--quantization=mxfp8 --quantization_exclude=mlp         the projections of attention alone
--quantization=mxfp4 --num_stages=3 --stage_layers=2,22,8 --quantization_exclude=stage0,stage2
                                                        the first 2 and the last 8 layers stay BF16 (4.1)
```

### 2.2 From the flags to the program

For every call of a linear layer JAX-Titan decides, while it traces the model, whether the call
takes the recipe or computes in BF16. Three parts make that decision:

| Who | Does what | Code |
|---|---|---|
| **The policy** | decides for each name whether the recipe applies | `Policy.recipe_of` (2.2.1, 2.2.2) |
| **The model** | gives each linear layer a name where it calls the op, and lists the names that a recipe covers by default | `name=` of `ops.linear` and `ops.swiglu`; `quantized` (2.2.3) |
| **The dispatch** | asks the policy, and runs the call on a backend's implementation of that recipe, or of BF16 | `registry.dispatch` (3.2) |

One command, down to the program:

```
flags        --model=llama3.1-8b --quantization=mxfp8 --quantization_exclude=attn.o
the model    covers attn and mlp by default              its linear layers: attn.q attn.k attn.v attn.o mlp
region       attn.q  attn.k  attn.v  mlp                 the default, plus include, minus exclude
calls        ops.linear(x, p["wq"], name="attn.q")       in the region: mxfp8
             ops.linear(attn, p["wo"], name="attn.o")    excluded: BF16
backend      xla for mxfp8, native for BF16              --ops names none (3.1)
program      attn.q   a scaled dot on E4M3 blocks of 32 with E8M0 scales, on the kernel XLA picks (3.4)
             attn.o   a BF16 GEMM
```

#### 2.2.1 The policy

The policy is what the dispatch asks about every call of an op. It exists today for `--ops`, and
holds the backends to try for each op, in order. This design adds the recipe and the region to it,
so one policy answers two questions about a call: which recipe it takes (2.2.2), and which backend
runs it (3.2).

```python
# jax_titan/ops/registry.py (proposed): the policy of one stage
@dataclasses.dataclass(frozen=True)
class Policy:
  ...                                       # prefs and stages of --ops, as today
  recipe: str | None = None                 # --quantization
  default: tuple[str, ...] = ()             # the model's `quantized` (2.2.3)
  include: tuple[str, ...] = ()             # --quantization_include, as it reads in this stage (2.2.4)
  exclude: tuple[str, ...] = ()             # --quantization_exclude, the same
```

Each stage has a policy of its own, as it has today, and the trainer traces the function of a stage
under it. The recipe is the same in every stage, and the region can differ.

#### 2.2.2 Quantization of a linear layer

A model's call of `ops.linear` or `ops.swiglu` carries the name of its linear layer, and the
dispatch asks the policy for the recipe of that name. The policy answers by one rule, the default,
plus include, minus exclude:

```python
# jax_titan/ops/registry.py (proposed): a method of Policy, and its helper
def recipe_of(self, name: str | None) -> str | None:
  """The recipe that a call of this name takes, or None for BF16."""
  if self.recipe is None or name is None or _matches(name, self.exclude):
    return None
  if _matches(name, self.default) or _matches(name, self.include):
    return self.recipe
  return None


def _matches(name: str, entries: tuple[str, ...]) -> bool:
  # "" is a stage written alone: every name of it.
  return any(e == "" or name == e or name.startswith(e + ".") for e in entries)
```

| A GEMM written as | Without `--quantization` | With it |
|---|---|---|
| a call with a name, in the region | BF16 | the recipe |
| a call with a name, outside the region | BF16 | BF16 |
| a call without a name, an `einsum` or `@` | BF16 | BF16 |

BF16 means the GEMM of today, on the backend that `--ops` names for the op. A name changes nothing
about the backend. The choice is made while tracing, as the choice of a provider is today, so it is
fixed for a compiled program.

A run prints what was chosen under `ops:`, stage by stage where the stages differ. A call of
`ops.linear` or `ops.swiglu` without a name is listed as BF16 too, so that a call a model forgot to
name shows:

```
ops:
  quantization: mxfp8
    attn.q attn.k attn.v mlp -> xla (XLA MXFP8 scaled dot (hipBLASLt or Triton))
    attn.o -> BF16: --quantization_exclude
  attention -> native (XLA)
```

#### 2.2.3 The default region

The default region is the set of linear layers that a recipe covers when neither region flag is
written. The model declares it, and a model changes in two places for it: each call of a linear
layer gets a name, and the class lists in `quantized` the names that a recipe covers. The model
names no recipe and no backend. Llama, with both:

```python
# jax_titan/models/llama.py (proposed)
def _decoder_layer(cfg: LlamaConfig, h: jax.Array, p: dict) -> jax.Array:
  b, s, _ = h.shape
  x = ops.rms_norm(h, p["attn_norm"], cfg.norm_eps)
  q = ops.linear(x, p["wq"], name="attn.q").reshape(b, s, cfg.num_query_heads, cfg.head_dim)
  k = ops.linear(x, p["wk"], name="attn.k").reshape(b, s, cfg.num_kv_heads, cfg.head_dim)
  v = ops.linear(x, p["wv"], name="attn.v").reshape(b, s, cfg.num_kv_heads, cfg.head_dim)
  cos, sin = _rope_tables(cfg, s)
  q, k = ops.rope(q, cos, sin), ops.rope(k, cos, sin)
  attn = ops.attention(q, k, v).reshape(b, s, cfg.num_query_heads * cfg.head_dim)
  h = h + ops.linear(attn, p["wo"], name="attn.o")
  x = ops.rms_norm(h, p["mlp_norm"], cfg.norm_eps)
  return h + ops.swiglu(x, p["w_gate"], p["w_up"], p["w_down"], name="mlp")


class Model:
  quantized = ("attn", "mlp")      # the linear layers that a recipe covers by default
```

- **A call without a name is never quantized.** The calls of today keep working, and a model
  names only what a recipe may reach.
- **`ops.swiglu` takes one name** for its three linear layers, which are quantized together.
- **The names are the model's.** The usual ones are shared: `attn.q`, `attn.k`, `attn.v`,
  `attn.o`, `mlp`, `lm_head` and `router`. Section 5 has the names of each model.
- **`quantized` is an optional member** of the model contract, like `merge` or `is_frozen`. It
  holds names and prefixes, written as in the flags.

Once the model is built, the trainer puts `quantized` into the policy of every stage, as `default`.

#### 2.2.4 Includes and excludes

The trainer gives the policy the names of `--quantization_include` and `--quantization_exclude` as
two lists. The policy of a stage keeps of the two lists what reaches that stage: `stage0.attn.o`
reads `attn.o` in stage 0 and is dropped in the others, and `stage0` alone reaches every name of
stage 0. An entry for a stage that the run does not have is refused when the run starts.

In Python a policy takes the lists as fields. A caller outside a model, such as the conformance
harness, names its own call: `ops.Policy(recipe="mxfp8", include=("x",))` with
`ops.linear(x, w, name="x")`.

#### 2.2.5 A linear layer the recipe cannot run on

A linear layer of the region that no backend can run under the recipe stops the run. The dispatch
records such a call and goes on in BF16, so that tracing reaches its end. The trainer traces the
training step and the evaluation step, and before it compiles either it raises one error that
names every such linear layer, the reason of each backend and the flag that leaves it in BF16.
Command A+ trained on images, with `--quantization=mxfp8` and `--quantization_include=vision`,
whose vision tower has an MLP of 4,304 columns:

```
ValueError: --quantization=mxfp8 cannot run on 2 linear layers of command-a-plus:
  vision.mlp.1: xla: 4096 rows and a weight of [1152, 4304] are not all multiples of 32
  vision.mlp.2: xla: 4096 rows and a weight of [4304, 1152] are not all multiples of 32
Leave them in BF16 with --quantization_exclude=vision.mlp.
```

- **A run that finishes has the numbers of the recipe on every linear layer of its region.** Today
  a provider that declines a call leaves it to the next one, down to `native`, and the GEMM
  computes in BF16 with one line under `ops:` to show it.
- **Another backend under the same recipe is no error.** A backend that declines, or that has no
  such recipe, leaves the call to the next one (3.2), and the numbers stay the recipe's.
- **A name that no call carries is an error too,** raised at the same point with the names the
  model has in the stage the name was written for. So is a run in which no linear layer takes the
  recipe.

## 3. Backends

A backend is what `--ops` names: the kernel library that runs an op and, for a quantized GEMM,
quantizes its operands. It is a provider of today without the recipe in its name.

### 3.1 The flag

`--ops` keeps its form, `op=backend[:backend...]` with `stageN.` for one stage, and its values
become backends. A linear layer of the region runs on `xla` unless the flag names another:

```
--quantization=mxfp8                                 MXFP8 on xla
--quantization=mxfp8 --ops=linear=te,swiglu=te       the same recipe on TE
```

| Backend | BF16 `linear` | `fp8` | `mxfp8` | `mxfp4` | Quantizes and runs the GEMM |
|---|---|---|---|---|---|
| `native` | yes | | | | plain JAX, which XLA compiles |
| `xla` | | yes | yes | yes | JAX ops for the cast; the GEMM on hipBLASLt, on XLA's Triton GEMMs or, in an MX recipe, in BF16 on operands that XLA widens again (3.4) |
| `te` | yes | yes | yes | | Transformer Engine, on hipBLASLt |
| `aiter` | yes | | | not registered | JAX-AITER's ASM GEMM |
| `triton`, `gluon`, `flydsl` | yes | | | | their BF16 GEMMs |

- **`native` and `xla` are both compiled by XLA.** `native` is the GEMM of plain JAX in BF16, and
  `xla` the quantized ones. Neither has the other's.
- **`aiter` has an `mxfp4` GEMM whose output is wrong** at JAX-AITER's pinned revision
  ([../pipelines.md](../pipelines.md), 2026-11-06). It is not registered until it passes
  `ops.conformance` (3.3). Today `--ops=linear=aiter_mxfp4` trains on it without an error.
- **What the MX recipes need on `xla`,** the GPU, XLA's flags and a long first step, is in
  [../mx_quantization.md](../mx_quantization.md).

### 3.2 From the flags to the program

The registry holds an implementation for a backend and a recipe and is keyed by both, where it is
keyed by a provider name today. `--ops` takes the names of backends. Today's table of providers,
with the name split in two:

```python
# jax_titan/ops/__init__.py (proposed)
for _backend, _recipe, _module, _factory in (
    ("te", None, "jax_titan.ops.providers.te", "bf16"),
    ("te", "mxfp8", "jax_titan.ops.providers.te", "mxfp8"),
    ("te", "fp8", "jax_titan.ops.providers.te", "fp8"),
    ("aiter", None, "jax_titan.ops.providers.aiter", "bf16"),      # its mxfp4 is left out (3.1)
    ("triton", None, "jax_titan.ops.providers.triton", "aiter"),
    ("gluon", None, "jax_titan.ops.providers.triton", "gluon"),
    ("flydsl", None, "jax_titan.ops.providers.flydsl", "bf16"),
    ("xla", "fp8", "jax_titan.ops.providers.xla", "fp8"),
    ("xla", "mxfp8", "jax_titan.ops.providers.xla", "mxfp8"),
    ("xla", "mxfp4", "jax_titan.ops.providers.xla", "mxfp4"),
):
  register(Provider(_backend, _lazy(_module, _factory), recipe=_recipe))
```

A provider that a package adds through the entry-point group stays a BF16 one.

The dispatch of today, with the recipe of the call:

```python
# jax_titan/ops/registry.py (proposed)
def dispatch(op: str, *args, name: str | None = None, **kwargs):
  policy = current_policy()
  recipe = policy.recipe_of(name)                    # None for BF16 (2.2.2)
  last = XLA if recipe else NATIVE                   # the backend that ends every order
  order = policy.prefs.get(op, ())
  if last not in order:
    order = order + (last,)
  skipped = []
  for backend in order:
    # As today: the backend is installed, has the op under this recipe, and supports() the call.
    impl, reason = _implementation(backend, recipe, op, args, kwargs)
    if reason is None:
      _selections[Selection(op, name, recipe, backend, ...)] = None
      return impl.fn(*args, **kwargs)
    skipped.append((backend, reason))
  if recipe is None:
    raise RuntimeError(f"no provider ran {op}: {skipped}")    # as today: native takes every call
  _unrunnable[(policy.stage, name, recipe)] = tuple(skipped)  # the trainer raises on these (2.2.5)
  return dispatch(op, *args, **kwargs)                        # without the name: in BF16
```

- **The order is the user's backends, then `xla`.** A backend that has no such recipe, or whose
  `supports()` declines the call, as TE's does under `jax.vmap`, is passed over with its reason,
  which the run prints under `ops:`.
- **`native` takes no part in a quantized call,** having no quantized GEMM. Naming it for an op no
  longer keeps that op in BF16: `--quantization_exclude` does. For a BF16 call the order ends on
  `native`, as today.
- **One entry of `--ops` covers the BF16 and the quantized calls of an op.** With
  `--ops=linear=te` the linear layers of the region run on TE under the recipe, and every other
  call of `ops.linear` on TE in BF16. A backend that has one of the two alone is passed over for
  the other: with `--ops=swiglu=aiter` and `--quantization=mxfp8`, the MLP of the region runs on
  `xla`.
- **`attention`, `rms_norm` and `rope` have no quantized implementation** and take no name.

### 3.3 A backend's part

A backend gives one set of implementations for each recipe it has, each with the `supports()` that
declines what it cannot run. The provider modules have this form today, a function for each
recipe: `te.bf16()`, `te.fp8()` and `te.mxfp8()`.

A recipe asks three things of a backend:

- **The formats of 1.1 for X, W and G.** One implementation does not meet this today: under
  `mxfp8` the provider of TE asks TE for a gradient in E5M2, as it does under `fp8`. In this design
  it asks for E4M3, which TE's own MXFP8 recipe has for all three by default.
- **`supports()` that declines** a call it cannot run correctly in any of its three GEMMs, as
  today. One check is too weak today: TE's MXFP8 GEMM takes a contracted dimension that is a
  multiple of 128 on gfx950, where the provider checks 32.
- **`ops.conformance` within the tolerance of the recipe:** 6% of error per GEMM against float32
  for `fp8` and `mxfp8`, and 25% for `mxfp4`. The tolerance belongs to the recipe, where today it
  is written once for each provider name. An implementation that fails is not registered.

### 3.4 One recipe on several backends

Two backends under one recipe cast to the same formats, with one scale for a tensor or for a block
as the recipe says, and both stay within the recipe's tolerance. Their results differ in the last
bits, since each backend computes its scales and rounds in its own code, and under parallelism in
what one scale of `fp8` covers (4).

Two statements about a run are kept apart:

- **The numbers of the recipe took effect.** This holds for every linear layer of the region of a
  run that started (2.2.5).
- **A kernel for the narrow format ran.** For each GEMM of `mxfp8` and `mxfp4`, XLA picks the
  fastest of hipBLASLt's MX GEMM, its own Triton kernel and a BF16 GEMM on operands it widens
  again. The last keeps the error of the recipe and runs no narrow kernel: in the FSDP step of
  Llama 3.1 8B over 8 MI350X, 26 of the 47 GEMMs of MXFP8 ran on quantized operands
  ([../mx_quantization.md](../mx_quantization.md)). `observability.gemms` lists what ran
  ([../metrics.md](../metrics.md#gemms-in-the-compiled-program)).

### 3.5 Today's provider names

The six names of quantized providers go, with no alias, and a run that still writes one is refused
with the new form in its message. A command of today and its new form:

| Today | With this design |
|---|---|
| `--ops=linear=xla_fp8,swiglu=xla_fp8` | `--quantization=fp8` |
| `--ops=linear=xla_mxfp8,swiglu=xla_mxfp8` | `--quantization=mxfp8` |
| `--ops=linear=xla_mxfp4,swiglu=xla_mxfp4` | `--quantization=mxfp4` |
| `--ops=linear=te_fp8,swiglu=te_fp8` | `--quantization=fp8 --ops=linear=te,swiglu=te` |
| `--ops=linear=te_mxfp8,swiglu=te_mxfp8` | `--quantization=mxfp8 --ops=linear=te,swiglu=te` |
| `--ops=linear=aiter_mxfp4,swiglu=aiter_mxfp4` | none: its output is wrong, and it is not registered (3.1) |
| `--ops=linear=xla_mxfp8`, without `swiglu` | `--quantization=mxfp8 --quantization_exclude=mlp` |
| `stage1.linear=native,stage1.swiglu=native`, to keep a stage in BF16 | `--quantization_exclude=stage1` |

For Llama the new form quantizes the linear layers that today's command does. For Command A+ it
quantizes fewer (5), and `--quantization_include=router,lm_head,vision,projector` adds the rest.
Where TE declines a call, as it does under `jax.vmap`, the call computed in BF16 and now runs on
`xla` under the recipe.

The MLPerf log checks the precision that a trial declares against `--quantization`. Today it looks
for `fp8`, `mxfp` or `fp4` inside the value of `--ops`.

## 4. Quantization and parallelism

Quantization adds no flag of parallelism. Two things depend on the layout of a run: the tensor
that one scale of `fp8` covers, and the way a layer is named by its position. A scale is computed
over a tensor as the traced program holds it. For `fp8` on `xla`, whose scale covers a whole
tensor, that tensor depends on the pipeline and on nothing else.

### 4.1 SPMD: DP, FSDP and TP

Without a pipeline a run is one `jax.jit` program over the logical tensor: the SPMD form. One
scale of `fp8` covers the batch of the step, on the whole device mesh.

- **The device mesh changes no scale.** The result of the program is the same under DP and under
  FSDP, of any degree.
- **It costs reductions across the devices.** In the FSDP step of Llama 3.1 8B over 8 GPUs, every
  scale is a maximum reduced over the data axis, which XLA batches into 13 reductions for one
  layer in one step. A weight is cast shard by shard and gathered in E4M3, half the bytes of BF16.
- **On `te` a scale covers one device's part of a tensor, in every layout.** TE reduces a maximum
  only along an axis of the device mesh whose name it is given, and JAX-Titan gives it none.
- **`mxfp8` and `mxfp4` are not affected by the layout.** Their scale covers a block of 32 values,
  and wherever the recipe can run, a slice of the batch holds whole blocks.
- **A recipe with TP is refused** until a run has shown it: `--quantization has not run with TP`.
  On `xla` the recipes have trained on one GPU and with FSDP over 8, and on `te` in a pipeline of
  two stages.

The layers of a stage are one traced function inside a `jax.lax.scan`, so a name reaches every
layer of the stage and cannot tell the third from the fourth. A stage is the unit by which a
position is named, where Megatron-Core and TorchTitan name a layer by its index. To keep the first
2 and the last 8 of Llama 3.1 8B's 32 layers in BF16, as Megatron-Core's `first_last_layers_bf16`
does:

```
--quantization=mxfp4 --num_stages=3 --stage_layers=2,22,8 --quantization_exclude=stage0,stage2
```

- **Without a pipeline any cut works.** The stages run in one `jax.jit` program.
- **A checkpoint is tied to the cut,** so a run resumes with the same `--num_stages` and
  `--stage_layers`.
- **A model of one stage has no such handle:** FLUX.1, and Command A+ unless its embedding is
  frozen.

### 4.2 MPMD: PP

A pipeline runs the stages on their device meshes: the MPMD form. With
`--reduce_grads=microbatch` one scale of `fp8` covers a microbatch, on the device mesh of the
stage, and with `--reduce_grads=step` one device's share of a microbatch.

- **A scale depends on the number of microbatches,** since a stage sees one microbatch at a time.
- **With `--reduce_grads=step` it depends on the devices of the data axis too,** since each trains
  a copy of the parameters on its own slice. So `fp8` gives other numbers than it does with
  `--reduce_grads=microbatch`, and the same stages without a pipeline are a reference for a
  pipeline up to the error of the recipe, not to the last bits.
- **The stages are also what the device meshes run,** and `--num_stages` is a multiple of
  `--pipeline_parallel`. The cut of 4.1 takes three device meshes; with two, the layers that stay
  in BF16 follow the cut of the pipeline.

## 5. The linear layers of each model

Each JAX-Titan model names its linear layers. A recipe covers the projections of attention and
the MLP of its transformer layers by default, and the linear layers around them have names and
stay in BF16 unless a run includes them. Megatron-Core and MaxText have this default for a dense
model. For a mixture of experts both also quantize the routed experts, which no recipe reaches
here (6.1), and MaxText the router.

| Model | Covered by default | Named, in BF16 by default | Reached by no recipe |
|---|---|---|---|
| Llama | `attn.q`, `attn.k`, `attn.v`, `attn.o`, `mlp` | | the output head, an `einsum` with FP32 logits |
| Command A+ | the same five; `mlp` is the shared expert | `router`, `lm_head`, and the names under `vision` and `projector` | the routed experts, three `einsum`s |
| Ideogram 4 | the same five | `mod`, and the names under `embed` and `final` | the text encoder and the autoencoder, which are frozen |
| FLUX.1 | `attn.q`, `attn.k`, `attn.v`, `attn.o`, `mlp.1`, `mlp.2`, `out` | `mod`, and the names under `embed` and `final` | |

- **Command A+ changes.** Today a quantized provider reaches its router, its output head, its
  vision tower and its projector, since all of them call `ops.linear`. They leave the default
  region and take `--quantization_include`.
- **An adapter model takes no recipe:** `maxtext:llama3.1-8b runs its own operators: no
  --quantization`. Its linear layers are in its repository's code and call no op of JAX-Titan.
  Today the adapters of MaxText and of MaxDiffusion's FLUX.1 accept `--ops=linear=xla_mxfp8` and
  quantize nothing.
- **Only Llama has trained with a recipe**
  ([../quantization_vs_maxtext.md](../quantization_vs_maxtext.md)). The names and the default
  regions of the other three are proposed here, and none has run.

Six commands on 8 GPUs, after `python -m jax_titan.trainer.train`:

| Command | What runs |
|---|---|
| `--model=llama3.1-8b --quantization=mxfp8` | FSDP over the 8 devices, with the projections of attention and the MLP of every layer in MXFP8 on `xla` |
| `--model=llama3.1-8b --quantization=fp8 --ops=linear=te,swiglu=te` | the same linear layers in FP8 on TE |
| `--model=command-a-plus --quantization=fp8 --quantization_include=lm_head` | its attention projections, its shared expert and its output head in FP8 |
| `--model=llama3.1-8b --quantization=mxfp8 --quantization_exclude=attn.x` | refused after tracing: `no linear layer is named attn.x; llama3.1-8b has attn.q, attn.k, attn.v, attn.o, mlp` |
| `--model=llama3.1-8b --quantization=mxfp8 --tensor_parallel=2` | refused: `--quantization has not run with TP` |
| `--model=maxtext:llama3.1-8b --quantization=mxfp8` | refused: `maxtext:llama3.1-8b runs its own operators: no --quantization` |

## 6. Limits and open choices

### 6.1 Limits

Left out of this design:

- **A scale taken from earlier steps,** which Transformer Engine calls delayed scaling. It brings
  state that lives across steps, and it is the second part of this design, to be added to this
  document.
- **Other recipes,** NVFP4 among them.
- **A recipe that a user defines,** such as MXFP4 weights with MXFP8 activations.
- **Two recipes in one run,** such as an MXFP8 head on an NVFP4 model, which Megatron-Core has.
- **A layer by its index inside a stage** (4.1).
- **A GEMM that is no call of `ops.linear` or `ops.swiglu`:** Llama's output head and the routed
  experts of Command A+ (5).
- **Wildcards in a name** (2.1).
- **Adapter models** (5). A recipe could be mapped onto the setting of a model's own repository,
  such as MaxText's `quantization`.
- **Quantized weights that are kept between steps, quantized communication and stochastic
  rounding.**
- **An FP16 recipe** (1.3).
- **A GPU other than gfx950,** the MI350 series. No recipe has run on one.

Six limits of the evidence:

- **The collectives of `fp8` under FSDP were read in the compiled step of 2026-11-10,** at an
  earlier commit of JAX-Titan on the same JAX and XLA. No step of `main` was read (4.1).
- **No recipe has run with TP** (4.1).
- **Only Llama has trained with a recipe** (5).
- **`aiter` in `mxfp4` has not been run** since its wrong output of 2026-11-06 (3.1).
- **`te` in `fp8` has not run with the weights sharded,** as FSDP has them: its recorded runs gave
  every device a copy of the parameters. Whether the shards of a weight then share a scale was
  not established.
- **TE's MXFP8 with a gradient in E4M3** has not been run through `ops.conformance` (3.3).

### 6.2 Open choices

Each is held one way in the design, and a reviewer may want it the other way:

- **A linear layer that the recipe cannot run on stops the run** (2.2.5). A warning would keep the
  run alive, and leave a run whose flags say more than it computed.
- **A backend that declines a call leaves it to the next one, without an error** (3.2), since the
  formats stay the recipe's. Primus-Turbo raises when a backend that a user names cannot take a
  call.
- **`xla` is a backend apart from `native`,** though XLA compiles both (3.1). One name would make
  `native` decline calls, which it never does today.
- **Command A+'s default region shrinks** to the projections of attention and the shared expert
  (5).
- **One scale of `fp8` covers the tensor that a program holds** (4): the whole device mesh
  without a pipeline, at the cost of reductions across it, and one device with
  `--reduce_grads=step` or on `te`. A scale for each device in every layout, as the PyTorch
  frameworks have it, would cost no reduction, and a run without a pipeline would then depend on
  the number of its devices.
- **A layer's position is named by its stage** (4.1). A scan cut into segments at the edges of the
  region would name a layer by its index, and leave the stages and the checkpoint as they are.
- **`mxfp4` has its gradient in E2M1,** as today and as MaxText's default. Megatron-Core's 4-bit
  recipes keep a gradient in 8 bits or round it stochastically, and MaxText can take an MXFP8
  gradient.
- **`ops.swiglu` has one name** for its three linear layers (2.2.3), so the down projection of an
  MLP cannot stay in BF16 alone.
- **The names of the flags and of the linear layers** (2.1, 5).
