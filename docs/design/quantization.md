# RFC: quantization

How a training run computes the GEMMs of its linear layers in 8 or 4 bits: the formats and scales
that a recipe fixes, the linear layers it applies to, and the kernel library that runs them. On
`main` quantization is six operator providers that `--ops` names, such as `xla_mxfp8` (3.4). Every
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
- [3. Backends](#3-backends)
  - [3.1 The registry](#31-the-registry)
  - [3.2 Choice of a backend](#32-choice-of-a-backend)
  - [3.3 A linear layer the recipe cannot run on](#33-a-linear-layer-the-recipe-cannot-run-on)
  - [3.4 Today's provider names](#34-todays-provider-names)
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
                                                        the first 2 and the last 8 layers stay BF16 (2.2.4)
```

### 2.2 From the flags to the program

For every call of a linear layer JAX-Titan decides, while it traces the model, whether the call
takes the recipe or computes in BF16. Three parts make that decision:

| Who | Does what | Code |
|---|---|---|
| **The policy** | decides for each name whether the recipe applies | `Policy.quantizes` (2.2.1) |
| **The model** | gives each linear layer a name where it calls the op, and lists the names that a recipe covers by default | `name=` of `ops.linear` and `ops.swiglu`; `default_region` (2.2.3) |
| **The dispatch** | asks the policy, and runs the call on a backend's implementation of that recipe, or of BF16 | `registry.dispatch` (2.2.2, 3.2) |

One command, down to the program:

```
flags        --model=llama3.1-8b --quantization=mxfp8 --quantization_exclude=attn.o
the model    covers attn and mlp by default              its linear layers: attn.q attn.k attn.v attn.o mlp
region       attn.q  attn.k  attn.v  mlp                 the default, plus include, minus exclude
calls        ops.linear(x, p["wq"], name="attn.q")       in the region: mxfp8
             ops.linear(attn, p["wo"], name="attn.o")    excluded: BF16
backend      xla for mxfp8, native for BF16              --ops names none (3.2)
program      attn.q   a scaled dot on E4M3 blocks of 32 with E8M0 scales, on the kernel XLA picks
             attn.o   a BF16 GEMM
```

#### 2.2.1 The policy

The policy is what the dispatch asks about every call of an op. It exists today for `--ops`, and
holds the backends to try for each op, in order. This design adds the recipe and the region to it,
so one policy answers two questions about a call: whether it is quantized (2.2.2), and which
backend runs it (3.2).

```python
# jax_titan/ops/registry.py (proposed): the policy of one stage
@dataclasses.dataclass(frozen=True)
class Policy:
  ...                                       # prefs and stages of --ops, as today
  recipe: str | None = None                 # --quantization
  default_region: tuple[str, ...] = ()      # of the model (2.2.3)
  include: tuple[str, ...] = ()             # --quantization_include, as it reads in this stage (2.2.4)
  exclude: tuple[str, ...] = ()             # --quantization_exclude, the same

  def quantizes(self, name: str | None) -> bool:
    """Whether the recipe applies to this name: default region, plus include, minus exclude."""
```

Each stage has a policy of its own, as it has today, and the trainer traces the function of a stage
under it. The recipe is the same in every stage, and the region can differ.

#### 2.2.2 Quantization of a linear layer

`ops.linear` picks its implementation from the policy: the quantized GEMM of the recipe for a
linear layer of the region, and the BF16 GEMM for any other. The call gives only a name:

```python
# what --quantization=mxfp8 --quantization_exclude=attn.o sets for Llama
policy = ops.Policy(recipe="mxfp8", default_region=("attn", "mlp"), exclude=("attn.o",))

with ops.policy(policy):
  q = ops.linear(x, p["wq"], name="attn.q")      # mxfp8: in the default region
  o = ops.linear(attn, p["wo"], name="attn.o")   # BF16: excluded
  y = ops.linear(x, w)                           # BF16: no name
```

The choice is made in the dispatch, which every op goes through:

```python
# jax_titan/ops/registry.py (proposed), shortened
def dispatch(op, *args, name=None):
  policy = current_policy()
  if policy.quantizes(name):
    impl = implementation(op, policy.recipe)   # the GEMM of "fp8", "mxfp8" or "mxfp4"
  else:
    impl = implementation(op, None)            # the BF16 GEMM
  return impl(*args)
```

`policy.recipe` is the value of `--quantization`. Every backend registers an implementation for
each recipe it has, and the formats and scales are in that implementation (3.1). A linear layer
that no backend can run under the recipe stops the run (3.3).

In a training run the trainer fills the policy from the flags. The choice is made while the model
is traced, so it is fixed in the compiled program. A run prints under `ops:` what every linear
layer ran on, so a call that a model forgot to name shows there.

#### 2.2.3 The default region

The default region is the set of linear layers that a recipe covers when neither region flag is
written. It goes from the model to the dispatch in three steps, here for Llama with
`--quantization=mxfp8`.

**1. The model defines it.** A linear layer gets its name at the call (5), and `default_region`
lists the names that a recipe covers, or prefixes of them:

```python
# jax_titan/models/llama.py (proposed), shortened
def _decoder_layer(cfg, h, p):
  q = ops.linear(x, p["wq"], name="attn.q")      # and attn.k, attn.v, attn.o
  ...
  y = ops.swiglu(x, p["w_gate"], p["w_up"], p["w_down"], name="mlp")   # names three linear layers

class Model:
  default_region = ("attn", "mlp")
```

**2. The trainer puts it into the policy.** The model writes no policy, since a recipe belongs to a
run:

```python
# the trainer (proposed), shortened: once the model is built
policy = ops.Policy(
    recipe=args.quantization,                    # "mxfp8"
    default_region=model.default_region,         # ("attn", "mlp")
)
```

**3. The dispatch asks the policy,** with the name of each call (2.2.2):

```python
policy.quantizes("attn.q")                       # True: "attn" covers it
policy.quantizes("mlp")                          # True
policy.quantizes(None)                           # False: a call without a name
```

#### 2.2.4 Includes and excludes

The two flags fill two more fields of the policy. The model and its `default_region` stay as they
are. For Llama with `--quantization=mxfp8 --quantization_exclude=attn.o`:

```python
# the trainer (proposed), shortened
policy = ops.Policy(
    recipe=args.quantization,                    # "mxfp8"
    default_region=model.default_region,         # ("attn", "mlp")
    include=args.quantization_include,           # ()
    exclude=args.quantization_exclude,           # ("attn.o",)
)

policy.quantizes("attn.q")                       # True: in the default region
policy.quantizes("attn.o")                       # False: excluded
```

An entry may name a stage. Each stage has a policy of its own (2.2.1), which keeps what reaches it:

| Entry | Policy of stage 0 | Policy of the other stages |
|---|---|---|
| `attn.o` | `attn.o` | `attn.o` |
| `stage0.attn.o` | `attn.o` | dropped |
| `stage0` | every name | dropped |

This is how a run leaves some layers in BF16, since a name reaches every layer of a stage. The first
2 and the last 8 of Llama 3.1 8B's 32 layers:

```
--quantization=mxfp4 --num_stages=3 --stage_layers=2,22,8 --quantization_exclude=stage0,stage2
```

A checkpoint is tied to the cut, so a run resumes with the same one. A model of one stage cannot do
this: FLUX.1, and Command A+ unless its embedding is frozen.

An entry for a stage that the run does not have is refused when the run starts. A name that no call
carries is an error, raised once the model is traced, with the names that the model has. So is a run
in which no linear layer takes the recipe.

## 3. Backends

Section 2 decides whether a linear layer is quantized. This section says who runs it: a backend,
the kernel library that quantizes the operands and runs the GEMM. It is a provider of today without
the recipe in its name.

### 3.1 The registry

The dispatch has an op and a recipe, and needs an implementation (2.2.2). The registry holds them by
backend and recipe. Today one provider name holds both:

```python
# jax_titan/ops/__init__.py (proposed), shortened
register(Provider("te", te.bf16))                       # today "te"
register(Provider("te", te.mxfp8, recipe="mxfp8"))      # today "te_mxfp8"
register(Provider("xla", xla.mxfp8, recipe="mxfp8"))    # today "xla_mxfp8"
...
```

The implementations of `ops.linear`:

| Backend | BF16 | `fp8` | `mxfp8` | `mxfp4` |
|---|---|---|---|---|
| `native`, plain JAX compiled by XLA | yes | | | |
| `xla`, the quantized GEMMs compiled by XLA | | yes | yes | yes |
| `te`, Transformer Engine | yes | yes | yes | |
| `aiter`, JAX-AITER | yes | | | |
| `triton`, `gluon`, `flydsl` | yes | | | |

- **A recipe is the same on every backend:** the formats and scales of 1.1. The results differ in
  the last bits, and for `fp8` in the tensor that one scale covers (4).
- **`aiter` has a GEMM for `mxfp4` whose output is wrong** ([../pipelines.md](../pipelines.md),
  2026-11-06). It is not registered until it passes `ops.conformance`.
- **What the MX recipes need on `xla`,** and which kernel XLA picks for them, is in
  [../mx_quantization.md](../mx_quantization.md).

### 3.2 Choice of a backend

`--ops` names the backends of an op, in order, as it does today. Without it a quantized GEMM runs on
`xla` and a BF16 one on `native`. A call of `ops.linear` with `--quantization=mxfp8`:

| `--ops` | In the region, in MXFP8 | Outside it, in BF16 |
|---|---|---|
| not written | `xla` | `native` |
| `linear=te` | `te` | `te` |
| `linear=aiter:xla` | `xla`, since `aiter` has no `mxfp8` | `aiter` |

The first backend that can run the call takes it:

```python
# jax_titan/ops/registry.py (proposed), shortened: what the dispatch of 2.2.2 calls
def implementation(op, recipe):
  for backend in order:                        # of --ops, or the default
    impl = registered(backend, recipe, op)
    if impl is not None and can_run(impl):     # its supports(), as today
      return impl
  raise ValueError(...)                        # 3.3
```

A quantized GEMM runs on the backends that the user names and on no other: `linear=te` is TE or an
error, and `linear=te:xla` lets `xla` take what TE cannot run. A BF16 call still ends on `native`.

### 3.3 A linear layer the recipe cannot run on

The policy may say yes to a linear layer that no backend of the order can run under the recipe. The
run then stops with an error. Today such a call computes in BF16 instead. Command A+ trained on
images, with `--quantization=mxfp8` and `--quantization_include=vision`, whose vision tower has an
MLP of 4,304 columns:

```
ValueError: --quantization=mxfp8 cannot run on vision.mlp.1:
  xla: 4096 rows and a weight of [1152, 4304] are not all multiples of 32
Leave it in BF16 with --quantization_exclude=vision.mlp.1.
```

The error comes while the model is traced, before the training or the evaluation step is compiled.
It names the first such linear layer. Here `vision.mlp.2` is the next one, and
`--quantization_exclude=vision.mlp` leaves both in BF16.

### 3.4 Today's provider names

The six names of quantized providers go, with no alias, and a run that still writes one is refused
with the new form in its message:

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

## 4. Quantization and parallelism

Quantization adds no flag of parallelism. One thing depends on the layout of a run: the tensor that
one scale of `fp8` covers. A scale is computed over a tensor as the traced program holds it. For
`fp8` on `xla`, whose scale covers a whole tensor, that tensor depends on the pipeline and on
nothing else.

### 4.1 SPMD: DP, FSDP and TP

Without a pipeline a run is one `jax.jit` program, and every device holds a slice of a sharded
tensor: the SPMD form. A scale comes from the largest magnitude of the values it covers, the amax,
so the question is whether those values are on one device:

| Recipe | One scale covers | The amax across the devices |
|---|---|---|
| `fp8` | a whole tensor | reduced, by a maximum over the devices |
| `mxfp8`, `mxfp4` | a block of 32 values, on one device | nothing to reduce |

Both are automatic, and the user sets nothing:

- **On `xla`** the compiler adds the reduction, since the program is written over the whole tensor.
  It adds 13 for one layer in one step of Llama 3.1 8B with FSDP over 8 GPUs.
- **On `te`** JAX-Titan names the axis of FSDP, and TE reduces the amax of a weight along it. X and
  G keep a scale for each device, as TE designs it: each is decoded with the scale it was cast with.
- **Today `fp8` on `te` is wrong with FSDP.** JAX-Titan names no axis, so every shard of a weight is
  cast with a scale of its own, and after the gather a device decodes the whole weight with the
  scale of its own shard. This design fixes it, with a case of a sharded weight in
  `ops.conformance`.

**A recipe with TP is refused** until a run has shown it: `--quantization has not run with TP`. On
`xla` the recipes have trained on one GPU and with FSDP over 8, and on `te` in a pipeline of two
stages.

### 4.2 MPMD: PP

A pipeline runs the stages on their device meshes: the MPMD form. A stage sees one microbatch at a
time, so every microbatch takes a scale of its own. For `fp8`:

| | Without a pipeline | With a pipeline |
|---|---|---|
| X and G | one scale for the batch of a step | one scale for each microbatch |
| W | one scale | the same, since a weight does not change within a step |

This is automatic, and the result is right: a microbatch is cast and decoded with its own scale. It
differs from a run without a pipeline within the error of the recipe. The MX recipes do not change,
since their blocks lie inside a microbatch.

Other frameworks do the same. Megatron-Core, with Transformer Engine or Primus-Turbo, and TorchTitan
take a scale of X and G for each microbatch, and none computes one for the batch.

- **Across the devices of a stage** the amax is reduced as in 4.1. With `--reduce_grads=step` it is
  not: every device has a whole copy of the weight and its own share of the microbatch.
- **`--num_stages` is a multiple of `--pipeline_parallel`,** since the stages are what the device
  meshes run. This limits the cut of 2.2.4.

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
- **A layer by its index inside a stage** (2.2.4).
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
- **`te` in `fp8` has not run with the axis of FSDP named** (4.1). Its recorded runs gave every
  device a copy of the parameters. That it is wrong with FSDP today was read in the source, not run.
- **TE's MXFP8 with a gradient in E4M3** (1.1) has not been run through `ops.conformance`. Today
  its provider asks TE for E5M2.

### 6.2 Open choices

Each is held one way in the design, and a reviewer may want it the other way:

- **A linear layer that the recipe cannot run on stops the run** (3.3). A warning would keep the
  run alive, and leave a run whose flags say more than it computed.
- **A quantized GEMM runs on the backends that `--ops` names and on no other** (3.2), as in
  Primus-Turbo. `xla` could take what they cannot run, since the recipe stays the same, and a run
  that names `te` would then give the numbers of `xla`.
- **`xla` is a backend apart from `native`,** though XLA compiles both (3.1). One name would make
  `native` decline calls, which it never does today.
- **Command A+'s default region shrinks** to the projections of attention and the shared expert
  (5).
- **One scale of `fp8` covers the tensor that a program holds** (4): the whole device mesh
  without a pipeline, at the cost of reductions across it, and one device with
  `--reduce_grads=step`, or for X and G on `te`. A scale for each device in every layout, as the
  PyTorch frameworks have it, would cost no reduction, and a run without a pipeline would then
  depend on the number of its devices.
- **A layer's position is named by its stage** (2.2.4). A scan cut into segments at the edges of the
  region would name a layer by its index, and leave the stages and the checkpoint as they are.
- **`mxfp4` has its gradient in E2M1,** as today and as MaxText's default. Megatron-Core's 4-bit
  recipes keep a gradient in 8 bits or round it stochastically, and MaxText can take an MXFP8
  gradient.
- **`ops.swiglu` has one name** for its three linear layers (2.2.3), so the down projection of an
  MLP cannot stay in BF16 alone.
- **The names of the flags and of the linear layers** (2.1, 5).
