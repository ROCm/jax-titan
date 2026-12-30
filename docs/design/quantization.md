# RFC: quantization

How a training run computes the GEMMs of its linear layers in 8 or 4 bits: the formats and scales
that a recipe fixes, the linear layers it applies to, and the kernel library that runs them. The
code implements every section, but for `fp8` on `te` with FSDP, which is refused (4.1).

## Contents

- [Overview](#overview)
- [1. Recipes](#1-recipes)
  - [1.1 The flag](#11-the-flag)
  - [1.2 The three GEMMs of a recipe](#12-the-three-gemms-of-a-recipe)
  - [1.3 BF16 for everything else](#13-bf16-for-everything-else)
- [2. The region](#2-the-region)
  - [2.1 The flags](#21-the-flags)
  - [2.2 From the flags to the program](#22-from-the-flags-to-the-program)
    - [2.2.1 The policy](#221-the-policy)
    - [2.2.2 Quantization of a linear layer](#222-quantization-of-a-linear-layer)
    - [2.2.3 The default region](#223-the-default-region)
    - [2.2.4 Includes and excludes](#224-includes-and-excludes)
  - [2.3 The default region of each model](#23-the-default-region-of-each-model)
- [3. Backends](#3-backends)
  - [3.1 The registry](#31-the-registry)
  - [3.2 Choice of a backend](#32-choice-of-a-backend)
  - [3.3 A linear layer the recipe cannot run on](#33-a-linear-layer-the-recipe-cannot-run-on)
  - [3.4 The earlier provider names](#34-the-earlier-provider-names)
- [4. Quantization and parallelism](#4-quantization-and-parallelism)
  - [4.1 SPMD: DP, FSDP and TP](#41-spmd-dp-fsdp-and-tp)
  - [4.2 MPMD: PP](#42-mpmd-pp)
- [5. FP8 delayed scaling](#5-fp8-delayed-scaling)
  - [5.1 Delayed scaling vs current scaling](#51-delayed-scaling-vs-current-scaling)
  - [5.2 The states of delayed scaling](#52-the-states-of-delayed-scaling)
  - [5.3 Start and resume](#53-start-and-resume)
- [6. Limits](#6-limits)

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

A linear layer is a layer with a weight of its own, such as the query projection of attention or the
output head. It is one GEMM in the forward pass and three in training (1.2). Without
`--quantization` a run computes in BF16.

## 1. Recipes

A linear layer computes `Y = XW` from an activation X [M, K] and a weight W [K, N]. With G the
gradient of the loss with respect to Y, its backward pass computes the input gradient `dX = GWᵀ`
and the weight gradient `dW = XᵀG`. A recipe fixes, for X, W and G, the format each is cast to
before a GEMM and the scale it is divided by first. The GEMM runs on the cast values, and its
result is multiplied by the scales and returned in BF16.

### 1.1 The flag

`--quantization` names the recipe of the run. There are four.

| `--quantization=` | X and W | G | One scale covers | Megatron-Core, `fp8_recipe` | MaxText v0.2.7, `quantization` |
|---|---|---|---|---|---|
| not written | BF16 | BF16 | | | |
| `fp8` | E4M3 | E5M2 | the whole tensor | `tensorwise`, format `hybrid` | `te_fp8_currentscaling` |
| `fp8_delayed` | E4M3 | E5M2 | the whole tensor | `delayed`, format `hybrid` | `fp8`, `te_fp8_delayedscaling` |
| `mxfp8` | E4M3 | E4M3 | a block of 32 values along the contracted dimension | `mxfp8`, format `e4m3` | `jax_mxfp8`, `te_mxfp8` |
| `mxfp4` | E2M1 | E2M1 | the same | none | `jax_mxfp4` |

- **The scale comes from the tensor being cast:** its largest magnitude divided by the largest value
  of the format. `fp8_delayed` alone takes that magnitude from earlier steps. In the FP8 recipes a
  scale is one FP32 number. In `mxfp8` and `mxfp4` it is rounded up to a power of two and stored in
  8 bits (E8M0), one for every block.
- **One recipe for a run.** Every linear layer of the region takes it (2), in the training step
  and in the evaluation step. The generation commands take none.
- **Nothing quantized is kept.** Parameters and optimizer state stay FP32, and every step
  quantizes the current values again. A run resumes from a checkpoint of another recipe, and only
  `fp8_delayed` adds something to a checkpoint (5.3).
- **The recipes are fixed.** A user chooses among the four and defines none (6).
- **What a recipe costs in loss** was measured on Llama 3.1 8B over 500 steps
  ([../quantization_vs_maxtext.md](../quantization_vs_maxtext.md)): `fp8` ends 2.36% above BF16,
  `mxfp8` 0.86% and `mxfp4` 1.05%, where a second BF16 seed ends 1.27% from the first.

### 1.2 The three GEMMs of a recipe

Each of the three GEMMs contracts another dimension. A recipe says what each one takes:

| GEMM | Contracts | `fp8` and `fp8_delayed` | `mxfp8` and `mxfp4` |
|---|---|---|---|
| `Y = XW` | K | X and W, each cast with its scale | X and W, cast in blocks along K |
| `dX = GWᵀ` | N | G, cast with its scale; the W of the forward pass | G and W, cast in blocks along N |
| `dW = XᵀG` | M | the X of the forward pass and the same G | X and G, cast in blocks along M |

- **The FP8 recipes cast each tensor once.** X and W are cast for the forward pass and used again
  in the backward pass, which casts G once for its two GEMMs.
- **The MX recipes cast each tensor twice,** once along each dimension it is contracted in, since
  a block follows the contracted dimension.
- **The MX recipes need M, K and N to be multiples of 32,** each being the contracted dimension of
  one of the three GEMMs.
- **The backward pass ignores the rounding:** a gradient passes through a cast as through the
  identity.

### 1.3 BF16 for everything else

A recipe quantizes BF16 values. A quantized GEMM takes X and W in BF16 and returns BF16, and
whatever is outside the region computes as it does without the flag.

- **BF16 is the default of `--dtype`,** the format a model computes in. Parameters and optimizer
  state are FP32, and a model casts its parameters to BF16 before its layers.
- **A recipe with another `--dtype` is refused** when the run starts:
  `--quantization=mxfp8 takes --dtype=bfloat16, not float32`.
- **There is no FP16 recipe.** JAX-Titan has no loss scaling, and this design adds none.

## 2. The region

The region is the set of linear layers that the recipe applies to. The three GEMMs of a linear layer
(1.2) are quantized together or not at all. A model says which of its linear layers a recipe covers
by default, and two flags add to that and take away from it by name. Megatron-Core and MaxText are
configured the same way: the framework sets a default, and a user names what differs from it.

### 2.1 The flags

Both flags take names of linear layers, which a model gives (2.2.3).

| Flag | Default | What it sets | Megatron-Core | MaxText |
|---|---|---|---|---|
| `--quantization_include=NAMES` | none | linear layers added to the model's default region, such as the output head of Command A+ | `fp8_output_proj`, an MXFP8 output head | `quantize_logits_proj`, with `fp8_full` |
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
--quantization=mxfp8                                    Llama's default region (2.3)
--quantization=mxfp8 --quantization_exclude=attn.o      the output projection of attention stays BF16
--quantization=mxfp8 --quantization_exclude=mlp         the projections of attention alone
--quantization=mxfp4 --num_stages=3 --stage_layers=2,22,8 --quantization_exclude=stage0,stage2
                                                        the first 2 and the last 8 decoder layers stay BF16 (2.2.4)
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
the model    covers attn and mlp by default              its names: attn.q attn.k attn.v attn.o mlp
region       attn.q  attn.k  attn.v  mlp                 the default, plus include, minus exclude
calls        ops.linear(x, p["wq"], name="attn.q")       in the region: mxfp8
             ops.linear(attn, p["wo"], name="attn.o")    excluded: BF16
backend      xla for mxfp8, native for BF16              --ops names none (3.2)
program      attn.q   a scaled dot on E4M3 blocks of 32 with E8M0 scales, on the kernel XLA picks
             attn.o   a BF16 GEMM
```

#### 2.2.1 The policy

The policy is what the dispatch asks about every call of an op. It holds the backends to try for
each op, in order, which `--ops` sets, and the recipe with its region, so one policy answers two
questions about a call: whether it is quantized (2.2.2), and which backend runs it (3.2).

```python
# jax_titan/ops/registry.py, shortened: the policy of one stage
@dataclasses.dataclass(frozen=True)
class Policy:
  ...                                       # prefs and stages: the backends of --ops
  recipe: str | None = None                 # --quantization
  default_region: tuple[str, ...] = ()      # of the model (2.2.3)
  include: tuple[str, ...] = ()             # --quantization_include, as it reads in this stage (2.2.4)
  exclude: tuple[str, ...] = ()             # --quantization_exclude, the same

  def quantizes(self, name: str | None) -> bool:
    """Whether the recipe applies to the call of this name: in the default
    region or `include`, and not in `exclude`. A call without a name never
    takes it."""
```

Each stage has a policy of its own, and the trainer traces the function of a stage under it. The
recipe is the same in every stage, and the region can differ.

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
# jax_titan/ops/registry.py, simplified
def dispatch(op, *args, name=None):
  policy = current_policy()
  if policy.quantizes(name):
    impl = implementation(op, policy.recipe)   # the GEMM of "fp8", "mxfp8", ...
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

**1. The model defines it.** A linear layer gets its name at the call (2.3), and `default_region`
lists the names that a recipe covers, or prefixes of them:

```python
# jax_titan/models/llama.py, shortened; `state` is that of fp8_delayed (5.2)
def _decoder_layer(cfg, h, p, state=None):
  q = ops.linear(x, p["wq"], name="attn.q", state=state.get("wq"))   # and attn.k, attn.v, attn.o
  ...
  # names three linear layers
  return h + ops.swiglu(x, p["w_gate"], p["w_up"], p["w_down"], name="mlp", state=mlp)

class Model:
  default_region = ("attn", "mlp")
```

**2. The trainer puts it into the policy.** The model writes no policy, since a recipe belongs to a
run:

```python
# jax_titan/trainer/layout.py, simplified: once the model is built, before its stages are traced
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
# jax_titan/trainer/layout.py, simplified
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

This is how a run leaves some decoder layers in BF16, since a name reaches every decoder layer of a
stage. The first 2 and the last 8 of the 32 in Llama 3.1 8B:

```
--quantization=mxfp4 --num_stages=3 --stage_layers=2,22,8 --quantization_exclude=stage0,stage2
```

A checkpoint is tied to the cut, so a run resumes with the same one. A model of one stage cannot do
this: FLUX.1, and Command A+ unless its embedding is frozen.

An entry for a stage that the run does not have is refused when the run starts. A name that no call
carries is an error, raised once the model is traced, with the names that the model has. So is a run
in which no linear layer takes the recipe.

### 2.3 The default region of each model

| Model | `default_region` | Other names, in BF16 unless included | No recipe reaches |
|---|---|---|---|
| Llama | `attn`, `mlp` | | the output head, an `einsum` |
| Command A+ | `attn`, `mlp` (the shared expert) | `router`, `lm_head`, `vision`, `projector` | the routed experts, three `einsum`s |
| Ideogram 4 | `attn`, `mlp` | `mod`, `embed`, `final` | the text encoder and the autoencoder, which a training step does not run |
| FLUX.1 | `attn`, `mlp`, `out` | `mod`, `embed`, `final` | |

- **All but Llama changed:** before this design a recipe reached the other names of this table
  too.
- **An adapter model takes no recipe,** and `--quantization` with one is refused. Its linear layers
  are in the code of its own repository and call no op of JAX-Titan.

## 3. Backends

Section 2 decides whether a linear layer is quantized. This section says who runs it: a backend,
the kernel library that quantizes the operands and runs the GEMM.

### 3.1 The registry

The dispatch has an op and a recipe, and needs an implementation (2.2.2). The registry holds them by
backend and recipe, where one provider name held both before this design:

```python
# jax_titan/ops/__init__.py, simplified
register(Provider("te", te.bf16))                       # "te", as before
register(Provider("te", te.mxfp8, recipe="mxfp8"))      # was "te_mxfp8"
register(Provider("xla", xla.mxfp8, recipe="mxfp8"))    # was "xla_mxfp8"
...
```

The implementations of `ops.linear`:

| Backend | BF16 | `fp8` | `fp8_delayed` | `mxfp8` | `mxfp4` |
|---|---|---|---|---|---|
| `native`, plain JAX compiled by XLA | yes | | | | |
| `xla`, the quantized GEMMs compiled by XLA | | yes | yes | yes | yes |
| `te`, Transformer Engine | yes | yes | yes | yes | |
| `aiter`, JAX-AITER | yes | | | | yes |
| `triton`, `gluon`, `flydsl` | yes | | | | |

- **A recipe has the same formats on every backend,** those of 1.1. The results differ in the last
  bits, and for `fp8` in the values that one scale covers: on `te` X and G take one for each device
  (4.1).
- **`aiter` has `mxfp4` alone.** At the JAX-AITER of `third_party/jax-aiter`, with two settings
  of its own that the backend sets, its MXFP4 GEMMs pass `ops.conformance` in every mode but
  `vmap` ([../pipelines.md](../pipelines.md#mxfp4-gemms-of-jax-aiter-2026-12-29-4x-mi355x)). The
  backend keeps the input of each GEMM in the batch's tensor placement, which FSDP needs (4.1).
  The GEMMs decline dimensions that are not multiples of 256.
- **What the MX recipes need on `xla`** is in
  [../quantization.md](../quantization.md#requirements-and-pitfalls), and which kernels XLA picked
  for them in [../quantization_vs_maxtext.md](../quantization_vs_maxtext.md#gemms).

### 3.2 Choice of a backend

`--ops` names the backends of an op, in order. Without it a quantized GEMM runs on `xla` and a BF16
one on `native`. A call of `ops.linear` with `--quantization=mxfp8`:

| `--ops` | In the region, in MXFP8 | Outside it, in BF16 |
|---|---|---|
| not written | `xla` | `native` |
| `linear=te` | `te` | `te` |
| `linear=aiter:xla` | `xla`, since `aiter` has no `mxfp8` | `aiter` |

The flag works op by op. Llama's MLP is `ops.swiglu`, so TE for all of its linear layers is
`--ops=linear=te,swiglu=te`.

The first backend that can run the call takes it:

```python
# jax_titan/ops/registry.py, simplified: what the dispatch of 2.2.2 does
def implementation(op, recipe):
  for backend in order:                        # of --ops, or the default
    impl = registered(backend, recipe, op)
    if impl is not None and can_run(impl):     # its supports()
      return impl
  raise CannotRun(...)                         # 3.3
```

A quantized GEMM runs on the backends that the user names and on no other: `linear=te` is TE or an
error, and `linear=te:xla` lets `xla` take what TE cannot run. A BF16 call still ends on `native`.

### 3.3 A linear layer the recipe cannot run on

The policy may say yes to a linear layer that no backend of the order can run under the recipe. The
run then stops with an error: a quantized call never falls back to BF16. Command A+ trained on
images, with `--quantization=mxfp8` and `--quantization_include=vision`, whose vision tower has an
MLP of 4,304 columns:

```
ValueError: --quantization=mxfp8 cannot run on vision.mlp.1:
  xla: 16384 rows and a weight of [1152, 4304] are not all multiples of 32
Leave it in BF16 with --quantization_exclude=vision.mlp.1.
```

The error comes while the training step and then the evaluation step are traced, before the first
step runs. It names the first such linear layer. Here `vision.mlp.2` is the next one, and
`--quantization_exclude=vision.mlp` leaves both in BF16.

### 3.4 The earlier provider names

The six names of quantized providers are gone, with no alias, and a run that still writes one is
refused with the new form in its message:

| Before | With this design |
|---|---|
| `--ops=linear=xla_fp8,swiglu=xla_fp8` | `--quantization=fp8` |
| `--ops=linear=xla_mxfp8,swiglu=xla_mxfp8` | `--quantization=mxfp8` |
| `--ops=linear=xla_mxfp4,swiglu=xla_mxfp4` | `--quantization=mxfp4` |
| `--ops=linear=te_fp8,swiglu=te_fp8` | `--quantization=fp8 --ops=linear=te,swiglu=te` |
| `--ops=linear=te_mxfp8,swiglu=te_mxfp8` | `--quantization=mxfp8 --ops=linear=te,swiglu=te` |
| `--ops=linear=aiter_mxfp4,swiglu=aiter_mxfp4` | `--quantization=mxfp4 --ops=linear=aiter,swiglu=aiter` (3.1) |
| `--ops=linear=xla_mxfp8`, without `swiglu` | `--quantization=mxfp8 --quantization_exclude=mlp` |
| `stage1.linear=native,stage1.swiglu=native`, to keep a stage in BF16 | `--quantization_exclude=stage1` |

## 4. Quantization and parallelism

Quantization adds no flag of parallelism. Whether the layout of a run changes its numbers depends on
the recipe, and a change stays within the error of the recipe:

- **`fp8` without a pipeline:** on `xla` the number of GPUs changes nothing. On `te` X and G take a
  scale for each device (4.1).
- **`fp8` with a pipeline:** X and G take a scale for each microbatch (4.2).
- **`fp8_delayed`:** the number of GPUs changes nothing (5.2), and a pipeline is refused.
- **`mxfp8` and `mxfp4`:** nothing changes, since a block of 32 values is the same in every layout.

### 4.1 SPMD: DP, FSDP and TP

Without a pipeline a run is one `jax.jit` program, and every device holds a slice of a sharded
tensor: the SPMD form. A scale comes from the largest magnitude of the values it covers, the amax,
so the question is whether those values are on one device:

| Recipe | One scale covers | The amax across the devices |
|---|---|---|
| `fp8` | a whole tensor | reduced by a maximum on `xla`; not reduced on `te`, where each device scales its share by itself |
| `fp8_delayed` | a whole tensor | reduced by a maximum on both backends, for the scales of later steps (5.2) |
| `mxfp8`, `mxfp4` | a block of 32 values | nothing to reduce: a block is on one device, when the share of each device is a multiple of 32 |

Both are automatic, and the user sets nothing:

- **On `xla`** the compiler adds the reduction, since the program is written over the whole tensor:
  13 all-reduces for one decoder layer in one step of Llama 3.1 8B with FSDP over 8 GPUs.
- **On `te` with `fp8`** every device casts its share of a tensor with a scale of its own, as TE
  designs it, since JAX-Titan names no axis to TE. A share is decoded on the device that cast it,
  with the scale it was cast with.
- **`fp8` on `te` is wrong with FSDP, and refused:** `--quantization=fp8 on te is wrong with FSDP`.
  FSDP gathers a weight for its GEMM, so TE gathers values that every device cast with a scale of
  its own, and decodes them all with one of these scales: W in `Y = XW`, and G in `dX = GWᵀ`.
  `ops.conformance` has two modes for it, a weight sharded along K and one along N.
- **Naming the axis of FSDP to TE would fix `linear` and not `swiglu`.** TE then reduces the amax
  of a weight along the axis: in both modes on 4 GPUs the FP8 GEMM of `linear` has the error of
  one GPU, but `swiglu`, three such GEMMs in a row, still exceeds the error of the recipe with the
  weights sharded along K. So JAX-Titan names no axis, and the refusal stays.
- **`fp8_delayed` runs on `te` with FSDP.** Its scale is a state that every device holds the same,
  so a gathered weight is decoded with the scale it was cast with (5.2).
- **`mxfp4` on `aiter` runs with FSDP, with the input of each GEMM in the batch's tensor
  placement.** JAX-AITER partitions the gradient of a weight for an input that is split along its
  tokens alone. A model keeps its activations so at stage boundaries, and the input of `swiglu`'s
  third GEMM is inside the op: FSDP splits `w_down` along the MLP's hidden dimension, and Shardy
  split that input along it too, which JAX-AITER's partitioning cannot name. So a layout gives the
  ops the batch's tensor placement while it traces a stage, and the backend keeps each input in
  it. `ops.conformance` runs its two FSDP modes as a training step does, with that placement set
  and each gradient in the tensor placement of its weight, where the failure shows without it
  ([../pipelines.md](../pipelines.md#mxfp4-gemms-of-jax-aiter-with-fsdp-2026-12-30-8x-mi350x)).
  JAX-AITER also needs each device's share of a weight to be a multiple of 256 in the dimension
  that FSDP splits it along, which no call of the op shows: a model that does not meet this fails
  while its step compiles.

**TP needs nothing more.** TP never gathers a weight that it shards, so on both backends every
shard is decoded with the scale it was cast with. Llama 3.1 8B trains with TP 2 and DP 2 under
every recipe of `xla` and of `te` ([../quantization.md](../quantization.md#support-matrix)).

### 4.2 MPMD: PP

A pipeline runs the stages on their device meshes: the MPMD form. A stage sees one microbatch at a
time, so every microbatch takes a scale of its own. For `fp8` on `xla`:

| | Without a pipeline | With a pipeline |
|---|---|---|
| X and G | one scale for the batch of a step | one scale for each microbatch, or for each device's share of it with `--reduce_grads=step`, Llama's default |
| W | one scale | the same, since a weight does not change within a step |

This is automatic, and the result is right: a microbatch is cast and decoded with its own scale. It
differs from a run without a pipeline within the error of the recipe. The MX recipes do not change,
since their blocks lie inside a microbatch.

Other frameworks do the same. Megatron-Core, with Transformer Engine or Primus-Turbo, and TorchTitan
take a scale of X and G for each microbatch on each device, and none computes one for the batch.

- **Across the devices of a stage** the amax is reduced as in 4.1, but not with
  `--reduce_grads=step`, where every device has a whole copy of the weight.
- **`te` needs `--per_device=shard_map` with `--reduce_grads=step`.** The default is `jax.vmap`, for
  which TE has no batching rule, and the run stops (3.3).
- **`--num_stages` is a multiple of `--pipeline_parallel`,** since the stages are what the device
  meshes run. This limits the cut of 2.2.4.

## 5. FP8 delayed scaling

`--quantization=fp8_delayed` is FP8 with the formats, the region and the backends of `fp8`. Its
scales come from earlier steps, so a run has to keep something from one step to the next. Llama
3.1 8B trains with it on `xla` and on `te`, with DP, FSDP and TP
([../quantization.md](../quantization.md#support-matrix)). It is refused with a pipeline and with a
model other than Llama (5.2):

```
--quantization=fp8_delayed has not run with a pipeline: use --quantization=fp8
--quantization=fp8_delayed has not run with flux-dev: use --quantization=fp8
```

### 5.1 Delayed scaling vs current scaling

| | Current scaling, `fp8` | Delayed scaling, `fp8_delayed` |
|---|---|---|
| The amax behind a scale | of the tensor being cast | the largest of the last 1,024 steps |
| Before a cast | the tensor is read for its amax, and the amax is reduced across the devices (4.1) | nothing: the scale is known |
| Kept between steps | nothing | the states of 5.2 |
| A value above the range | cannot occur | is clipped to the largest value of the format |

- **It is for speed:** a cast waits neither for an amax nor for its reduction. The gain is not
  measured in JAX-Titan. With FSDP over 8 GPUs MaxText's delayed FP8 runs 1.22 times as fast as
  its BF16, and JAX-Titan's `fp8` 1.15 times
  ([../quantization_vs_maxtext.md](../quantization_vs_maxtext.md)), but the frameworks differ in
  more than the recipe.
- **Other frameworks:** it is the `fp8` of MaxText and the default FP8 recipe of Megatron-Core.
  torchao had it and removed it.

### 5.2 The states of delayed scaling

A state belongs to one GEMM: a scale and an amax history for each of X, W and G, the history being
the amax in each of the last 1,024 steps. Every linear layer of the region has one for each decoder
layer, and `ops.swiglu` one for each of its three GEMMs. The layout and the update of a state are
those of Transformer Engine's delayed scaling, so both backends take the same state: a tensor is
cast with its scale, then its amax goes into the history, and the scale of the next step comes
from the largest amax of the history.

The states are a tree of their own in the training state, beside the parameters and the optimizer
state, so neither the clipping of gradients nor the optimizer touches them. A training step takes
them and replaces them by their gradient:

```python
# jax_titan/trainer/layout.py, shortened
def delayed_loss(stage_params, states, *batch):
  return loss_fn([{**p, "delayed_state": s} for p, s in zip(stage_params, states)], *batch)

def delayed_step(stage_params, opt_states, states, *batch):
  # The gradient of the state is the state after the step, which replaces it.
  loss, (grads, states) = jax.value_and_grad(delayed_loss, argnums=(0, 1))(
      stage_params, states, *batch)
  params, opt_states, loss, norm = update(stage_params, opt_states, loss, grads)
  return params, opt_states, states, loss, norm
```

- **The gradient of a state is the state after the step.** An implementation casts with the scale
  it is given and returns the updated scale and history as the gradient of the state, since the
  amax of G is known only in the backward pass. `xla` updates the state in its own code, and `te`
  lets TE update it.
- **The model hands each linear layer its state.** Llama tells the trainer which of its weights
  have one (`Model.delayed_state_layers`), scans the states with its weights, so that each decoder
  layer has its own, and gives each call its state:

  ```python
  # jax_titan/models/llama.py, shortened
  h, _ = jax.lax.scan(body, h, (layers, state) if state else layers)        # in _run_layers
  q = ops.linear(x, p["wq"], name="attn.q", state=state.get("wq"))         # in _decoder_layer
  ```

  A model without this is refused with the recipe, which is every model but Llama.
- **A state has one call in a step.** Gradients add up, so two calls on one state would leave their
  sum in it. Without a pipeline a step runs all its microbatches as one batch, and every GEMM of
  every decoder layer has a state of its own. A stage of a pipeline runs once for each microbatch,
  which is why a pipeline is refused.
- **Across the devices** an amax is the maximum over all of them, on both backends and without a
  setting of the user. All devices scale by the same number, so the number of GPUs changes nothing.
- **The evaluation step** reads the states and writes none.

### 5.3 Start and resume

- **A new run** has scales of 1 and empty histories, as in Transformer Engine and MaxText, so its
  first step casts with a scale of 1. Small values of G become zero in E5M2 in that step. The amax
  is taken before the cast, so the second step has its scales.
- **A checkpoint holds the states,** so a run resumes with its scales, on any number of GPUs.
- **A checkpoint without them,** of another recipe or of a region with other linear layers, is
  resumed as a new run starts: with new states.
- **A run of another recipe** resumes from a checkpoint of `fp8_delayed` and leaves its states.

## 6. Limits

Not in this design:

- **More than the four recipes:** NVFP4, a recipe that a user defines, two recipes in one run.
- **`fp8_delayed` with a pipeline, or with a model other than Llama** (5).
- **A GEMM that does not go through `ops.linear` or `ops.swiglu`,** such as the routed experts of
  Command A+.
- **Adapter models** (2.3).

Not yet run:

- **A recipe on a model other than Llama,** or on a GPU other than gfx950.
- **`fp8` on `te` with FSDP,** refused until `swiglu` passes (4.1).
