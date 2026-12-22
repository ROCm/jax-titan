# RFC: quantization by interception

How a training run computes the GEMMs of its linear layers in 8 or 4 bits with no code for
quantization in its model: the formats and scales that a recipe fixes, the linear layers it applies
to, and the kernel library that runs them. A JAX-Titan model computes its linear layers with the
operators `ops.linear` and `ops.swiglu`, with two exceptions (6), and names the pieces of its code
with scopes ([scopes.md](scopes.md)). JAX-Titan intercepts the calls of these two operators and
decides for each call, by the path of the scopes around it, whether its GEMMs are quantized. This
is a proposal: the tree implements neither this design nor the scopes. Section 5 says what a
prototype of both has shown.

## Contents

- [Overview](#overview)
- [1. Recipes](#1-recipes)
  - [1.1 The flag](#11-the-flag)
  - [1.2 The three GEMMs of a recipe](#12-the-three-gemms-of-a-recipe)
  - [1.3 BF16 for everything else](#13-bf16-for-everything-else)
- [2. The region](#2-the-region)
  - [2.1 The names and the flags](#21-the-names-and-the-flags)
  - [2.2 The default region](#22-the-default-region)
  - [2.3 From the flags to the program](#23-from-the-flags-to-the-program)
    - [2.3.1 The policy](#231-the-policy)
    - [2.3.2 The dispatch](#232-the-dispatch)
    - [2.3.3 The place of interception](#233-the-place-of-interception)
  - [2.4 The checks and the printout of a run](#24-the-checks-and-the-printout-of-a-run)
- [3. Backends](#3-backends)
  - [3.1 The registry](#31-the-registry)
  - [3.2 Choice of a backend](#32-choice-of-a-backend)
  - [3.3 A linear layer the recipe cannot run on](#33-a-linear-layer-the-recipe-cannot-run-on)
  - [3.4 The provider names of today](#34-the-provider-names-of-today)
- [4. Quantization and parallelism](#4-quantization-and-parallelism)
  - [4.1 The region in every layout](#41-the-region-in-every-layout)
  - [4.2 SPMD: DP, FSDP and TP](#42-spmd-dp-fsdp-and-tp)
  - [4.3 MPMD: PP](#43-mpmd-pp)
- [5. Evidence](#5-evidence)
- [6. Limits](#6-limits)

## Overview

A run that quantizes says three things, each with flags of its own:

- The **recipe** says what the numbers of a quantized GEMM are.
- The **region** says which linear layers of the model take the recipe.
- The **backend** says which kernel library quantizes and runs them.

The table below gives who says each, and with which flag.

<p align="center">
  <img src="../images/quantization_interception.png" width="760" alt="Overview of the design. The JAX-Titan trainer takes a model's name and the flags of quantization. Quantization is what a run says, each with flags of its own: the recipe, which is the numbers; the region, which is the linear layers; and the backend, which is the library. The model's scopes name its linear layers, and nothing in it is for quantization. The operators run, for every linear layer, a quantized GEMM or the BF16 one. The step is one program of JAX JIT or Shardy MPMD, which XLA, Transformer Engine and AITER run on ROCm.">
</p>

| | What it says | Who says it | Flag |
|---|---|---|---|
| **Recipe** | the format each operand of a GEMM is cast to, and the scale it is divided by first | the user | `--quantization` (1) |
| **Region** | the linear layers of the model that the recipe applies to | a rule by default, the user by path | `--quantization_include`, `--quantization_exclude` (2) |
| **Backend** | the kernel library that quantizes the operands and runs the GEMM | the user; `xla` by default for a quantized GEMM | `--ops` (3) |

A linear layer is a layer with a weight of its own, a matrix that it multiplies its input by, such
as the query projection of attention or the output head. It is one GEMM in the forward pass and
three in training (1.2). Without `--quantization` a run computes in BF16.

**A model has no code for quantization.** It calls the operators as it does today, inside the
scopes that name its parts, here in Llama's decoder layer:

```python
# jax_titan/models/llama.py, proposed and shortened: two calls inside the scopes of scopes.md
with ops.scope("q"):                     # inside the scopes layers and attn: layers/attn/q
  q = ops.linear(x, p["wq"]).reshape(b, s, cfg.num_query_heads, cfg.head_dim)

with ops.scope("mlp"):                   # inside the scope layers: layers/mlp
  x = ops.rms_norm(h, p["mlp_norm"], cfg.norm_eps)
  return h + ops.swiglu(x, p["w_gate"], p["w_up"], p["w_down"])
```

The scopes are a design of their own, which names nothing of quantization
([scopes.md](scopes.md)). This design reads the path that they give to a call.

**Today** the recipe and the backend are one provider name of `--ops`, as in
`--ops=linear=xla_fp8,swiglu=xla_fp8` (3.4). Every call of an operator takes it, in a run or in one
stage of it, so a run cannot treat two linear layers of one operator and one stage differently. A
call that the provider declines runs in BF16 without an error (3.3).

## 1. Recipes

A linear layer computes `Y = XW` from an activation X [M, K] and a weight W [K, N]. The M rows of X
are, for most linear layers, the tokens of all the samples of a batch. With G the
gradient of the loss with respect to Y, its backward pass computes the input gradient `dX = GWᵀ`
and the weight gradient `dW = XᵀG`. A recipe fixes, for X, W and G, the format each is cast to
before a GEMM and the scale it is divided by first. The GEMM runs on the cast values and
multiplies the scales back in, and its result is BF16.

### 1.1 The flag

`--quantization` names the recipe of the run. There are three.

| `--quantization=` | X and W | G | One scale covers | Megatron-Core, `fp8_recipe` | MaxText v0.2.7, `quantization` |
|---|---|---|---|---|---|
| not written | BF16 | BF16 | | | |
| `fp8` | E4M3 | E5M2 | the whole tensor | `tensorwise`, format `hybrid` | `te_fp8_currentscaling` |
| `mxfp8` | E4M3 | E4M3 | a block of 32 values along the contracted dimension | `mxfp8`, format `e4m3` | `jax_mxfp8`, `te_mxfp8` |
| `mxfp4` | E2M1 | E2M1 | the same | none | `jax_mxfp4` |

- **A scale comes from the values it covers,** in the step that casts them: their largest
  magnitude divided by the largest value of the format. In `fp8` it covers a whole tensor and is
  one FP32 number. In `mxfp8` and `mxfp4` it covers a block of 32 values, is rounded up to a power
  of two and is stored in 8 bits (E8M0).
- **One recipe for a run.** Every linear layer of the region takes it (2), in the training step
  and in the evaluation step. The generation commands take none.
- **Nothing quantized is kept.** Trained parameters and optimizer state stay FP32, and every step
  quantizes the current values again. Neither a checkpoint nor `--save_params` holds a quantized
  value, and a run resumes from a checkpoint of another recipe, or of none.
- **The recipes are fixed.** A user chooses among the three and defines none (6).
- **What a recipe costs in loss** was measured on Llama 3.1 8B over 500 steps
  ([../quantization_vs_maxtext.md](../quantization_vs_maxtext.md)): `fp8` ends 2.36% above BF16,
  `mxfp8` 0.86% and `mxfp4` 1.05%, where a second BF16 seed ends 1.27% from the first.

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
  one of the three GEMMs. On `te`, `fp8` needs multiples of 16 (3.1).
- **The backward pass ignores the rounding:** a gradient passes through a cast as through the
  identity.

### 1.3 BF16 for everything else

A recipe quantizes BF16 values. A quantized GEMM takes X and W in BF16 and returns BF16, and
whatever is outside the region computes as it does without the flag.

- **BF16 is the default of `--dtype`,** the format a model computes in. Trained parameters and
  optimizer state are FP32, and a model casts its parameters to BF16 before its layers.
- **A recipe with another `--dtype` is refused** when the run starts:
  `--quantization=mxfp8 takes --dtype=bfloat16, not float32`.
- **There is no FP16 recipe.** JAX-Titan has no loss scaling, and this design adds none.

## 2. The region

The region is the set of linear layers that the recipe applies to. The three GEMMs of a linear layer
(1.2) are quantized together or not at all. A rule gives the region of a run that names none (2.2),
and two flags add to it and take away from it by path (2.1). Megatron-Core and MaxText are
configured the same way: the framework sets a default, and a user names what differs from it.

### 2.1 The names and the flags

A linear layer is named by the path of its call: the names of the scopes around the call of
`ops.linear` or `ops.swiglu` that computes it, joined by `/`
([scopes.md](scopes.md#12-the-path)). The scopes of the four models use one set of names, and the
`ops:` lines of a run print the path of every call (2.4). The linear layers of Llama:

| Path | Linear layer |
|---|---|
| `layers/attn/q`, `layers/attn/k`, `layers/attn/v` | the query, key and value projections of attention |
| `layers/attn/o` | the output projection of attention |
| `layers/mlp` | the three of the MLP, which `ops.swiglu` computes in one call |

Llama computes its output head with an `einsum`, which is no call of an operator and has no path
(6). The paths of the four models are in [scopes.md](scopes.md#23-the-four-models).

Both flags take paths. The last two columns give the nearest options of Megatron-Core and of
MaxText:

| Flag | Default | What it sets | Megatron-Core | MaxText |
|---|---|---|---|---|
| `--quantization_include=PATHS` | none | linear layers added to the default region, such as the output head of Command A+ | `fp8_output_proj`, an MXFP8 output head | `quantize_logits_proj`, with `fp8_full` |
| `--quantization_exclude=PATHS` | none | linear layers taken out of the region, which compute in BF16 | a rule for a module with no recipe; `first_last_layers_bf16` | `unquantized_modules`; `quantize_router_proj`, in its recipes on Qwix (2.3.3) |

An entry is a path, a prefix of paths or a stage:

- **`layers/attn/o`** is the linear layer of that path, in every stage.
- **`layers/attn`** is every linear layer whose path begins with `layers/attn/`.
- **`stage0`** is every linear layer of stage 0, and **`stage0/layers/attn/o`** that one in stage 0
  alone.

A stage is one of the parts that a model is cut into along its stack of layers: `--num_stages` and
`--stage_layers` set the cut, and a model that is not cut is one stage. An entry covers calls of
`ops.linear` and `ops.swiglu` and no others: the scope `layers/attn` also holds the norm, the
rotary embedding and `ops.attention`, which no recipe reaches (6).

The region of a stage is the default region, plus what `--quantization_include` covers, minus what
`--quantization_exclude` covers. Each flag takes its entries separated by commas, and there are no
wildcards. Either flag without `--quantization` is refused.

After `python -m jax_titan.trainer.train --model=llama3.1-8b`:

```
--quantization=mxfp8
    Llama's default region (2.2)
--quantization=mxfp8 --quantization_exclude=layers/attn/o
    the output projection of attention stays BF16
--quantization=mxfp8 --quantization_exclude=layers/mlp
    the projections of attention alone
--quantization=mxfp4 --num_stages=3 --stage_layers=2,22,8 --quantization_exclude=stage0,stage2
    the first 2 and the last 8 decoder layers stay BF16
```

- **A path names the linear layer of every block that a scan runs,** since a scan traces its body
  once. A block of a model is one of the repeated units that it stacks, in Llama a decoder layer,
  and not the block of 32 values of 1.1. So `layers/attn/q` is the query projection of all 32
  decoder layers. To treat some decoder layers differently, a run cuts the model into stages and
  names a stage, as in the last line. A checkpoint is tied to the cut, so a run resumes with the
  same one. Two models cannot be cut, so a run of them cannot do this: FLUX.1, and Command A+
  unless `--freeze=embed` freezes its embedding.
- **The three linear layers of `ops.swiglu` have one path,** so they are in the region together
  or not at all.

### 2.2 The default region

With neither flag, the region is the attention and the MLP of a model's blocks: every linear layer
whose path begins with `layers/` and has `attn` or `mlp` among its names. The rule is in the
policy, the same for every model, and it reads the names that the scopes of the four models share
([scopes.md](scopes.md#22-the-names)). A model writes nothing for it. MaxText's newer models (`m3`)
choose their default by a rule over the structure too: every projection under the decoder stack.

What the rule gives for each JAX-Titan model, and what is outside it:

| Model | In the default region | In BF16 unless `--quantization_include` adds it | No recipe reaches |
|---|---|---|---|
| Llama | `layers/attn/{q,k,v,o}`, `layers/mlp` | none | the output head, an `einsum` |
| Command A+ | `layers/attn/{q,k,v,o}`, and `layers/mlp`, its shared MLP | `layers/router`; `head`, the output head; trained on images, `vision` and `projector` | the routed experts, three `einsum`s |
| Ideogram 4 | `layers/attn/{q,k,v,o}`, `layers/mlp` | `layers/mod`, `embed`, `head` | the text encoder and the autoencoder, which a training step does not run |
| FLUX.1 | the `attn` and the `mlp` of `layers/double/img`, of `layers/double/txt` and of `layers/single` | the `mod` of these three, `embed`, `head` | none |

`{q,k,v,o}` stands for four paths. The rule leaves four kinds of linear layer in BF16. A run can
add each by its path:

- **A linear layer of the conditioning has one row for each sample,** where a linear layer of a
  block has one for each token: the `mod` of a block and of the head, which turns the conditioning
  into the factors that modulate them, and the linear layers of `embed` that make the
  conditioning, such as `embed/time` and `embed/cond`. The samples are those of a step or, in a
  pipeline, of a microbatch or of a device's share of it (4.3). For `mxfp8` on `te` they are
  always those of a device's share (4.2). The MX recipes need a multiple of 32 rows (1.2) and
  `fp8` on `te` one of 16, so with 8 samples in a step a run of either that includes such a linear
  layer stops and names it (3.3). `fp8` on `xla` takes it.
- **The router of Command A+ picks the experts of every token** from the output of its GEMM, so a
  quantized router can pick other experts.
- **The output head and the embedders are outside the blocks.** Megatron-Core and MaxText leave
  the output head in BF16 by default too, and add it with the options of 2.1.
- **The vision tower of Command A+ is a transformer of its own,** under `vision`, and the two
  linear layers of `projector` follow it. The MLP of the vision tower has 4,304 columns, which is
  no multiple of 32: `vision/layers/mlp/in` and `vision/layers/mlp/out`.

A linear layer outside the rule, whose path does not begin with `layers/` or has neither name,
stays in BF16, and no error says so: the `ops:` lines show it without a recipe (2.4). In the other
direction the rule takes whatever is inside the `attn` or the `mlp` of a block, so a model opens no
scope there for a linear layer that is to stay outside, such as a router. Where no linear layer of
a model is in the region, the run stops (2.4).

### 2.3 From the flags to the program

For every call of `ops.linear` and `ops.swiglu` JAX-Titan decides, while it traces the model,
whether the call takes the recipe or computes in BF16. Three parts make that decision:

| Who | Does what | Code |
|---|---|---|
| **The model** | names its parts with scopes, and says nothing of quantization | `ops.scope` ([scopes.md](scopes.md)) |
| **The policy** | decides for each path whether the recipe applies | `Policy.quantizes` (2.3.1) |
| **The dispatch** | takes the path of a call, asks the policy, and runs the call on the recipe's GEMM or on the BF16 one | `registry.dispatch` (2.3.2, 3.2) |

One command, down to the program:

```
flags        --model=llama3.1-8b --quantization=mxfp8 --quantization_exclude=layers/attn/o
region       layers/attn/q  layers/attn/k  layers/attn/v  layers/mlp
             the default region, minus the exclude
calls        ops.linear(x, p["wq"])                      at layers/attn/q, in the region: mxfp8
             ops.linear(attn, p["wo"])                   at layers/attn/o, excluded: BF16
backend      xla for mxfp8, native for BF16              --ops names none (3.2)
program      layers/attn/q   a scaled dot on E4M3 blocks of 32 with E8M0 scales
             layers/attn/o   a BF16 GEMM
```

#### 2.3.1 The policy

The policy is what the dispatch asks about every call of an operator. It holds what `--ops` names
for each operator, as today, and with this design the recipe and the two lists of entries:

```python
# jax_titan/ops/registry.py, proposed and shortened
DEFAULT_REGION = ("attn", "mlp")            # under the scope `layers`


@dataclasses.dataclass(frozen=True)
class Policy:
  ...                                       # prefs and stages: the backends of --ops
  recipe: str | None = None                 # --quantization
  include: tuple[str, ...] = ()             # --quantization_include, as it reads in this stage
  exclude: tuple[str, ...] = ()             # --quantization_exclude, the same

  def quantizes(self, path: str) -> bool:
    """Whether a call of `linear` or `swiglu` at `path` takes the recipe: in the default
    region or covered by `include`, and not covered by `exclude`."""
    names = path.split("/")
    default = names[0] == "layers" and any(n in DEFAULT_REGION for n in names[1:])
    return (self.recipe is not None and (default or _covers(self.include, path))
            and not _covers(self.exclude, path))
```

`_covers(entries, path)` says whether one of the entries is the path or a prefix of it. Each stage
has a policy of its own, which `ops.for_stage` sets around the stage function as it does today,
and which keeps the entries that reach the stage:

| Entry | Policy of stage 0 | Policy of the other stages |
|---|---|---|
| `layers/attn/o` | `layers/attn/o` | `layers/attn/o` |
| `stage0/layers/attn/o` | `layers/attn/o` | dropped |
| `stage0` | every path | dropped |

The first name of an entry is a stage when it is `stage` and a number, as in `--ops`, and a model
gives no scope such a name. The recipe is the same in every stage, and the region can differ.

#### 2.3.2 The dispatch

Every operator goes through the dispatch, which picks its implementation. For `ops.linear` and
`ops.swiglu` it asks the policy with the path of the call:

```python
# jax_titan/ops/registry.py, proposed and simplified
def dispatch(op, *args):
  policy, path = current_policy(), current_scope()
  if op in ("linear", "swiglu") and policy.quantizes(path):
    impl = implementation(op, policy.recipe, args, path)   # the GEMM of "fp8", ...
  else:
    impl = implementation(op, None, args)                  # as without a recipe
  return impl(*args)
```

Every backend registers an implementation for each recipe it has, and the formats and scales are
in that implementation (3.1). The choice is made while the model is traced, so it is fixed in the
compiled program.

**A call outside a model** takes the recipe the same way, under a policy and a scope:

```python
# a call outside a model, proposed
with ops.policy(ops.Policy(recipe="mxfp8", include=("w",))), ops.scope("w"):
  y = ops.linear(x, w)                   # the GEMM of mxfp8
z = ops.linear(x, w)                     # BF16
```

`ops.conformance`, which compares one operator of a backend with plain JAX, calls the operators
this way, and takes the recipes to test beside the backends.

#### 2.3.3 The place of interception

JAX-Titan intercepts its own operators, and replaces no function of JAX. Qwix, the library that
quantizes MaxText's models, replaces functions of JAX such as `jax.lax.dot_general` while a Flax
model runs, and tells its calls apart by the path of the Flax module that makes them. A JAX-Titan
model has no Flax modules, and the path of the scopes takes the place of the module's path. The
place of interception differs, for three reasons:

- **A backend can run a GEMM on a kernel of its own.** The forward GEMM of `ops.linear` on `te`,
  `aiter`, `triton` or `flydsl` is one call of the library's kernel, which never reaches
  `jax.lax.dot_general`. So which backend and which recipe run a linear layer is decided before
  the backend is called, in the dispatch.
- **A function of JAX is called by more than linear layers.** `jax.lax.dot_general` also computes
  the two products of attention and the product inside a quantized GEMM.
- **A replaced `jax.lax.dot_general` sees `x @ w` once for each pair of shapes,** since
  `jax.numpy.matmul` is a jitted function whose trace JAX caches (5). The BF16 implementations of
  `ops.linear` and `ops.swiglu` are written with `@`. So of two linear layers of the same shapes,
  such as `layers/attn/q` and `layers/attn/o` of Llama, it would see the first alone.

### 2.4 The checks and the printout of a run

- **A stage that the run does not have is refused when the run starts:** `stage5` in a run of two
  stages.
- **An entry that covers no linear layer is an error, raised once the step is traced,** with the
  paths that the model has. A path exists only when the model is traced, so the check cannot come
  earlier. Such an entry is a mistyped path, or a scope that holds no call of the two operators:

  ```
  ValueError: --quantization_exclude=layers/atn covers no linear layer; the model has:
    layers/attn/k layers/attn/o layers/attn/q layers/attn/v layers/mlp
  ```

  `--quantization_include=head` for Llama is such an entry too: its output head is an `einsum`.
  An entry without a stage has to cover a linear layer in one stage at least. In a run of several
  stages the message gives the paths with their stages, as the `ops:` lines do.
- **A run in which no linear layer takes the recipe is an error.**
- **A run prints under `ops:` what every call ran on,** with its path
  ([scopes.md](scopes.md#32-the-ops-lines)) and, for a linear layer of the region, its backend and
  its recipe. For the command of 2.3:

  ```
  ops:
    rms_norm layers/attn -> native (XLA)
    linear layers/attn/q -> xla mxfp8 (XLA MXFP8 scaled dot (hipBLASLt or Triton))
    linear layers/attn/k -> xla mxfp8 (XLA MXFP8 scaled dot (hipBLASLt or Triton))
    linear layers/attn/v -> xla mxfp8 (XLA MXFP8 scaled dot (hipBLASLt or Triton))
    rope layers/attn -> native (XLA)
    attention layers/attn -> native (XLA)
    linear layers/attn/o -> native (XLA)
    rms_norm layers/mlp -> native (XLA)
    swiglu layers/mlp -> xla mxfp8 (XLA MXFP8 scaled dot (hipBLASLt or Triton))
    rms_norm head -> native (XLA)
  ```

  In a run of several stages a line has the stage in front of the path, as in
  `stage1/layers/attn/q`. The words in parentheses are the backend's description of its
  implementation: a scaled dot is JAX's product of two tensors with a scale for each block, and
  XLA picks hipBLASLt or Triton for it. Which kernel it picked for each GEMM is in the compiled
  program ([../metrics.md](../metrics.md#gemms-in-the-compiled-program)).
- **In a run with an evaluation step, the trainer traces that step right after the training
  step,** before any step runs. Today the evaluation step is traced later: at the first
  validation, or after the steps of `--synthetic_warmup`. The checks of this section and the error
  of 3.3 then cover both steps before any step runs.

## 3. Backends

Section 2 decides whether a linear layer is quantized. This section says who runs it: a backend,
the kernel library that quantizes the operands and runs the GEMM.

### 3.1 The registry

The dispatch has an operator and a recipe, and needs an implementation (2.3.2). The registry holds
them by backend and recipe, where one provider name holds both today. A backend is what the code
and [scopes.md](scopes.md#overview) call a provider, without the recipe in its name:

```python
# jax_titan/ops/__init__.py, proposed and simplified
register(Provider("te", te.bf16))                       # "te", as today
register(Provider("te", te.mxfp8, recipe="mxfp8"))      # "te_mxfp8" today
register(Provider("xla", xla.mxfp8, recipe="mxfp8"))    # "xla_mxfp8" today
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

`ops.swiglu` has the same implementations under a recipe. In BF16 `te` and `flydsl` have none, so
with `swiglu=te` a call of `ops.swiglu` outside the region runs on `native`.

- **A recipe has the same formats on every backend,** those of 1.1. Today's `te_mxfp8` casts G to
  E5M2, since it asks TE for E5M2 in the backward pass under both of its recipes; with this design
  `te` asks for E4M3 under `mxfp8`.
- **The results of two backends differ** in the last bits, and for `fp8` in the values that one
  scale covers: on `te` every device scales its share of X, W and G by itself (4.2).
- **A backend can need more of the sizes than the recipe:** `fp8` on `te` needs M, K and N to be
  multiples of 16.
- **`aiter` has a GEMM for `mxfp4` whose output is wrong** ([../pipelines.md](../pipelines.md),
  2026-11-06). This design does not register it.
- **What the MX recipes need on `xla`** is in
  [../mx_quantization.md](../mx_quantization.md#requirements), and which kernels XLA picked for
  them in [../quantization_vs_maxtext.md](../quantization_vs_maxtext.md#gemms).

### 3.2 Choice of a backend

`--ops` names the backends of an operator, in order, for a run or for one stage of it, as today.
Without it a quantized GEMM runs on `xla` and a BF16 one on `native`. A call of `ops.linear` with
`--quantization=mxfp8`:

| `--ops` | In the region, in MXFP8 | Outside it, in BF16 |
|---|---|---|
| not written | `xla` | `native` |
| `linear=te` | `te` | `te` |
| `linear=aiter:xla` | `xla`, since `aiter` has no `mxfp8` | `aiter` |
| `linear=native:te` | `te`, since `native` has no `mxfp8` | `native` |

The flag works operator by operator. Llama's MLP is `ops.swiglu`, so TE for all the linear layers
of its region is `--ops=linear=te,swiglu=te`.

The first backend that can run the call takes it:

```python
# jax_titan/ops/registry.py, proposed and simplified: what the dispatch of 2.3.2 calls
def implementation(op, recipe, args, path=""):
  for backend in order(op, recipe):            # of --ops, else xla; a BF16 call ends on native
    impl = registered(backend, recipe, op)
    if impl is not None and impl.supports(*args) is None:
      return impl
  raise ValueError(...)                        # a quantized call alone gets here: 3.3
```

Where `--ops` names backends for an operator, a quantized GEMM runs on those and on no other:
`linear=te` is TE or an error, and `linear=te:xla` lets `xla` take what TE cannot run. A BF16 call
still ends on `native`. So `linear=native` stops a run at the first linear layer of its region, and
a linear layer stays in BF16 by `--quantization_exclude`.

### 3.3 A linear layer the recipe cannot run on

The region can hold a linear layer that none of the backends of 3.2 can run under the recipe. The
run then stops with an error: a quantized call never falls back to BF16. Today such a call runs in
BF16, and the `ops:` lines and the metadata of a checkpoint are where it shows. Command A+ trained
on images, with 16 tiles in a step and `--quantization=mxfp8 --quantization_include=vision/layers`:

```
ValueError: --quantization=mxfp8 cannot run on vision/layers/mlp/in:
  xla: 16384 rows and a weight of [1152, 4304] are not all multiples of 32
Leave it in BF16 with --quantization_exclude=vision/layers/mlp/in.
```

The error comes while a step is traced, before the first step runs (2.4). It names the first such
linear layer. Here `vision/layers/mlp/out` is the next one, and
`--quantization_exclude=vision/layers/mlp` leaves the MLP of the vision tower in BF16.

The message gives the reason of every backend that was tried, and a reason can be other than a
size. A backend can have no implementation of the recipe, as `te` under `mxfp4`. A backend can
decline a layout, as `te` under `jax.vmap`, whose reason names `--per_device=shard_map` (4.3). The
advice to leave the linear layer in BF16 follows a reason of size alone.

### 3.4 The provider names of today

The six names of quantized providers go, with no alias, and a run that still writes one is refused
with the new form in its message. For Llama:

| Today | With this design |
|---|---|
| `--ops=linear=xla_fp8,swiglu=xla_fp8` | `--quantization=fp8` |
| `--ops=linear=xla_mxfp8,swiglu=xla_mxfp8` | `--quantization=mxfp8` |
| `--ops=linear=xla_mxfp4,swiglu=xla_mxfp4` | `--quantization=mxfp4` |
| `--ops=linear=te_fp8,swiglu=te_fp8` | `--quantization=fp8 --ops=linear=te,swiglu=te`, refused with FSDP (4.2) |
| `--ops=linear=te_mxfp8,swiglu=te_mxfp8` | `--quantization=mxfp8 --ops=linear=te,swiglu=te` |
| `--ops=linear=aiter_mxfp4,swiglu=aiter_mxfp4` | none: its output is wrong, and it is not registered (3.1) |
| `--ops=linear=xla_mxfp8`, without `swiglu` | `--quantization=mxfp8 --quantization_exclude=layers/mlp` |
| `--ops=linear=xla_fp8,swiglu=xla_fp8,stage1.linear=native,stage1.swiglu=native` | `--quantization=fp8 --quantization_exclude=stage1` |

- **A row of `xla` is the same program on both sides** (5).
- **A row of `te` differs in three ways.** Under `jax.vmap` TE declines the call, which runs in
  BF16 today and stops the run with this design (4.3). `fp8` with FSDP runs today and is refused
  (4.2). `mxfp8` casts G to E5M2 today and to E4M3 with this design (3.1).
- **For the other three models the left column takes every call of `ops.linear` and
  `ops.swiglu`,** and the default region does not (2.2). `--quantization_include` adds the rest.
- **The MLPerf logger** refuses a run whose MLLOG hyperparameters state BF16 for the linear layers
  while a name of `--ops` holds `fp8`, `mxfp` or `fp4`. With this design it checks `--quantization`
  instead.

## 4. Quantization and parallelism

Quantization adds no flag of parallelism. The region of a run does not depend on the degrees of DP,
FSDP and TP, and follows the cut into stages only where an entry names a stage (4.1). Whether the
layout of a run changes its numbers depends on the recipe. A change stays within the error of the
recipe, and the one layout where it would not, `fp8` on `te` with FSDP, is refused (4.2):

- **`fp8` without a pipeline:** on `xla` the number of GPUs changes nothing. On `te` every device
  scales its share of X, W and G by itself (4.2).
- **`fp8` with a pipeline:** X and G take a scale for each microbatch, or for each device's share
  of it (4.3).
- **`mxfp8` and `mxfp4`:** on `xla` nothing changes, since a block of 32 values is the same in
  every layout. On `te`, which has no `mxfp4`, the share of a device needs a multiple of 32
  values (4.2).

### 4.1 The region in every layout

A layout wraps the stage functions of a model in the transformations of its parallelism.
`ops.for_stage` is the innermost wrapper, the one that calls the model's own function, and it sets
the policy of the stage there. So the model's code runs inside every transformation, with its
scopes, and the dispatch asks the policy of the stage wherever a call is:

| Layout | Around the model's stage function, from the outside in |
|---|---|
| DP, FSDP, TP, and stages without a pipeline: one `jax.jit` program | `jax.jit`, `jax.value_and_grad`, the merge of frozen parameters, **`ops.for_stage`**, once for each stage |
| PP, gradients reduced in every microbatch | `mpmd.jit`, `jax.value_and_grad`, one `mpmd.call` for each microbatch, `mpmd.named_computation` of the stage, the merge of frozen parameters, **`ops.for_stage`** |
| PP, gradients reduced once per step, Llama's default | the same down to `mpmd.named_computation`, then `jax.vmap` over the copies of the parameters that the devices hold, or `jax.shard_map` with `--per_device=shard_map`, **`ops.for_stage`** |

- **A path does not depend on the layout.** A call has the same path under `jax.vmap`, under
  `jax.shard_map` and in a pipeline ([scopes.md](scopes.md#13-a-scope-while-a-model-is-traced)).
- **Nothing of quantization touches the parameters.** The tensor placement, the copies for the
  devices, the optimizer state and the checkpoint are those of a run without the flag.
- **The evaluation step calls the same wrapped stage functions,** so it takes the same region.
- **An entry that names a stage follows the cut.** `--quantization_exclude=stage1` leaves other
  decoder layers in BF16 under another `--stage_layers`, and is refused in a run of one stage
  (2.4). A pipeline has `--pipeline_parallel` stages where `--num_stages` is not written, so the
  degree of PP moves the cut too.

### 4.2 SPMD: DP, FSDP and TP

Without a pipeline a run is one `jax.jit` program, and every device holds a slice of a sharded
tensor: the SPMD form. A scale comes from the largest magnitude of the values it covers, the amax,
so the question is whether those values are on one device:

| Recipe | One scale covers | On `xla` | On `te` |
|---|---|---|---|
| `fp8` | a whole tensor | the amax is reduced across the devices by a maximum | not reduced: each device scales its share by itself |
| `mxfp8`, `mxfp4` | a block of 32 values | the blocks are those of the whole tensor | for `mxfp8`, the blocks are those of each device's share, which needs a multiple of 32 values along the contracted dimension |

Both are automatic, and the user sets nothing:

- **On `xla`** the compiler adds the reduction, since the program is written over the whole tensor.
- **On `te`** every device casts its share of a tensor by itself, as TE designs it, since JAX-Titan
  names no axis to TE. With `fp8` a share is decoded on the device that cast it, with the scale it
  was cast with.

Two cases need more:

- **`fp8` on `te` is wrong with FSDP, and refused:** `--quantization=fp8 on te is wrong with FSDP`.
  With FSDP a GEMM gathers a weight that the devices hold in shares. TE gathers the values that
  every device cast with a scale of its own, and decodes them all with one of these scales. The
  refusal comes when the run starts, wherever FSDP shards the parameters over more than one
  device and `--ops` names `te` for `ops.linear` or `ops.swiglu`: without a flag of parallelism,
  with `--tensor_parallel` alone, and in a pipeline without `--data_parallel`, where the
  evaluation step computes on the sharded parameters even when the training step gathers them
  first (4.3). `mxfp8` has no scale of a whole tensor, and is not refused. A run that is refused
  takes `mxfp8`, takes `xla`, or names `--data_parallel` over its devices.
- **`mxfp8` on `te` needs the check of 3.3 on a device's share.** Under `jax.jit` a backend sees
  the sizes of the whole tensor: `layers/mod` of Ideogram 4 with 32 samples over 8 devices has
  32 rows there and 4 on each device. With this design `te` divides each of M, K and N by the
  devices that share it.

**TP with DP needs nothing more.** TP never gathers a weight that it shards, so on both backends
every shard is decoded with the scale it was cast with. `--tensor_parallel` alone leaves FSDP over
the other devices, where `fp8` on `te` is refused as above.

### 4.3 MPMD: PP

A pipeline runs the stages on their device meshes: the MPMD form. A stage sees one microbatch at a
time, so every microbatch takes a scale of its own. For `fp8` on `xla`:

| | Without a pipeline | With a pipeline |
|---|---|---|
| X and G | one scale for the batch of a step | one scale for each microbatch, or for each device's share of it with `--reduce_grads=step`, Llama's default |
| W | one scale | the same, since a weight does not change within a step |

This is automatic, and the result is right: a microbatch is cast and decoded with its own scale. It
differs from a run without a pipeline within the error of the recipe. The MX recipes do not change,
since their blocks lie inside a microbatch. What they need of the rows (1.2) then holds for a
microbatch, or for a device's share of it with `--reduce_grads=step`.

Other frameworks do the same. Megatron-Core, with Transformer Engine or Primus-Turbo, and TorchTitan
take a scale of X and G for each microbatch on each device, and none computes one for the batch.

- **With `--reduce_grads=step` every device of the data axis runs the stage function on a copy of
  the parameters** and on its share of the microbatch, under `jax.vmap` or under `jax.shard_map`.
  So the amax of X and G is not reduced along the data axis. With TP inside, a copy stays sharded
  along the tensor axis, and on `xla` the amax is reduced along that axis as in 4.2. With
  `--reduce_grads=microbatch` the amax is reduced across all the devices of a stage.
- **The evaluation step sees whole microbatches** in a run with `--reduce_grads=step` too, so on
  `xla` X takes there one scale for each microbatch.
- **`te` needs `--per_device=shard_map` with `--reduce_grads=step`.** The default is `jax.vmap`,
  under which TE's GEMMs have no working batching rule, and the run stops (3.3).
- **With TP inside a pipeline, `--per_device=shard_map` fails for `te` and for the MX recipes on
  `xla`.** The `jax.shard_map` is then manual along the data axis alone, and a kernel that brings a
  partitioning rule of its own cannot be partitioned inside it: the GEMMs of `te`, and the scaled
  dot of the MX recipes on `xla`, whose step stops when it is compiled (5). A run on `te` then has
  to set `--reduce_grads=microbatch`, and a run of an MX recipe on `xla` sets it or keeps
  `jax.vmap`.
- **A region can differ from stage to stage,** with the entries of 2.1 that name a stage.
  `--num_stages` is a multiple of `--pipeline_parallel`, since the stages are what the device
  meshes run: the cut into 3 stages of 2.1 runs without a pipeline, or on 3 device meshes.

## 5. Evidence

**The mechanism of 2.3 was built as a prototype** on a copy of main that has the scopes of
[scopes.md](scopes.md) in the four models: the recipe and the entries in the policy, the default
region, the dispatch that asks the policy with the path of a call, and the check of an entry that
covers no linear layer, about 80 lines of `jax_titan/ops/registry.py` and the three flags of the
trainer. The prototype is less than the design in three ways:

- **It takes the GEMM of a recipe from the provider names of today,** where the design registers
  it by backend and recipe (3.1), and its `ops:` lines print those names.
- **Of the refusals it has those of 2.4 and 3.3 alone,** and it finds a stage that the run does
  not have only once the step is traced. Its error of 3.3 gives the reasons as a list, without the
  advice to leave the linear layer in BF16, and leaves out a backend that has no implementation of
  the recipe. It has no refusal of its own for a region flag without `--quantization` (2.1),
  another `--dtype` (1.3), a provider name of today (3.4), `fp8` on `te` with FSDP (4.2) or an
  adapter model (6).
- **It changes nothing of `te`, of `ops.conformance` or of the MLPerf logger** (3.1 and 4.2,
  2.3.2, 3.4), and it does not trace the evaluation step before the first step (2.4).

A pair of runs lowers the training step at small sizes for 8 CPU devices, or for one, once on main
with a provider name and once on the prototype with `--quantization`, and compares the text of the
two programs. 75 pairs gave a program, and in each the text is the same, but for a number by which
a program names a Python callback, which differs between two processes:

- **Llama, 58 pairs:** BF16 and the three recipes on one device, with DP, with FSDP, with TP and DP
  or FSDP, as two stages in one program, and in a pipeline with DP, FSDP or TP inside: gradients
  reduced per step under `jax.vmap`, per step under `jax.shard_map` with DP or TP inside, per
  microbatch, and on a circular schedule over 4 stages. For a recipe main runs with
  `--ops=linear=xla_<recipe>,swiglu=xla_<recipe>`, and for BF16 without `--ops`.
- **The region of Llama, 6 pairs:** the MLP left out with `layers/mlp`, against
  `--ops=linear=xla_mxfp8` alone; one stage of two left out, in one program and in a pipeline,
  and two stages of three, against the providers of the recipe with
  `stageN.linear=native,stageN.swiglu=native` added; the attention or the MLP of one stage left
  out with `stage1/layers/attn` or `stage0/layers/mlp`, against `stage1.linear=native` or
  `stage0.swiglu=native` added.
- **The other models, 11 pairs:** Command A+ with and without images, Ideogram 4 and FLUX.1, in
  BF16 and, under `fp8`, with an include of every linear layer outside the default region, against
  `--ops=linear=xla_fp8,swiglu=xla_fp8`; Ideogram 4 and Command A+ also in a pipeline. The last
  pair is Ideogram 4 under `mxfp8` with its default region, against
  `--ops=linear=xla_mxfp8,swiglu=xla_mxfp8`: main runs the linear layers of the embedding, the
  modulation and the head in BF16 there, since the provider declines their sizes, and the default
  region leaves the same ones out.

Two more pairs gave no program on either side: an MX recipe with TP inside a pipeline under
`--per_device=shard_map` stops when the step is compiled, in the partitioning rule of JAX's scaled
dot (4.3).

The prototype alone showed what no command of main says:

- **The default region of each model** is that of 2.2, read in the `ops:` lines of a run with
  `--quantization=fp8`.
- **Linear layers are left out or added by a path or a prefix:** `layers/attn/o` of Llama, the
  MLP of FLUX.1's single blocks, the attention of Command A+'s vision tower.
- **The refusals:** an entry that covers no linear layer stops the run once the step is traced,
  with the message of 2.4: a mistyped path, `head` for Llama, and a stage that the run does not
  have. So does a region with no linear layer. Ideogram 4 with
  `--quantization=mxfp8 --quantization_include=layers/mod` stops at `layers/mod`, whose GEMM has 16
  rows (3.3).

The pairs show that the programs are equal. They show nothing of `te`, of the evaluation step or
of a GPU. What a path is in every layout and in the evaluation step is in
[scopes.md](scopes.md#4-evidence).

**The third reason of 2.3.3 was measured** with Qwix's interception on the JAX of the tree
(0.12.1.dev): of three GEMMs written with `@`, two of them with the same shapes, a replaced
`jax.lax.dot_general` saw two in a first trace and none in a second. It saw all three where they
were written as calls of `jax.lax.dot_general`.

**Measured on GPUs,** on main, with the provider names of today and Llama 3.1 8B. By the first
group of pairs, the rows of `xla` hold for `--quantization=<recipe>`:

| Layout | Backend | Recipes | Where |
|---|---|---|---|
| one MI350X, and FSDP over 8 MI350X | `xla` | `fp8`, `mxfp8`, `mxfp4`: throughput, the loss over 500 steps, the kernels of the GEMMs | [../quantization_vs_maxtext.md](../quantization_vs_maxtext.md), [../pipelines.md](../pipelines.md#quantized-gemms-compiled-by-xla-2026-11-11-8x-mi350x) |
| PP 2 with DP 4 on 8 MI355X, `--per_device=shard_map` | `te` | `fp8`, and `mxfp8` with G in E5M2: throughput | [../pipelines.md](../pipelines.md#operator-providers-2026-11-06-and-2026-11-07-8x-mi355x) |
| one GEMM in `ops.conformance` on MI355X: one device, X sharded over 4, `jax.shard_map`, a pipeline of 2 stages | `te` | `fp8`, and `mxfp8` with G in E5M2: the error against plain JAX | the same section |

## 6. Limits

Not in this design:

- **Delayed scaling.** Every recipe takes its scales from the step that casts. A recipe that keeps
  them from earlier steps needs a state for each GEMM, and this design has none.
- **A GEMM outside `ops.linear` and `ops.swiglu`.** A recipe reaches a linear layer through these
  two operators and in no other way: not the output head of Llama and not the routed experts of
  Command A+, which are `einsum`s, and not the two products of attention.
- **Adapter models.** An adapter model takes no recipe, and `--quantization` with one is refused.
  Its linear layers are in the code of its own repository, call no operator of JAX-Titan and have
  no scopes.
- **A call whose path is not its place in the model.** A region is as exact as the paths of the
  calls. A function that JAX traces once keeps the path of its first use, and with it the region
  and the backend of the stage that traced it first: an entry or an `--ops` of another stage does
  not reach its later uses. A call inside a rule of a `jax.custom_vjp` function can have a shorter
  path or none ([scopes.md](scopes.md#13-a-scope-while-a-model-is-traced)). Nothing in a run
  reports either case, and neither occurs in the four models.
- **One block of a stack.** A path names the linear layer of every block that a scan runs (2.1).
- **User-defined recipes, and more than one recipe in a run.**

Not yet run on GPUs:

- **Anything of this design,** the prototype included.
- **On `xla`:** DP, TP, stages without a pipeline, and a pipeline.
- **On `te`, as a training run:** one GPU, DP, FSDP with `mxfp8`, TP, a pipeline with gradients
  reduced in every microbatch, and `mxfp8` with G in E4M3. The refusal of `fp8` with FSDP (4.2)
  rests on one measurement outside this tree, with `ops.conformance` on 4 MI350X in a mode that
  main does not have, a weight sharded along K and along N; it is to be repeated with the
  implementation.
- **Command A+, Ideogram 4 and FLUX.1** under any recipe.
