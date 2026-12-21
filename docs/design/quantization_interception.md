# RFC: quantization by interception

How a training run computes the GEMMs of its linear layers in 8 or 4 bits with no change to its
model: the formats and scales that a recipe fixes, the linear layers it applies to, and the kernel
library that runs them. A JAX-Titan model computes its linear layers with the operators
`ops.linear` and `ops.swiglu`, with two exceptions (6). JAX-Titan intercepts the calls of these two
operators and decides, for each one, whether its GEMM is quantized. This is a proposal that the
tree does not implement, and 5 says what a prototype of it has shown.

## Contents

- [Open questions](#open-questions)
- [Overview](#overview)
- [1. Recipes](#1-recipes)
  - [1.1 The flag](#11-the-flag)
  - [1.2 The three GEMMs of a recipe](#12-the-three-gemms-of-a-recipe)
  - [1.3 BF16 for everything else](#13-bf16-for-everything-else)
- [2. The region](#2-the-region)
  - [2.1 The names and the flags](#21-the-names-and-the-flags)
  - [2.2 The default region](#22-the-default-region)
  - [2.3 From the flags to the program](#23-from-the-flags-to-the-program)
    - [2.3.1 The box](#231-the-box)
    - [2.3.2 The way through a model](#232-the-way-through-a-model)
    - [2.3.3 The dispatch](#233-the-dispatch)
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

## Open questions

The proposal takes a position on each of these, and each can change without the rest:

- **The default region is a rule** (2.2): every parameter that a model stacks over its layers and
  that is a matrix for each layer. The rule takes three kinds of linear layer that a run may have
  to leave out: the modulation linear layers of Ideogram 4 and FLUX.1, which the MX recipes run
  only with a multiple of 32 samples in a GEMM; the MLP of Command A+'s vision tower, which they
  cannot run; and the router of Command A+, whose choice of experts a recipe can change. The
  alternative is a list of paths in each model.
- **A linear layer is named by the path of its weight** (2.1), such as `layers/wq`, the form that
  `--show_placement` prints. The alternative is a name that a model gives where it calls the
  operator, which is a change to every model.
- **JAX-Titan intercepts its own operators,** and replaces no function of JAX (2.3.3). A GEMM that
  a model computes without the two operators is out of reach (6). The alternative, which Qwix
  takes for Flax models, replaces `jax.lax.dot_general` while the model is traced.

## Overview

A run that quantizes says three things, each with flags of its own:

- The **recipe** says what the numbers of a quantized GEMM are.
- The **region** says which linear layers of the model take the recipe.
- The **backend** says which kernel library quantizes and runs them.

The table below gives who says each, and with which flag.

<p align="center">
  <img src="../images/quantization_interception.png" width="760" alt="Overview of the design. The JAX-Titan trainer takes a model's name and the flags of quantization. Quantization is what a run says, each with flags of its own: the recipe, which is the numbers; the region, which is the linear layers; and the backend, which is the library. The model is unchanged: its linear layers call the operators, as without quantization. The operators run, for every linear layer, a quantized GEMM or the BF16 one. The step is one program of JAX JIT or Shardy MPMD, which XLA, Transformer Engine and AITER run on ROCm.">
</p>

| | What it says | Who says it | Flag |
|---|---|---|---|
| **Recipe** | the format each operand of a GEMM is cast to, and the scale it is divided by first | the user | `--quantization` (1) |
| **Region** | the linear layers of the model that the recipe applies to | a rule by default, the user by path | `--quantization_include`, `--quantization_exclude` (2) |
| **Backend** | the kernel library that quantizes the operands and runs the GEMM | the user; `xla` by default for a quantized GEMM | `--ops` (3) |

A linear layer is a layer with a weight of its own, a matrix that it multiplies its input by, such
as the query projection of attention or the output head. It is one GEMM in the forward pass and
three in training (1.2). Without `--quantization` a run computes in BF16.

**A model says nothing about quantization.** It calls the operators as it does today, here in
Llama's decoder layer:

```python
# jax_titan/models/llama.py, two of its lines
  q = ops.linear(x, p["wq"]).reshape(b, s, cfg.num_query_heads, cfg.head_dim)
  return h + ops.swiglu(x, p["w_gate"], p["w_up"], p["w_down"])
```

**Today** the recipe and the backend are one provider name of `--ops`, as in
`--ops=linear=xla_fp8,swiglu=xla_fp8` (3.4). Every call of an operator takes it, in a run or in one
stage of it, so a run cannot treat two linear layers of one operator and one stage differently. A
call that the provider declines runs in BF16 without an error (3.3).

## 1. Recipes

A linear layer computes `Y = XW` from an activation X [M, K] and a weight W [K, N]. With G the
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

A linear layer is named by the path of its weight: the keys that lead to the weight in the
parameters of a stage, joined by `/`. A stage is a part that a model is cut into, with consecutive
layers: `--num_stages` and `--stage_layers` set the cut, and a model that is not cut is one stage.
`--show_placement` prints the path of every parameter, so it lists what a run can name. For Llama
3.1 8B with FSDP over 8 devices it prints these lines:

```
stage 0 on mesh:
  embed             [128256, 4096]         float32  P('data',)
  final_norm        [4096]                 float32  P('data',)
  layers/attn_norm  [32, 4096]             float32  P(None, 'data')
  layers/mlp_norm   [32, 4096]             float32  P(None, 'data')
  layers/w_down     [32, 14336, 4096]      float32  P(None, 'data')
  layers/w_gate     [32, 4096, 14336]      float32  P(None, 'data')
  layers/w_up       [32, 4096, 14336]      float32  P(None, 'data')
  layers/wk         [32, 4096, 1024]       float32  P(None, 'data')
  layers/wo         [32, 4096, 4096]       float32  P(None, 'data')
  layers/wq         [32, 4096, 4096]       float32  P(None, 'data')
  layers/wv         [32, 4096, 1024]       float32  P(None, 'data')
  lm_head           [4096, 128256]         float32  P('data',)
```

Seven of these are the weights of the linear layers that Llama computes with `ops.linear` and
`ops.swiglu`:

| Path | Linear layer |
|---|---|
| `layers/wq`, `layers/wk`, `layers/wv` | the query, key and value projections of attention |
| `layers/wo` | the output projection of attention |
| `layers/w_gate`, `layers/w_up`, `layers/w_down` | the three of the MLP, which `ops.swiglu` computes in one call |

`lm_head` is the weight of the output head, which Llama computes with an `einsum` (6).

Both flags take paths:

| Flag | Default | What it sets | Megatron-Core | MaxText |
|---|---|---|---|---|
| `--quantization_include=PATHS` | none | linear layers added to the default region, such as the output head of Command A+ | `fp8_output_proj`, an MXFP8 output head | `quantize_logits_proj`, with `fp8_full` |
| `--quantization_exclude=PATHS` | none | linear layers taken out of the region, which compute in BF16 | a rule for a module with no recipe; `first_last_layers_bf16` | `unquantized_modules`; `quantize_router_proj`, in its Qwix recipes |

An entry is a path, a prefix of paths or a stage:

- **`layers/wo`** is the weight of that path, in every stage.
- **`layers`** is every weight whose path begins with `layers/`.
- **`stage0`** is every weight of stage 0, and **`stage0/layers/wo`** that one in stage 0 alone.

An entry covers the parameters that are a matrix, or a matrix for each layer where a model stacks
them over its layers, and no others. So `layers` and `stage0` pass over the scales of the norms, a
prefix passes over the biases beside its weights, and no entry covers the routed experts of
Command A+, which are a matrix for each expert of each layer. A matrix that is no weight of a
linear layer is covered too, such as an embedding that a model looks its tokens up in, and 2.4
says what a run does with it.

The region of a stage is the default region, plus what `--quantization_include` covers, minus what
`--quantization_exclude` covers. Each flag takes its entries separated by commas, and there are no
wildcards. Either flag without `--quantization` is refused.

After `python -m jax_titan.trainer.train --model=llama3.1-8b`:

```
--quantization=mxfp8                                    Llama's default region (2.2)
--quantization=mxfp8 --quantization_exclude=layers/wo   the output projection of attention stays BF16
--quantization=mxfp8 --quantization_exclude=layers/w_gate,layers/w_up,layers/w_down
                                                        the projections of attention alone
--quantization=mxfp4 --num_stages=3 --stage_layers=2,22,8 --quantization_exclude=stage0,stage2
                                                        the first 2 and the last 8 decoder layers stay BF16
```

- **A path names the weight of every layer of a stage,** since a model stacks the weights of its
  layers in one parameter: `layers/wq` is the query projection of all 32 decoder layers. To treat
  some decoder layers differently, a run cuts the model into stages and names a stage, as in the
  last line. A checkpoint is tied to the cut, so a run resumes with the same one. Two models
  cannot be cut, so a run of them cannot do this: FLUX.1, and Command A+ unless `--freeze=embed`
  freezes its embedding.
- **The three weights of `ops.swiglu` are in the region together or not at all.** A run whose
  entries take one of them out and leave another in stops (2.4).

### 2.2 The default region

With neither flag, the region is every weight that a model stacks over its layers: a parameter
whose first logical axis is `layers` and that is a matrix for each layer. A model names the
logical axes of its parameters already, for their placement on the devices
([../adding_a_model.md](../adding_a_model.md)), and writes nothing for quantization. MaxText's
newer models (`m3`) choose their default the same way, by structure: every projection under the
decoder stack.

What the rule gives for each JAX-Titan model, and what is outside it:

| Model | In the default region | Outside it, added with `--quantization_include` | No recipe reaches |
|---|---|---|---|
| Llama | under `layers/`: `wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down` | | the output head `lm_head`, an `einsum` |
| Command A+ | under `layers/`: `wq`, `wk`, `wv`, `wo`, the router `w_router`, and the shared MLP `shared_gate`, `shared_up`, `shared_down`; trained on images (`--image_tiles`), under `vision/layers/`: `wq`, `wk`, `wv`, `wo`, `w1`, `w2` | `embed`, whose transpose is the weight of the output head; trained on images, `vision/w_patch` and `projector` | the routed experts `layers/w_gate`, `layers/w_up`, `layers/w_down`, three `einsum`s |
| Ideogram 4 | under `layers/`: `wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down`, and the modulation `w_mod` | `w_in`, `w_text`, `w_time_in`, `w_time_out`, `w_cond`, `w_final_mod`, `w_out` | the text encoder and the autoencoder, which a training step does not run |
| FLUX.1 | under `double/img/` and `double/txt/`: `wq`, `wk`, `wv`, `wo`, `mlp_w1`, `mlp_w2`, and the modulation `mod_w`; under `single/`: `wq`, `wk`, `wv`, `mlp_w`, `out_w`, `mod_w` | the embedders (`timestep_embedder`, `text_embedder`, `x_embedder`, `context_embedder`, and `guidance_embedder` in FLUX.1 dev), `norm_out`, `proj_out` | |

The rule takes three kinds of linear layer that a run may have to leave out:

- **A modulation linear layer has one row for each sample of its GEMM:** `layers/w_mod` of
  Ideogram 4, and `mod_w` of FLUX.1. The samples are those of a step, or of a microbatch in a
  pipeline (4.3). The MX recipes need a multiple of 32 rows (1.2) and `fp8` on `te` one of 16, so
  with 8 samples in a step the run stops and names the linear layer (3.3).
- **The router of Command A+ picks the experts of every token** from the output of its GEMM, so a
  quantized router can pick other experts.
- **The MLP of Command A+'s vision tower has 4,304 columns,** which is no multiple of 32:
  `vision/layers/w1` and `vision/layers/w2`.

### 2.3 From the flags to the program

For every call of `ops.linear` and `ops.swiglu` JAX-Titan decides, while it traces the model,
whether the call takes the recipe or computes in BF16. Three parts make that decision, and the
model is none of them:

| Who | Does what | Code |
|---|---|---|
| **The policy** | decides for each path whether the recipe applies | `Policy.quantizes` |
| **The trainer** | boxes the weights of the region with their paths, in the parameters it hands to a stage function of the model (2.3.1) | `ops.for_stage`, which wraps every stage function today |
| **The dispatch** | runs a call whose weight arrives boxed on the recipe's GEMM, and any other call on the BF16 one (2.3.3, 3.2) | `registry.dispatch` |

One command, down to the program:

```
flags        --model=llama3.1-8b --quantization=mxfp8 --quantization_exclude=layers/wo
region       layers/wq  layers/wk  layers/wv  layers/w_gate  layers/w_up  layers/w_down
             the default region, minus the exclude
the trainer  boxes these six weights in the parameters of the stage
the model    casts and scans its parameters and calls the operators, as without the flags (2.3.2)
calls        ops.linear(x, p["wq"])                      the weight arrives boxed, as layers/wq: mxfp8
             ops.linear(attn, p["wo"])                   the weight arrives as an array: BF16
backend      xla for mxfp8, native for BF16              --ops names none (3.2)
program      layers/wq   a scaled dot on E4M3 blocks of 32 with E8M0 scales, on the kernel XLA picks
             layers/wo   a BF16 GEMM
```

#### 2.3.1 The box

A box holds a weight and its path. It is a pytree node whose one child is the array, so the tree
functions of JAX work on the array and keep the path. Where a model uses a boxed weight as an
array, the members of the box answer:

```python
# jax_titan/ops/box.py, proposed
class Box:                          # a pytree node: `array` is its one child, `path` is static
  array: jax.Array                  # the weight
  path: str                         # "layers/wq"

  def astype(self, dtype): ...      # a box of the cast array, with the same path
  T = ...                           # a box of the transposed array, with the same path
  shape = ...                       # the shape of the array
  def __getitem__(self, key): ...   # the indexed array, with no path
  def __jax_array__(self): ...      # the array, for jax.numpy and for an expression with an array
```

`ops.for_stage` wraps every stage function of a model today, to trace it under the policy of its
stage. With a recipe it also boxes the weights of the region:

```python
# jax_titan/ops/registry.py, proposed and simplified
def for_stage(fn, stage, logical_axes):
  policy = current_policy().for_stage(stage)

  def wrapped(params, *inputs):
    params = box(params, policy.quantizes, logical_axes)   # the weights of the region, each in a box
    with scoped(policy):
      return fn(params, *inputs)                            # the model's own stage function

  return wrapped
```

The policy holds the backends to try for each operator, as today, and with this design the recipe
and the two lists of entries. `policy.quantizes(path, stacked)` says whether the recipe takes a
weight: in the default region, which is what `stacked` says, or covered by an include, and covered
by no exclude. `box` leaves every parameter that an entry cannot cover as it is (2.1). Each stage
has a policy of its own, which keeps the entries that reach it:

| Entry | Policy of stage 0 | Policy of the other stages |
|---|---|---|
| `layers/wo` | `layers/wo` | `layers/wo` |
| `stage0/layers/wo` | `layers/wo` | dropped |
| `stage0` | every path | dropped |

The first key of an entry is a stage when it is `stage` and a number, as in `--ops`, and no
parameter of a JAX-Titan model has such a key.

#### 2.3.2 The way through a model

A box goes through a model's own code to the operator. Llama casts the parameters of its decoder
layers to BF16, scans them and calls the operators, and none of these lines changes:

```python
# jax_titan/models/llama.py
def _run_layers(
    cfg: LlamaConfig, layers: dict, h: jax.Array, remat: bool, compute_dtype
):
  def body(carry, p):
    return _decoder_layer(cfg, carry, p), None

  if remat:
    body = jax.checkpoint(body, policy=jax.checkpoint_policies.nothing_saveable)
  # Casting inside the rematerialized body instead costs a second cast in
  # the backward pass: on MI355X, 2-3% slower and 5-10 GiB more per GPU.
  layers = jax.tree.map(lambda w: w.astype(compute_dtype), layers)
  h, _ = jax.lax.scan(body, h, layers)
  return h
```

- **`jax.tree.map`** casts the array in a box and returns a box of the same path.
- **`jax.lax.scan`** hands the body one decoder layer of every array, so `p["wq"]` is a box of that
  path around the weight of one decoder layer.
- **`jax.checkpoint`** takes and returns the same tree.
- **`ops.linear(x, p["wq"])`** receives the box.

These are the uses of a matrix as an array in the four models, and what a box gives for each:

| Use | Where | A box gives |
|---|---|---|
| `w.astype(dtype)` | the output heads of Llama and Command A+, the projector of Command A+, the first and the last linear layers of Ideogram 4 | a box of the cast array |
| `w.T` | the output head of Command A+, whose weight is the transposed embedding | a box of the transposed array |
| `w.shape` | the time embedding of Ideogram 4 | the shape |
| `w[ids]` | the embeddings that a model looks up: `embed` of Llama and Command A+, `image_embed` of Ideogram 4 | the array, with no path |
| `x + w` | `vision/positions` of Command A+ | the array, with no path |
| `jnp.einsum(..., w)` | the output head of Llama | the array, with no path |

None of these matrices is in the default region, whose weights go from the scan to their operator
as in Llama. So each of these uses meets a box only where an entry covers the matrix. In the first
three the box keeps the path up to the operator. In the last three the model computes with the
array, as without a box: an embedding under `embed` or `stage0`, the positions under `vision`, the
output head of Llama under `lm_head`. 2.4 says what the run reports for them.

#### 2.3.3 The dispatch

Every operator goes through the dispatch, which picks its implementation. For `ops.linear` and
`ops.swiglu`, a weight that arrives in a box is a linear layer of the region, and any other is not:

```python
# jax_titan/ops/registry.py, proposed and simplified
def dispatch(op, *args):
  paths = [a.path for a in args if isinstance(a, Box)]
  args = [a.array if isinstance(a, Box) else a for a in args]
  if op in ("linear", "swiglu") and paths:
    if len(paths) != len(args) - 1:                            # ops.swiglu with some weights boxed
      raise ValueError(...)                                    # 2.4
    impl = implementation(op, current_policy().recipe, args, paths)   # the GEMM of "fp8", ...
  else:
    impl = implementation(op, None, args)                      # as without a recipe
  return impl(*args)
```

Every backend registers an implementation for each recipe it has, and the formats and scales are
in that implementation (3.1). The choice is made while the model is traced, so it is fixed in the
compiled program.

**A call outside a stage function** has no box unless its caller makes one:

```python
# a call outside a stage function, proposed
with ops.policy(ops.Policy(recipe="mxfp8")):
  y = ops.linear(x, ops.Box(w, "w"))     # the GEMM of mxfp8
  z = ops.linear(x, w)                   # BF16
```

`ops.conformance`, which compares one operator of a backend with plain JAX, calls the operators
this way, and takes the recipes to test beside the backends.

JAX-Titan intercepts its own operators, and replaces no function of JAX:

- **A model computes its linear layers with the operators already,** all but two (6). This is the
  rule for a JAX-Titan model: operators come from `jax_titan.ops`, never from a kernel library.
- **A function of JAX is called by more than linear layers.** `jax.lax.dot_general` also computes
  the two products of attention and the product inside a quantized GEMM. Qwix tells its calls
  apart by the path of the Flax module that makes them, and a JAX-Titan model is functions over
  dictionaries, with no modules.
- **A replaced `jax.lax.dot_general` sees `x @ w` once for each pair of shapes,** since
  `jax.numpy.matmul` is a jitted function whose trace JAX caches. Two linear layers of the same
  shapes, such as Llama's `layers/wq` and `layers/wo`, could not differ.

### 2.4 The checks and the printout of a run

- **An entry that covers nothing is refused when the run starts,** with the paths that the model
  has. Such an entry is a path that no parameter has, the path of a norm or of a bias, or a stage
  that the run does not have.
- **A call of `ops.swiglu` with some of its three weights in the region and some outside** is an
  error, raised while the model is traced, with the paths of those in the region.
- **An entry of `--quantization_include` is an error when nothing that it covers reaches
  `ops.linear` or `ops.swiglu`,** which is known once the step is traced: the model computes with
  it outside the two operators (6). `--quantization_include=lm_head` for Llama is such an entry.
- **A run in which no linear layer takes the recipe is an error.**
- **A run prints under `ops:` what every linear layer of the region ran on,** with its path. For
  the command of 2.3:

  ```
  ops:
    rms_norm -> native (XLA)
    linear layers/wq -> xla mxfp8 (XLA MXFP8 scaled dot (hipBLASLt or Triton))
    linear layers/wk -> xla mxfp8 (XLA MXFP8 scaled dot (hipBLASLt or Triton))
    linear layers/wv -> xla mxfp8 (XLA MXFP8 scaled dot (hipBLASLt or Triton))
    rope -> native (XLA)
    attention -> native (XLA)
    linear -> native (XLA)
    swiglu layers/w_gate layers/w_up layers/w_down -> xla mxfp8 (XLA MXFP8 scaled dot (hipBLASLt or Triton))
  ```

  A call outside the region prints without a path, as today: here the output projection of
  attention. In a run of several stages a path begins with its stage, as in `stage1/layers/wq`.
  Which kernel XLA picked for each GEMM is in the compiled program
  ([../metrics.md](../metrics.md#gemms-in-the-compiled-program)).
- **A boxed matrix that no call of `ops.linear` or `ops.swiglu` receives is listed** under these
  lines, and computes as without the flag. The default region of the four models has none. An
  entry can cover one: `vision` covers the positions that Command A+ adds to its patches, and
  `embed` covers the copy of the embedding that the first stage of a Command A+ pipeline looks its
  tokens up in.
- **The trainer traces the evaluation step before the first step,** right after the training
  step, in a run that has one. Today it traces it after steps have run: at the first validation,
  or after the steps of `--synthetic_warmup`. The checks of this section and the error of 3.3 then
  cover both steps before any step runs.

## 3. Backends

Section 2 decides whether a linear layer is quantized. This section says who runs it: a backend,
the kernel library that quantizes the operands and runs the GEMM.

### 3.1 The registry

The dispatch has an operator and a recipe, and needs an implementation (2.3.3). The registry holds
them by backend and recipe, where one provider name holds both today:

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

The flag works operator by operator. Llama's MLP is `ops.swiglu`, so TE for all the linear layers
of its region is `--ops=linear=te,swiglu=te`.

The first backend that can run the call takes it:

```python
# jax_titan/ops/registry.py, proposed and simplified: what the dispatch of 2.3.3 calls
def implementation(op, recipe, args, paths=()):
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

The policy may say yes to a linear layer that no backend of the order can run under the recipe. The
run then stops with an error: a quantized call never falls back to BF16. Today such a call runs in
BF16, and the `ops:` lines and the metadata of a checkpoint are where it shows. Command A+ trained
on images, with `--quantization=mxfp8`:

```
ValueError: --quantization=mxfp8 cannot run on vision/layers/w1:
  xla: 16384 rows and a weight of [1152, 4304] are not all multiples of 32
Leave it in BF16 with --quantization_exclude=vision/layers/w1.
```

The error comes while a step is traced, before the first step runs (2.4). It names the first such
linear layer. Here `vision/layers/w2` is the next one, and `--quantization_exclude=vision` leaves
the whole vision tower in BF16.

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
| `--ops=linear=xla_mxfp8`, without `swiglu` | `--quantization=mxfp8 --quantization_exclude=layers/w_gate,layers/w_up,layers/w_down` |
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
  every layout. On `te`, which has `mxfp8` alone, the share of a device needs a multiple of 32
  values (4.2).

### 4.1 The region in every layout

A layout wraps the stage functions of a model in the transformations of its parallelism.
`ops.for_stage` is the innermost wrapper, the one that calls the model's own function. So a box is
made inside every transformation, and is gone when the stage function returns:

| Layout | Around the model's stage function, from the outside in |
|---|---|
| DP, FSDP, TP, and stages without a pipeline: one `jax.jit` program | `jax.jit`, `jax.value_and_grad`, the merge of frozen parameters, **`ops.for_stage`**, once for each stage |
| PP, gradients reduced in every microbatch | `mpmd.jit`, `jax.value_and_grad`, one `mpmd.call` for each microbatch, `mpmd.named_computation` of the stage, the merge of frozen parameters, **`ops.for_stage`** |
| PP, gradients reduced once per step, Llama's default | the same down to `mpmd.named_computation`, then `jax.vmap` over the copies of the parameters that the devices hold, or `jax.shard_map` with `--per_device=shard_map`, **`ops.for_stage`** |

- **What a layout derives from the parameters keeps their tree:** the tensor placement, the copies
  for the devices, the optimizer state and the checkpoint are made outside the stage function, from
  parameters without a box.
- **Gradients are taken with respect to the parameters,** and a box changes none: it holds the
  same array.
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
  With FSDP a GEMM gathers a tensor that the devices hold in shares: W in `Y = XW`, and G in
  `dX = GWᵀ`. TE gathers the values that every device cast with a scale of its own, and decodes
  them all with one of these scales. The refusal comes when the run starts, wherever FSDP shards
  the parameters over more than one device and `--ops` names `te` for `ops.linear` or
  `ops.swiglu`: without a flag of parallelism, with `--tensor_parallel` alone, and in a pipeline
  without `--data_parallel`, where the evaluation step computes on the sharded parameters even
  when the training step gathers them first (4.3). `mxfp8` has no scale of a whole tensor, and is
  not refused.
- **`mxfp8` on `te` needs the check of 3.3 on a device's share.** Under `jax.jit` a backend sees
  the sizes of the whole tensor: `layers/w_mod` of Ideogram 4 with 32 samples over 8 devices has
  32 rows there and 4 on each device. With this design `te` divides the rows by the devices that
  share them.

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
microbatch.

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

**The mechanism of 2.3 was built as a prototype** on a copy of main: the box, the entries of the
policy, the boxing in `ops.for_stage` and the dispatch, 130 lines in four files, with none of the
checks of 2.4 but that of `ops.swiglu`. A pair of runs lowers the training step at small sizes for
8 CPU devices, or for one, once on main with a provider name and once on the prototype with
`--quantization`, and compares the two programs. In all 74 pairs that gave a program it is the
same on both sides:

- **Llama, 58 pairs:** BF16 and the three recipes on one device, with DP, with FSDP, with TP and DP
  or FSDP, as two stages in one program, and in a pipeline with DP, FSDP or TP inside: gradients
  reduced per step under `jax.vmap`, per step under `jax.shard_map` with DP or TP inside, per
  microbatch, and on a circular schedule over 4 stages. Main:
  `--ops=linear=xla_<recipe>,swiglu=xla_<recipe>`.
- **The region of Llama, 6 pairs:** the MLP left out by its three paths, against
  `--ops=linear=xla_mxfp8` alone; one stage of two and two stages of three left out, against
  `stageN.linear=native,stageN.swiglu=native`; the attention or the MLP of one stage left out by
  entries such as `stage1/layers/wq`, against `stage1.linear=native` or `stage0.swiglu=native`.
- **The other models, 10 pairs:** Command A+ with and without images, Ideogram 4 and FLUX.1, in
  BF16 and, under `fp8`, with an include of every linear layer outside the default region, against
  `--ops=linear=xla_fp8,swiglu=xla_fp8`; Ideogram 4 and Command A+ also in a pipeline.

Two more pairs gave no program on either side: an MX recipe with TP inside a pipeline under
`--per_device=shard_map` stops when the step is compiled, in the partitioning rule of JAX's scaled
dot (4.3). The prototype alone also showed that a modulation linear layer with 16 rows stops a run
of `mxfp8` with its path, where main runs it in BF16 (3.3).

The pairs show that the programs are equal. They show nothing of `te`, of the evaluation step, of
the checks of 2.4 or of a GPU.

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
  Its linear layers are in the code of its own repository and call no operator of JAX-Titan.
- **A weight that a model changes before the operator.** A box follows a cast, a scan and a
  transpose (2.3.2). Any other change loses the path or stops the trace. A function of
  `jax.numpy`, or an expression with an array such as `w + b`, gives an array: the linear layer
  stays in BF16, and the run lists its weight (2.4). A method that the box does not have, such as
  `reshape`, an expression without an array, such as `w1 + w2` or `2 * w`, and a function of
  `jax.lax` are errors while the model is traced. Neither occurs in the four models.
- **One layer of a stack.** A path names the weight of every layer of a stage (2.1).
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
