# RFC: scopes

How a piece of a model's code gets a name that JAX-Titan knows while the model is traced. Today
the dispatch of the operators sees the operator of a call and its arguments, and not where in the
model the call is. The four `ops.linear` of a Llama decoder layer are one line in the `ops:` lines
of a run, and when a provider runs some calls of an operator and declines others, the lines do not
say which. A scope names the code inside it, so that every call of an operator has a path, such as
`layers/attn/q`. This design gives the path to the records of the dispatch and to the `ops:`
lines. A choice of the provider by path is left to a later design (5). This is a proposal that the
tree does not implement, and 4 says what a prototype of it has shown.

## Contents

- [Overview](#overview)
- [1. The scope](#1-the-scope)
  - [1.1 A name for a piece of code](#11-a-name-for-a-piece-of-code)
  - [1.2 The path](#12-the-path)
  - [1.3 A scope while a model is traced](#13-a-scope-while-a-model-is-traced)
- [2. Scopes in a model](#2-scopes-in-a-model)
  - [2.1 Llama](#21-llama)
  - [2.2 The names](#22-the-names)
  - [2.3 The four models](#23-the-four-models)
- [3. The dispatch and the first reader](#3-the-dispatch-and-the-first-reader)
  - [3.1 The record of a call](#31-the-record-of-a-call)
  - [3.2 The `ops:` lines](#32-the-ops-lines)
- [4. Evidence](#4-evidence)
- [5. Limits](#5-limits)

## Overview

The dispatch is the function that every call of an operator goes through. It picks the provider
that runs the call, a named set of implementations of the operators that `--ops` chooses, or
`native`, and it records what it picked. Three parts take a name from a model's code to whatever
uses it:

| Who | Does what | Code |
|---|---|---|
| **A model** | names the pieces of its code | `with ops.scope("attn"):` (1.1, 2) |
| **The dispatch** | takes, at every call of an operator, the path of the scopes around it | `ops.current_scope()` (3.1) |
| **A reader** | uses the path; the first reader is the `ops:` lines of a run | `ops.summary()` (3.2) |

The attention of Llama's decoder layer, with its scopes:

```python
# jax_titan/models/llama.py, proposed: the five lines that begin with `with` are new
  with ops.scope("attn"):
    x = ops.rms_norm(h, p["attn_norm"], cfg.norm_eps)
    with ops.scope("q"):
      q = ops.linear(x, p["wq"]).reshape(b, s, cfg.num_query_heads, cfg.head_dim)
    with ops.scope("k"):
      k = ops.linear(x, p["wk"]).reshape(b, s, cfg.num_kv_heads, cfg.head_dim)
    with ops.scope("v"):
      v = ops.linear(x, p["wv"]).reshape(b, s, cfg.num_kv_heads, cfg.head_dim)
    cos, sin = _rope_tables(cfg, s)
    q, k = ops.rope(q, cos, sin), ops.rope(k, cos, sin)
    attn = ops.attention(q, k, v).reshape(b, s, cfg.num_query_heads * cfg.head_dim)
    with ops.scope("o"):
      h = h + ops.linear(attn, p["wo"])
```

A run of Llama then prints the four linear layers of attention on four lines, each with its path.
The scopes `layers`, `mlp` and `head` of these lines are in 2.1:

```
ops:
  rms_norm layers/attn -> native (XLA)
  linear layers/attn/q -> native (XLA)
  linear layers/attn/k -> native (XLA)
  linear layers/attn/v -> native (XLA)
  rope layers/attn -> native (XLA)
  attention layers/attn -> native (XLA)
  linear layers/attn/o -> native (XLA)
  rms_norm layers/mlp -> native (XLA)
  swiglu layers/mlp -> native (XLA)
  rms_norm head -> native (XLA)
```

Calls of one operator with one path on one provider are one line, as the two `ops.rope`.

**Today** the same run prints one line for an operator and a provider, whatever calls it:

```
ops:
  rms_norm -> native (XLA)
  linear -> native (XLA)
  rope -> native (XLA)
  attention -> native (XLA)
  swiglu -> native (XLA)
```

**A scope changes no computation.** The operators are called with the same arguments in the same
order, and JAX lowers a model to the same program with its scopes and without them (4).

## 1. The scope

A scope is a name that a model gives to a piece of its code. It holds no parameter.

### 1.1 A name for a piece of code

`ops.scope(name)` names the code inside its `with` statement. Scopes nest, and
`ops.current_scope()` gives the names of the scopes around the code that calls it:

```python
# jax_titan/ops/registry.py, proposed
_scope: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "jax_titan_ops_scope", default=())


@contextlib.contextmanager
def scope(name: str):
  """Names the code inside while it is traced: `current_scope()` there ends with `name`."""
  token = _scope.set(_scope.get() + (name,))
  try:
    yield
  finally:
    _scope.reset(token)


def current_scope() -> str:
  """The names of the scopes around the caller, outermost first, joined by `/`."""
  return "/".join(_scope.get())
```

- **The author of a model chooses the name,** such as `attn`. It need not be the key of a
  parameter. By convention a name holds no `/` and is not `stage` with a number, which a reader
  writes in front of a path (1.2). `ops.scope` checks neither.
- **Scopes nest across calls.** A function that is called inside a scope opens its own scopes
  inside it, and `with ops.scope("attn"), ops.scope("o"):` is the scope `o` inside the scope
  `attn`. A model can open a scope of one name in more than one place.
- **`ops.policy` works the same way today:** it sets the providers of the code inside its `with`
  statement, in a context variable that the dispatch reads.

### 1.2 The path

The path of a call is the names of the scopes around it, outermost first, joined by `/`:
`layers/attn/q`. Outside every scope it is empty.

- **A path names a place in a model's code, and more than one call can be there.** The two
  `ops.rope` of Llama's attention both have the path `layers/attn`. A model gives every call of
  `ops.linear` a scope of its own (2.2), so no two of these calls in its code have one path.
- **One path can stand for more than one set of weights.** A block is one of the repeated units
  that a model stacks, in Llama a decoder layer, and the blocks that one scan runs share their
  paths (1.3). So do two sets of weights that one program runs a model's code on: an image of
  Ideogram 4 is generated by a step that runs the transformer once with the conditional weights
  and once with the unconditional ones. A program that is to tell the two apart opens a scope
  around each.
- **The stage is beside the path, not in it.** The trainer traces every stage function under
  `ops.for_stage`, which knows the stage. A reader writes the stage in front of the path where a
  run has several stages: `stage1/layers/attn/q`.

### 1.3 A scope while a model is traced

A scope exists while a model's Python code runs, and that code runs while JAX traces it. The
compiled program holds nothing of a scope.

- **`jax.lax.scan` traces its body once,** so the blocks that one scan runs share one path:
  `layers/attn/q` is the query projection of every decoder layer of a stage of Llama. Blocks that
  a reader is to tell apart are in different stages (`--num_stages`, `--stage_layers`).
- **Every program runs the model's code again,** unless JAX has kept its trace (below). So a call
  has the same path in the training step and in the evaluation step, and when its stage function
  runs in a pipeline, under `jax.vmap` or under `jax.shard_map` (4).
- **A function that JAX traces once has the path of its first use.** JAX keeps the trace of a
  function that is handed to `jax.jit`, `jax.checkpoint`, `jax.lax.scan`, `jax.lax.cond` or
  `jax.lax.while_loop`, for the shapes it was called with, and does not run the function's code
  again. In the table one program uses a function twice, under the scope `a` and then under the
  scope `b`, and a second program then does the same. A cell is what `ops.current_scope()`
  returns in the function. Where the function is not run, JAX uses its trace again: the dispatch
  records no call, and the `ops:` lines have no line for that use:

  | The function | First use, under `a` | Second use, under `b` | The two uses of a second program |
  |---|---|---|---|
  | a plain function, also under `jax.vmap` or `jax.grad` | `a` | `b` | `a`, `b` |
  | one function under `jax.jit` or `jax.checkpoint`, wrapped once or anew at each use | `a` | not run | not run |
  | one function as the body of two `jax.lax.scan` or `jax.lax.while_loop`, or as a branch of two `jax.lax.cond` | `a` | not run | not run |
  | a function that is defined at each use, then rematerialized and scanned | `a` | `b` | `a`, `b` |

  So a model defines a function where it hands it to one of these five, as the four models define
  the bodies of their scans. The choice of a provider depends on the same rule today:
  `--ops=stage1.attention=native` reaches stage 1 alone because every stage function is traced by
  itself.
- **The rules of a `jax.custom_vjp` function do not run where the function is called,** so they
  need not have its path. Take a call at `layers/attn` in the body of a scan, in stage 1, without
  a pipeline. JAX traces the forward rule when it differentiates the scan: the body has returned
  and `attn` is closed, the scan is still inside `layers`, and the rule has the path `layers`. It
  traces the backward rule after the stage function has returned, and that rule has no path and
  no stage. So a model calls no operator in these rules. No model has such a function today:
  those of the tree are in the providers, and they call no operator.

## 2. Scopes in a model

A model opens a scope around a piece of its code that calls operators and has a name in the
model's structure: its stack of blocks, the attention and the MLP of a block, each linear layer,
its head. Code that calls no operator needs no scope, since the dispatch alone takes the path.

### 2.1 Llama

Llama gains eight `with` lines. Five are in the attention of the decoder layer (Overview). The
other three:

```python
# jax_titan/models/llama.py, proposed: the MLP of the decoder layer
  with ops.scope("mlp"):
    x = ops.rms_norm(h, p["mlp_norm"], cfg.norm_eps)
    return h + ops.swiglu(x, p["w_gate"], p["w_up"], p["w_down"])
```

```python
# jax_titan/models/llama.py, proposed: the scan over the decoder layers of a stage
  with ops.scope("layers"):
    h, _ = jax.lax.scan(body, h, layers)
```

```python
# jax_titan/models/llama.py, proposed: the output head, in the last stage
  with ops.scope("head"):
    h = ops.rms_norm(h, params["final_norm"], cfg.norm_eps)
    logits = jnp.einsum(
        "bse,ev->bsv", h, params["lm_head"].astype(compute_dtype),
        preferred_element_type=jnp.float32,
    )
```

The scan runs inside `layers`, and its body runs the decoder layer, so the calls of a decoder layer
have the paths `layers/attn`, `layers/attn/q` and so on. Llama looks its tokens up in a table,
which is no operator, so it has no scope around its embedding.

### 2.2 The names

The four models use one set of names:

| Name | The piece of code it names | The scopes inside it |
|---|---|---|
| `layers` | the blocks that a model scans | `attn`, `mlp`, and what a block has besides |
| `attn` | the attention of a block | `q`, `k`, `v` and `o`, its linear layers; its other calls, such as `ops.rope` and `ops.attention`, are in `attn` itself |
| `mlp` | the MLP of a block | none where it is one `ops.swiglu`; `in` and `out` where it is two linear layers |
| `mod` | a linear layer that turns the conditioning into the factors that modulate a block or the head | none |
| `router` | the linear layer that picks the experts of a token | none |
| `embed` | what turns the inputs of a model into its first hidden states and its conditioning | one for each input, such as `img`, `txt` and `time`, and `cond` where a linear layer makes the conditioning |
| `head` | what turns the last hidden states into the output | none, or `mod` and `out` where the head has two linear layers |

- **Every call of `ops.linear` has a scope of its own:** the innermost scope around it holds no
  other call of `ops.linear`. It can hold the norm of that linear layer, as `layers/attn/q` of
  Ideogram 4 and of FLUX.1 holds the `ops.rms_norm` of the queries.
- **`ops.swiglu` is one call and has one scope,** `mlp`: its three weights belong to one operator.
- **Two linear layers in a row are `in` and `out`,** as in `mlp` and in `embed/time`.
- **A part that the table does not have takes a name of its own** (2.3).
- **`docs/adding_a_model.md` gets these rules and this table,** and a test traces every model and
  checks that each call of `ops.linear` has a path and that no two in one stage have the same.

### 2.3 The four models

The paths of the calls of `ops.linear` and `ops.swiglu` in each model, with `{a,b}` for one path
with `a` and one with `b`:

| Model | Paths | `with` lines |
|---|---|---|
| Llama | `layers/attn/{q,k,v,o}`, `layers/mlp` | 8 |
| Command A+ | `layers/attn/{q,k,v,o}`, `layers/router`, `layers/mlp`, `head`; trained on images, also `vision/patch`, `vision/layers/attn/{q,k,v,o}`, `vision/layers/mlp/{in,out}`, `projector/{in,out}` | 20 |
| Ideogram 4 | `embed/{img,txt,cond}`, `embed/time/{in,out}`, `layers/mod`, `layers/attn/{q,k,v,o}`, `layers/mlp`, `head/{mod,out}` | 18 |
| FLUX.1 | `embed/{time,pooled}/{in,out}`, `embed/{img,txt}`, `layers/double/{img,txt}/mod`, `layers/double/{img,txt}/attn/{q,k,v,o}`, `layers/double/{img,txt}/mlp/{in,out}`, `layers/single/mod`, `layers/single/attn/{q,k,v}`, `layers/single/mlp/{in,out}`, `head/{mod,out}`; FLUX.1 dev, also `embed/guidance/{in,out}` | 29 |

- **The last column counts the `with` lines that a model gains.** One line can open two scopes
  (1.1), and a line in a function serves every call of the function.
- **Llama's only call with the path `head` is the `ops.rms_norm`** before its output head, which
  is an `einsum` and no call of an operator.
- **Command A+ has two parts that the table of 2.2 does not have.** `vision` is its vision tower,
  a transformer with a `patch` linear layer and `layers` of its own, and `projector` is the two
  linear layers after it. Its `layers/mlp` is the shared MLP: the routed experts are three
  `einsum`s and have no scope. Like Llama it has no `embed`.
- **`embed/cond` of Ideogram 4 is no input:** it is the linear layer that turns the embedded time
  into the conditioning.
- **FLUX.1 scans two stacks of blocks,** `layers/double` and `layers/single`.
- **A double block of FLUX.1 has one attention over two streams.** The linear layers of a stream
  are in `layers/double/img/attn` and `layers/double/txt/attn`, and the `ops.rope` and the
  `ops.attention` over both are in `layers/double/attn`.
- **A single block of FLUX.1 has no `o` in its `attn`.** The `out` of its MLP takes the output of
  the attention beside that of `in`, so one linear layer ends both.
- **Some statements are rewritten.** Where one statement holds several linear layers today, it
  is split, or becomes a loop or a small function that opens the scope of each: in the embedders
  and the double block of FLUX.1, and in the decoder layer and the vision tower of Command A+. In
  Ideogram 4 the conditional expression that embeds the inputs in stage 0 becomes an `if`, so that
  the scope `embed` is around it.
- **Two kinds of code get no scope.** An adapter model has the code of its layers in the
  repository it comes from. The text encoder of Ideogram 4 is not trained: it runs when samples
  are cached and when images are generated. A call of an operator from either has an empty path.

## 3. The dispatch and the first reader

### 3.1 The record of a call

The dispatch records every choice that it makes. With this design the record holds the path and
the stage of the call too:

```python
# jax_titan/ops/registry.py, proposed and simplified
def dispatch(op, *args, **kwargs):
  ...                                     # picks `impl` of the provider `name`, as today
  _selections[Selection(op, name, ..., scope=current_scope(), stage=_stage.get())] = None
  return impl.fn(*args, **kwargs)
```

`_stage` is a second context variable, which `ops.for_stage` sets beside the policy of the stage.
The trainer traces a model that is not cut as stage 0, and a call outside every stage function has
no stage. The trainer writes the records into the metadata of a checkpoint, as today. A run that
resumes does not read them, so a checkpoint written before this design resumes as before.

### 3.2 The `ops:` lines

The trainer prints, once the training step is compiled, what `ops.summary()` makes of the
records: one line for each operator, path and provider, with the providers that declined the call
and their reasons, as today (Overview). In a run of several stages a line has the stage in front
of the path, here for Llama in a pipeline of two stages:

```
ops:
  rms_norm stage0/layers/attn -> native (XLA)
  linear stage0/layers/attn/q -> native (XLA)
  ...
  swiglu stage0/layers/mlp -> native (XLA)
  rms_norm stage1/layers/attn -> native (XLA)
  linear stage1/layers/attn/q -> native (XLA)
  ...
  swiglu stage1/layers/mlp -> native (XLA)
  rms_norm stage1/head -> native (XLA)
```

- **A line says which call a provider declined.** With a provider `p` for `linear` that runs
  some calls and declines others, the lines have this form today and with this design, the paths
  being two of Ideogram 4:

  ```
  today              linear -> p (...)
                     linear -> native (XLA) [p skipped: its reason]
  with this design   linear layers/attn/q -> p (...)
                     linear layers/mod -> native (XLA) [p skipped: its reason]
  ```
- **The form of a line changes:** the path stands between the operator and the arrow. A test of
  the tree looks for today's line `attention -> native (XLA)` in the output of a run, and changes
  with it.
- **The lines are where a user reads the paths of a model.** A path exists only once the model is
  traced. `--show_placement`, which prints the parameters and stops before that, lists no path.
- **A call outside every scope prints as today,** without a path, as a call of an adapter model.
  In a run of several stages a call in a stage function prints its stage alone,
  `attention stage0`.
- **The lines grow with the model.** Llama prints 10 lines in a run of one stage, where it prints
  5 today, and 9 more for every further stage, since its head is in the last stage alone. FLUX.1
  dev prints 40.

## 4. Evidence

**Scopes were added to a copy of main** as a prototype: `ops.scope`, `ops.current_scope` and the
path and the stage in the records of the dispatch, about 40 lines of `jax_titan/ops`, and the
scopes of 2.3 in the four models.

- **JAX lowers the same programs.** The check lowers the training step at small sizes for 8 CPU
  devices, or for one, on main and on the prototype, and compares the text of the two programs,
  which is StableHLO without source locations. The text is the same in all 75 commands, but for a
  number by which a program names a Python callback, which differs between two processes:

  | Commands | What they run |
  |---|---|
  | 58 | Llama in 15 layouts, each with every operator on `native` and with three other providers for `linear` and `swiglu`; two of these 60 commands lower on neither tree, with the same error |
  | 6 | Llama with another provider for one operator alone, or in single stages; one of them cuts it into three stages of 1, 2 and 1 decoder layers |
  | 8 | Command A+ with and without images, Ideogram 4 and FLUX.1 with FSDP, each on `native` and with another provider |
  | 3 | Command A+ and Ideogram 4 in a pipeline of two stages, and Ideogram 4 with a provider that declines some of its calls |

  The 15 layouts of Llama are one device, DP, FSDP, TP with DP, TP with FSDP, two stages in one
  program, and nine pipelines: two stages with DP, with FSDP, or with TP and DP inside, each with
  the default reduction of gradients and with `--reduce_grads=microbatch`; with DP and with TP and
  DP inside also under `--per_device=shard_map`; and four stages on a circular schedule.
- **The paths of 2.3 are the lines that the prototype prints** for the four models.
- **Every layout of Llama gives the same paths.** In all 15 layouts a stage of Llama prints the
  lines of the Overview, with its stage in front where the run has several, and the line of `head`
  in the last stage alone.
- **The evaluation step has the paths of the training step,** each call once, in three layouts of
  Llama: FSDP, and a pipeline with DP inside under `jax.vmap` and under `jax.shard_map`.
- **The table of 1.3 and the paths of a `jax.custom_vjp` function are probes** on the JAX of the
  tree (0.12.1.dev): a function that records `ops.current_scope()` each time its code runs.
- **Of the tests of the tree that need no GPU, 418 pass on the prototype,** 16 are skipped for a
  package or a checkpoint that the environment does not have, and one fails, the one that looks
  for today's line (3.2). The prototype does not have the test of 2.2.

Nothing of this design was run on a GPU.

## 5. Limits

Not in this design:

- **A choice of the provider by path.** `--ops` chooses the providers of an operator for a run or
  for a stage, as today. A later design that chooses by path reads it in the dispatch, with
  `ops.current_scope()`.
- **Names in the compiled program.** A scope leaves nothing in the program, so a profile or a dump
  of the program does not show the paths. `jax.named_scope` writes names into a program, and no
  part of this design uses it.
- **One block of a stack.** A path names its place in every block that one scan runs (1.3).
- **A check of the paths in a run.** Nothing reports a scope that a model has left out, a name
  against the convention of 1.1, a path that two calls of `ops.linear` share, or a function that
  has the path of its first use (1.3). The `ops:` lines mark none of them: two calls that share a
  path print as one line, a name against the convention reads as two scopes or as a stage, and the
  others show only as a line that is missing or a path that is shorter than expected. The test of
  2.2 covers the four models.
