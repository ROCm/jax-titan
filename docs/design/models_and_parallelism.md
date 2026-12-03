# RFC: models and parallelism

How a model is defined, how it gets into the trainer, and how a run is made parallel: data
parallelism (DP), fully sharded data parallelism (FSDP), tensor parallelism (TP) and pipeline
parallelism (PP) on one node. The code implements every section.

## Contents

- [Overview](#overview)
- [1. Models](#1-models)
  - [1.1 Design patterns](#11-design-patterns)
  - [1.2 A model and its builder](#12-a-model-and-its-builder)
  - [1.3 The model contract](#13-the-model-contract)
  - [1.4 Configuration](#14-configuration)
  - [1.5 Model names](#15-model-names)
  - [1.6 Files and class names](#16-files-and-class-names)
- [2. Models: examples](#2-models-examples)
  - [2.1 A JAX-Titan model: Llama](#21-a-jax-titan-model-llama)
  - [2.2 MaxText](#22-maxtext)
  - [2.3 MaxDiffusion](#23-maxdiffusion)
  - [2.4 transformers](#24-transformers)
  - [2.5 diffusers](#25-diffusers)
  - [2.6 A model's way into the trainer](#26-a-models-way-into-the-trainer)
- [3. SPMD: DP, FSDP and TP](#3-spmd-dp-fsdp-and-tp)
  - [3.1 The flags](#31-the-flags)
  - [3.2 From the flags to the program](#32-from-the-flags-to-the-program)
    - [3.2.1 The `Parallelism`](#321-the-parallelism)
    - [3.2.2 The device mesh](#322-the-device-mesh)
    - [3.2.3 The tensor placement](#323-the-tensor-placement)
    - [3.2.4 The program](#324-the-program)
  - [3.3 A model's part: logical axes](#33-a-models-part-logical-axes)
- [4. MPMD: PP](#4-mpmd-pp)
  - [4.1 The flags](#41-the-flags)
  - [4.2 From the flags to the program](#42-from-the-flags-to-the-program)
    - [4.2.1 The `Parallelism`](#421-the-parallelism)
    - [4.2.2 The device meshes](#422-the-device-meshes)
    - [4.2.3 The tensor placement](#423-the-tensor-placement)
    - [4.2.4 The program](#424-the-program)
  - [4.3 A model's part: stages](#43-a-models-part-stages)
- [5. Models and parallelism together](#5-models-and-parallelism-together)
  - [5.1 The `Parallelism`](#51-the-parallelism)
  - [5.2 The builder](#52-the-builder)
  - [5.3 The layout](#53-the-layout)
  - [5.4 The strategies each model takes](#54-the-strategies-each-model-takes)
- [6. Limits and open choices](#6-limits-and-open-choices)
  - [6.1 Limits](#61-limits)
  - [6.2 Open choices](#62-open-choices)
- [7. The pull request and issue #58](#7-the-pull-request-and-issue-58)

## Overview

A run names a model and the parallelism it asks for. The model says what can be made parallel, and
the `Parallelism` what the run asks for. The trainer puts the two together in a `Layout`: the
training state as it is placed on the devices, and the function that runs one training step.

<p align="center">
  <img src="../images/models_and_parallelism.png" width="760" alt="Overview of the design. The JAX-Titan trainer takes a model's name and the flags of parallelism. The model, a JAX-Titan model or an adapter model behind one contract of parameters, stage functions and logical axes, says what can be made parallel. The Parallelism says what the run asks for: DP, FSDP, TP and PP as degrees, stages and meshes. The two meet in the placed state and the training step, the Layout of the code. The step is one program of JAX JIT or Shardy MPMD, which XLA, IFRT and ROCm run.">
</p>

Section 1 has the model and its contract (1.3). Sections 3 and 4 have the way from the flags to
the program, and section 5 puts a model and a `Parallelism` together. Section 6 has what the
design leaves out and what is open, and section 7 the pull request.

## 1. Models

### 1.1 Design patterns

This change uses four patterns: a registry finds a factory function, the factory function makes a
model that meets an interface, and the model carries its configuration as a value object.

| Pattern | Where | In place of |
|---|---|---|
| **Registry** | `MODELS` and `SOURCES`: a name of `--model` to its module (1.5); `BUILDERS`: a module to its builder (1.2); `CONFIGS`: a name to its configuration (1.4) | the chain of `if`s of `build`, the tuples of names beside it, and a help of `--model` written by hand |
| **Factory function** | a builder: one function per JAX-Titan model and per adapter source, all of one signature, in `trainer/builders.py` (1.2) | builders of four signatures, called from the chain of `if`s |
| **Interface**, as a `Protocol` | the model contract, `models/contract.py` (1.3) | a docstring in the trainer |
| **Value object** | a frozen configuration on every model, `AdapterConfig` for an adapter model, recorded whole (1.4) | an adapter's configuration held in the flags alone, and a checkpoint that records the name of the model alone |

Left out on purpose:

- the builder pattern: a builder here is a plain function, called once;
- registration by decorator: the tables are written out;
- a base class for models: a class meets the contract by having its members;
- a wrapper object around a model, such as a facade;
- a YAML configuration system.

### 1.2 A model and its builder

**Patterns:** factory function, registry.

| | What it is | Code |
|---|---|---|
| **Model** | configuration, parameters, forward, the class the trainer uses | `jax_titan/models/<name>`, a module or a package |
| **Builder** | the factory function of a model: from the flags, what the trainer runs | `jax_titan/trainer/builders.py`: one function per JAX-Titan model and per adapter source, all in this one file |

Every builder has the same signature:

```python
def _llama(args, parallelism, make_optimizer) -> tuple[Layout, Workload]: ...
```

| | | What it is |
|---|---|---|
| in | `args` | every flag of the run |
| in | `parallelism` | the `Parallelism` of the run (5.1): its degrees, its stages and its device meshes |
| in | `make_optimizer` | the trainer's function: `make_optimizer(decays)` gives the optimizer |
| out | `Layout` | how the training state is placed and stepped: `init`, `abstract_state`, `step`, `input_spec`, `target_spec`, `put_batch`, `structure`, `placement`, `eval_step`, `export`, `frozen` |
| out | `Workload` | what one step processes: `num_params`, `tokens_per_step`, `flops_per_step`, `hardware_flops_per_step`, `vocab_size`, `next_batch`, `data` |

`Layout` and `Workload` are the dataclasses of `trainer/layout.py`. `Layout` has three fields more
than today: the model's `config` (1.4), the run's `parallelism` (5.3), and `abstract_frozen`, the
shapes of the frozen parameters.

The model object is not returned. A builder makes the model and gives it to `make_layout` (5.3),
which reads it through the contract (1.3) and closes it into the `Layout`. The trainer's loop holds
a `Layout` and a `Workload`, and no model.

The table that finds a builder and the trainer's one entry are in the same file. The entry keeps
today's signature:

```python
# jax_titan/trainer/builders.py
BUILDERS = {                            # module of the model (1.5) -> its builder
    "llama": _llama,
    "flux": _flux,
    "ideogram": _ideogram,
    "command_a": _command_a,
    "adapters.maxtext": _maxtext,
    "adapters.maxdiffusion": _maxdiffusion,
    "adapters.transformers": _transformers,
    "adapters.diffusers": _diffusers,
}

def build(args, devices, make_optimizer) -> tuple[Layout, Workload]:
  parallelism = parallel.resolve(devices, ...)    # the Parallelism of the run (5.2)
  ...                                   # the batch divides along the data axis
  return BUILDERS[models.module_of(args.model)](args, parallelism, make_optimizer)
```

Adding a model is its module, one builder, and its names in the table of names (1.5).
[../adding_a_model.md](../adding_a_model.md) has the steps.

### 1.3 The model contract

**Pattern:** interface.

Today's contract, written as a type. Its members do not change.

```python
# jax_titan/models/contract.py
class Model(Protocol):
  config: Any                                    # a frozen dataclass

  def init(self, seed: int) -> tuple: ...        # the parameters of each stage
  def abstract(self, seed: int) -> tuple: ...    # their shapes and dtypes, without initializing
  def stage_fns(self) -> list[Callable]: ...     # one per stage; the last takes the targets, returns the loss
  def logical_axes(self, path, leaf) -> tuple | None: ...
  def decays(self, path, leaf) -> bool: ...      # whether a parameter takes weight decay
```

Optional, as today: `load(path)`, `place(path, targets)`, `merge(stage_params)`, and
`is_frozen(path)` with `dtype`.

The layout functions call a model through these members alone, and a class meets the contract by
having them, without a base class. An optional member is used when a model has it.

Two things are new:

- **`decays` on every model.** Each model names its own norms, and the trainer's list of every
  model's norm names goes.
- **`config` on every model.** The JAX-Titan models have it today; an adapter model gets an
  `AdapterConfig` (1.4), so that the configuration of every run can be recorded.

The loss stays in the last stage. The copies of one loss become one function in
`jax_titan/models/losses.py`, which the models call.

### 1.4 Configuration

**Patterns:** value object, registry.

- **A configuration is a frozen dataclass:** it cannot change once made, and an override gives a
  new one.
- **A JAX-Titan model** has its dataclass and `CONFIGS = {name: config}`, the names `--model`
  takes.
- **One entry for every JAX-Titan model:** `config.resolve(module, name, init_from, overrides)`.
- **`--model_overrides`** holds fields of the configuration only. `--dtype`, `--freeze`,
  `--image_tiles`, `--timestep_mean` and `--timestep_std` become flags.
- **An adapter model** has `AdapterConfig(source, name, overrides)`: a reference to the source's
  own configuration, which stays inside the adapter. The overrides are the ones the user gave,
  by name, so a run option such as `--seq_len` is no part of the record.
- **The configuration is recorded** in a checkpoint, and a resume with another one is refused. It
  reaches the trainer's loop as `Layout.config`, which a layout function takes from
  `model.config`.

### 1.5 Model names

**Pattern:** registry.

One table ties a name of `--model` to the module that implements it, and nothing else does.

```python
# jax_titan/models/__init__.py
MODELS = {                              # --model=<name> -> its module, imported on use
    "llama3.1-8b":    "llama",
    "llama3-test":    "llama",
    "flux-dev":       "flux",
    "flux-schnell":   "flux",
    "ideogram4":      "ideogram",
    "command-a-plus": "command_a",
}
SOURCES = {                             # --model=<source>:<name> -> the adapter's module
    "maxtext":      "adapters.maxtext",
    "maxdiffusion": "adapters.maxdiffusion",
    "transformers": "adapters.transformers",
    "diffusers":    "adapters.diffusers",
}
```

- **The trainer** has one builder per module of this table (`BUILDERS`, 1.2).
- **A test** holds the table and the modules' `CONFIGS` together in both directions: a
  configuration that is not in the table fails, and so does a name without a configuration.
- **The help of `--model`** is made from the table.

### 1.6 Files and class names

```
jax_titan/
  models/
    __init__.py              MODELS, SOURCES: the names and the modules that implement them
    contract.py              the Protocol
    config.py                resolve, AdapterConfig
    losses.py                cross_entropy, masked_cross_entropy, mean_squared_error
    weights.py               safetensors and saved parameters (today's pretrained.py)
    llama.py  flux.py        a model is a module ...
    ideogram/  command_a/    ... or a package: model.py, weights.py, generate.py
    adapters/                maxtext.py  maxdiffusion.py  transformers.py  diffusers.py  torch_bridge.py
  trainer/
    train.py                 the loop
    builders.py              BUILDERS, build, the builders of JAX-Titan models and of adapters
    layout.py                Layout, Workload, make_layout: the layout functions (5.3)
```

- A model becomes a package once it has more than its definition: published weights, generation.
- The class is `Model` in a JAX-Titan model's module (`llama.Model`) and `AdapterModel` in an
  adapter's (`mt.AdapterModel`), beside `AdapterConfig`. A configuration class is `<Name>Config`.

## 2. Models: examples

Each example is the code, shortened: `...` stands for what is left out.

### 2.1 A JAX-Titan model: Llama

`LlamaConfig` is the value object, `CONFIGS` the registry of its names, `Model` the class that
meets the interface, and `_llama` its factory function.

```python
# jax_titan/models/llama.py
@dataclasses.dataclass(frozen=True)
class LlamaConfig:
  vocab_size: int
  emb_dim: int
  num_layers: int
  ...

CONFIGS = {
    "llama3.1-8b": LlamaConfig(vocab_size=128256, emb_dim=4096, num_layers=32, ...),
    "llama3-test": LlamaConfig(vocab_size=128256, emb_dim=256, num_layers=4, ...),
}

def init_stage_params(cfg, key, stage, num_stages, layers=None) -> dict: ...  # fp32 parameters of one stage
def logical_axes(path, leaf): ...
def decays(path, leaf) -> bool:
  return path[-1].key not in ("attn_norm", "mlp_norm", "final_norm")
def stage_forward(params, inputs, targets, *, cfg, stage, num_stages, remat, constrain, compute_dtype):
  ...                                             # the last stage returns losses.cross_entropy(logits, targets)


class Model:
  logical_axes = staticmethod(logical_axes)
  decays = staticmethod(decays)

  def __init__(self, config, *, num_stages=1, layers=None, dtype=jnp.bfloat16, remat=True,
               constrain=None): ...
  def init(self, seed=0): ...                     # init_stage_params for every stage
  def abstract(self, seed=0): ...                 # the shapes of init(seed)
  def stage_fns(self): ...                        # stage_forward for every stage
```

`init_stage_params` and `stage_forward` take a stage, and the class takes the number of stages
(4.3).

```python
# jax_titan/trainer/builders.py
def _llama(args, parallelism, make_optimizer):
  ...                                             # what Llama takes of the Parallelism (5.2)
  cfg = config.resolve(llama, args.model, overrides=_overrides(args))
  _needs_own_tokens(args, cfg.vocab_size)
  model = llama.Model(cfg, num_stages=parallelism.num_stages, layers=parallelism.stage_layers,
                      dtype=_dtype(args), remat=args.remat, constrain=parallelism.constrain)
  tokens, split_batch = ...                       # the specification and the split of a step's token windows
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch)
  work = Workload(num_params=cfg.num_params(), tokens_per_step=..., flops_per_step=...,
                  vocab_size=cfg.vocab_size, hardware_flops_per_step=...)
  return layout, work
```

### 2.2 MaxText

MaxText's `Transformer` called whole. The model keeps MaxText's configuration inside.

```python
# jax_titan/models/adapters/maxtext.py
class AdapterModel:                               # today's WholeModel
  def __init__(self, config, cfg, mesh, *, attention=None, fsdp=False):
    self.config = config                          # the AdapterConfig
    self.cfg, self.mesh = cfg, mesh               # MaxText's own configuration and mesh
    ...

  def init(self, seed=0): ...                     # MaxText's initialization, as today
  def abstract(self, seed=0): ...
  def load(self, path): ...                       # a MaxText checkpoint, as today
  def stage_fns(self): ...                        # losses.cross_entropy plus MaxText's load-balance term
  def logical_axes(self, path, leaf): ...         # MaxText's own axis names
  def decays(self, path, leaf) -> bool: ...       # all but MaxText's norms
  def flops_per_token(self) -> float: ...
```

```python
# jax_titan/trainer/builders.py
def _maxtext(args, parallelism, make_optimizer):
  name = args.model.partition(":")[2]
  parallelism = _takes(args.model, parallelism)   # DP and FSDP alone (5.2)
  overrides = {"remat_policy": "full", **_overrides(args), "max_target_length": args.seq_len}
  cfg = mt.config(name, **overrides)              # MaxText's own configuration
  _needs_own_tokens(args, cfg.vocab_size)
  mesh = mt.mesh(cfg, parallelism.devices)        # MaxText's own mesh
  model = mt.AdapterModel(_adapter_config(args, "maxtext"), cfg, mesh,
                          attention=_routed_attention(), fsdp=parallelism.fsdp_parallel > 1)
  tokens, split_batch = _token_batches(args)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch, mesh=mesh)
  work = Workload(num_params=_num_params(model.abstract(args.seed)), tokens_per_step=...,
                  flops_per_step=..., vocab_size=cfg.vocab_size)
  return layout, work
```

### 2.3 MaxDiffusion

A MaxDiffusion denoiser called whole: FLUX.1 or Wan 2.1.

```python
# jax_titan/models/adapters/maxdiffusion.py
class AdapterModel:                               # today's WholeModel
  def __init__(self, config, init_full, apply, mesh, *, fsdp=False, stacked=()):
    self.config = config                          # the AdapterConfig
    ...

  def init(self, seed=0): ...                     # MaxDiffusion's initialization, as today
  def abstract(self, seed=0): ...
  def stage_fns(self): ...                        # losses.mean_squared_error of the denoiser's prediction
  def logical_axes(self, path, leaf): ...
  def decays(self, path, leaf) -> bool: ...       # all but MaxDiffusion's norms

def whole_flux(config, flux, mesh, *, fsdp=False, attention=None) -> AdapterModel: ...
def whole_wan(config, mesh, *, fsdp=False, **kwargs) -> AdapterModel: ...
```

```python
# jax_titan/trainer/builders.py
def _maxdiffusion(args, parallelism, make_optimizer):
  name = args.model.partition(":")[2]
  parallelism = _takes(args.model, parallelism)   # DP and FSDP alone (5.2)
  overrides = {"dtype": "bfloat16", "weights_dtype": "float32",
               "remat_policy": "FULL" if args.remat else "NONE", **_overrides(args)}
  kwargs = overrides | {k: jnp.dtype(overrides[k]) for k in ("dtype", "weights_dtype")}
  mesh, fsdp = parallelism.meshes[0], parallelism.fsdp_parallel > 1
  flux = md.transformer(name, **kwargs)           # Wan 2.1 goes through whole_wan in the same way
  model = md.whole_flux(_adapter_config(args, "maxdiffusion"), flux, mesh,
                        fsdp=fsdp, attention=_routed_attention())
  batches, text_tokens = _flux_batches(args, in_channels=flux.in_channels, ...)
  inputs, targets = _batch_specs(batches)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), inputs, targets,
                       lambda batch: batch)
  work = Workload(num_params=_num_params(model.abstract(args.seed)), tokens_per_step=...,
                  flops_per_step=..., next_batch=batches.next_batch)
  return layout, work
```

### 2.4 transformers

A PyTorch module traced through torchax. The module holds its own weights.

```python
# jax_titan/models/adapters/torch_bridge.py
class AdapterModel:                               # today's Bridged
  def __init__(self, config, module, *, dtype, loss):
    self.config, self.module, self.dtype = config, module, dtype
    ...

  def init(self, seed=0): ...                     # the module's own parameters, as today
  def abstract(self, seed=0): ...
  def load(self, path): ...
  def stage_fns(self): ...                        # loss(the module's forward, inputs, targets)
  def logical_axes(path, leaf): ...               # a staticmethod, as today
  def decays(self, path, leaf) -> bool: ...       # all but the scales and biases of norms, as today

# jax_titan/models/adapters/transformers.py
def causal_lm(config, cfg, *, seed, dtype, remat=True, init_from="") -> torch_bridge.AdapterModel:
  module = ...                                    # from_pretrained(init_from) or from_config(cfg)
  return torch_bridge.AdapterModel(config, module, dtype=dtype, loss=_loss)

def _loss(forward, tokens, targets):
  return losses.cross_entropy(forward({"input_ids": tokens}), targets)
```

```python
# jax_titan/trainer/builders.py
def _transformers(args, parallelism, make_optimizer):
  name, overrides = args.model.partition(":")[2], _overrides(args)
  parallelism = _takes(args.model, parallelism)   # DP and FSDP alone (5.2)
  cfg = hf.config(name, **overrides)              # refused unless its model type is verified
  vocab_size = hf.vocab_size(cfg)
  _needs_own_tokens(args, vocab_size)
  model = hf.causal_lm(_adapter_config(args, "transformers"), cfg,
                       seed=args.seed, dtype=_dtype(args), remat=args.remat,
                       init_from=args.init_from)
  tokens, split_batch = _token_batches(args)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch)
  work = Workload(num_params=_num_params(model.abstract(args.seed)), tokens_per_step=...,
                  flops_per_step=None, vocab_size=vocab_size)
  return layout, work
```

### 2.5 diffusers

The same bridge. The adapter maps the batch's names onto the denoiser's arguments.

```python
# jax_titan/models/adapters/diffusers.py
def denoiser(config, cfg, *, seed, dtype, remat=True) -> torch_bridge.AdapterModel:
  names = FAMILIES[cfg["_class_name"]]            # batch name -> argument of the forward
  module = ...                                    # from_config(cfg)

  def loss(forward, x, target):
    pred = forward({names[k]: v if k.endswith("_ids") else v.astype(dtype) for k, v in x.items()})
    return losses.mean_squared_error(pred, target)

  return torch_bridge.AdapterModel(config, module, dtype=dtype, loss=loss)
```

```python
# jax_titan/trainer/builders.py
def _diffusers(args, parallelism, make_optimizer):
  name, overrides = args.model.partition(":")[2], _overrides(args)
  parallelism = _takes(args.model, parallelism)   # DP and FSDP alone (5.2)
  cfg = hfd.config(name, **overrides)             # refused unless its class is verified
  model = hfd.denoiser(_adapter_config(args, "diffusers"), cfg,
                       seed=args.seed, dtype=_dtype(args), remat=args.remat)
  c = model.module.config
  batches, _ = _flux_batches(args, in_channels=c.in_channels, ...)
  inputs, targets = _batch_specs(batches)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), inputs, targets,
                       lambda batch: batch)
  work = Workload(num_params=_num_params(model.abstract(args.seed)), tokens_per_step=...,
                  flops_per_step=None, next_batch=batches.next_batch)
  return layout, work
```

### 2.6 A model's way into the trainer

The way is the same for every model: two registries, then the builder, then the layout function.
For `--model=llama3.1-8b`:

```
--model=llama3.1-8b
  -> MODELS["llama3.1-8b"] = "llama"                the table of names (1.5)
  -> BUILDERS["llama"] = _llama                     the table of builders (1.2)
  -> _llama(args, parallelism, make_optimizer)      makes llama.Model(cfg, ...) (2.1)
  -> make_layout(args, parallelism, model, ...)     closes the model into the Layout it returns
```

```python
# jax_titan/trainer/train.py: the one call that builds a model
layout, work = builders.build(args, devices, make_optimizer)

# jax_titan/trainer/builders.py
def build(args, devices, make_optimizer):
  parallelism = parallel.resolve(devices, ...)             # the Parallelism of the run (5.2)
  module = models.module_of(args.model)                    # "llama3.1-8b" -> "llama"
  return BUILDERS[module](args, parallelism, make_optimizer)   # _llama(...)

def _llama(args, parallelism, make_optimizer):
  ...
  model = llama.Model(cfg, ...)                            # the model object
  layout = make_layout(args, parallelism, model, ...)      # given to the trainer here
  return layout, work

# jax_titan/trainer/layout.py: make_layout calls spmd_layout, or mpmd_layout for a pipeline (5.3)
def spmd_layout(args, parallelism, model, optimizer, inputs, targets, split_batch,
                mesh=None) -> Layout:
  ...                                                      # reads model.abstract, model.init, model.stage_fns()
  return Layout(init, abstract_state, step, ...)           # functions that hold the model
```

An adapter goes the same way through the other table: `--model=maxtext:llama3.1-8b` gives
`SOURCES["maxtext"] = "adapters.maxtext"`, then `BUILDERS["adapters.maxtext"] = _maxtext`, which
makes `mt.AdapterModel(...)` (2.2).

## 3. SPMD: DP, FSDP and TP

Without a pipeline a run is one `jax.jit` program on one device mesh, in which every device runs
the same program on its own slices: the SPMD form. A user writes a few flags. JAX-Titan derives the
device mesh and the tensor placement of the training state from them, and the compiler does the
rest. This is the base, and section 4 adds the pipeline on top of it.

### 3.1 The flags

Every strategy has a degree, the number of devices it spreads over. A user writes the degrees, and
the one of FSDP is derived from the devices of the run.

| Flag | Default | What it sets | TorchTitan | MaxText |
|---|---|---|---|---|
| `--data_parallel=N` | 1 | **DP:** N devices each hold a copy of the parameters and the optimizer state, and each takes a slice of the batch | `data_parallel_replicate_degree` | `ici_data_parallelism` |
| `--fsdp_parallel=N` | derived | **FSDP:** N devices hold the parameters and the optimizer state sharded across them, and each takes a slice of the batch. It is what the other degrees leave, `devices / (data_parallel × tensor_parallel)`, and a user writes it only to have it checked | `data_parallel_shard_degree` | `ici_fsdp_parallelism` |
| `--tensor_parallel=N` | 1 | **TP:** N devices share every layer. Its attention heads and MLP columns, and the vocabulary of the head, are sharded across them | `tensor_parallel_degree` | `ici_tensor_parallelism` |

- **With no flag** a run is FSDP over all devices, the default of TorchTitan and MaxText too. In
  [../pipelines.md](../pipelines.md), for Llama 3.1 8B on 8 GPUs, a step took 0.795 s at 26 GiB
  per GPU under FSDP and 0.833 s at 127 GiB under DP.
- **The degrees multiply** to the devices of the run: TP inside every group of devices, DP or FSDP
  across the groups.
- **DP and FSDP have a degree each,** as in TorchTitan and MaxText. Both above 1 is hybrid
  sharding: the flags can say it, and the first version refuses it (6.1).

On 8 GPUs, after `python -m jax_titan.trainer.train --model=llama3.1-8b`:

| Flags | DP × FSDP × TP | The parameters and the optimizer state |
|---|---|---|
| none | 1 × 8 × 1 | sharded across the 8 |
| `--data_parallel=8` | 8 × 1 × 1 | a copy on each |
| `--tensor_parallel=2` | 1 × 4 × 2 | sharded both ways |
| `--data_parallel=2` | 2 × 4 × 1 | refused: hybrid sharding |

What the first version leaves out is in 6.1.

### 3.2 From the flags to the program

A user writes flags, and neither a device mesh nor a tensor placement. JAX-Titan turns the flags
into the compiled training step in four steps, one subsection each below. One command, down to the
program:

```
flags           --model=llama3.1-8b --tensor_parallel=2        on 8 GPUs, a batch of 32 sequences
Parallelism     data_parallel=1, fsdp_parallel=4, tensor_parallel=2
device mesh     4 along data × 2 along tensor
parameters      layers/wq   [32, 4096, 4096]   (layers, embed, heads)   P(None, "data", "tensor")
                embed       [128256, 4096]     (vocab_in, embed)        P("data")
                lm_head     [4096, 128256]     (embed, vocab)           P("data", "tensor")
batch           tokens      [32, 2048]                                  P("data")
step            jax.jit(train_step, in_shardings=..., out_shardings=...)
left to the     Shardy and XLA: a weight gathered along data before its use and its gradient
compiler        reduced back into slices; the reductions along tensor inside every layer
```

A user sees what was derived: a run prints its `Parallelism`, and `--show_placement` prints the
device mesh and the tensor placement of every parameter and stops before the run.

#### 3.2.1 The `Parallelism`

`parallel.resolve` turns the flags and the devices of the run into one object, the `Parallelism`
(5.1), which holds the degrees. It derives the degree of FSDP,
`devices / (data_parallel × tensor_parallel)`, and refuses devices that the degrees do not divide
and, in the first version, DP and FSDP both above 1. A builder and the layout read the
`Parallelism`, and no flag of parallelism (5.2, 5.3).

#### 3.2.2 The device mesh

The device mesh is a `jax.sharding.Mesh` over the devices of the run, with the axes `data` and
`tensor`, in that order, so that neighbouring devices share the layers. `parallel.resolve` builds
it from the degrees and keeps it in the `Parallelism`. A user writes none.

- **`--tensor_parallel=N`** is the size of the `tensor` axis, 1 without the flag.
- **The `data` axis** has `data_parallel × fsdp_parallel` devices. One of the two degrees is 1 in
  the first version, so DP and FSDP share the axis. Hybrid sharding will split it in two (6.1).

```
8 GPUs = 4 along data × 2 along tensor

            tensor ->
  data    GPU 0  GPU 1
    |     GPU 2  GPU 3
          GPU 4  GPU 5
          GPU 6  GPU 7
```

#### 3.2.3 The tensor placement

A tensor placement says along which axis of the device mesh each dimension of a tensor is sharded,
as a `PartitionSpec`. A user writes none, and neither does a model: a model names the dimensions
of its parameters, and one rule derives the tensor placement from the names (3.3).

- **The batch** is sharded on its batch dimension along `data`, under DP and under FSDP.
- **DP:** the parameters and the optimizer state are replicated, a copy on each device along
  `data`.
- **FSDP,** the default: they are sharded along `data`.
- **TP:** the dimensions a model names `heads`, `kv_heads`, `mlp` or `vocab` are sharded along
  `tensor` as well.

A checkpoint is not tied to the degrees. Restoring places the parameters and the optimizer state
on the tensor placements of the current run.

#### 3.2.4 The program

The program is one `jax.jit` step that takes and returns the parameters and the optimizer state in
these tensor placements. Every axis of the device mesh is `AxisType.Auto`: Shardy propagates the
tensor placements to every other tensor, and XLA inserts the communication. A model calls no
collective. An operator kernel of `jax_titan.ops` is the exception, and brings its own rule of
partitioning.

Left to the compiler, by strategy:

- **DP:** every gradient reduced along `data`.
- **FSDP:** a weight gathered before its use, and its gradient reduced back into slices.
- **TP:** the reductions along `tensor` inside every layer.

### 3.3 A model's part: logical axes

A logical axis is the name a model gives to a dimension of a parameter, such as `embed` or `heads`.
The flags name no tensor: one rule reads these names and chooses, for each dimension, the axis of
the device mesh it is sharded along.

| Who | Does what | Code |
|---|---|---|
| **The model** | names the dimensions of every parameter, one entry each: a name, or `None`. A name says what the dimension is, and nothing of a strategy | `logical_axes` (1.3) |
| **The rule** | chooses by the names the axis of the device mesh for each dimension, as a `PartitionSpec` | `parallel.tree_specs` |
| **The layout** | places the parameters and the optimizer state by it, and gives it to the step as the tensor placement it takes and returns | `trainer/layout.py` (5.3) |

The rule:

| Axis of the device mesh | The dimension sharded along it | When |
|---|---|---|
| `tensor` | the first one named `heads`, `kv_heads`, `mlp` or `vocab` | TP: `--tensor_parallel` above 1 |
| `data` | the first other one that the degree divides, whatever its name, but never one named `layers`, which the model scans over | FSDP: its degree above 1 |

The rule reads these five names, and every other name is for the reader. One parameter of the
command of 3.2, Llama 3.1 8B on 8 GPUs with `--tensor_parallel=2`:

```
parameter           layers/wq                  [32, 4096, 4096]
logical axes        (layers, embed, heads)
TP                  heads   -> tensor, of 2    the first of the four names
FSDP                embed   -> data, of 4      the first other one; layers is never sharded
tensor placement    P(None, "data", "tensor")
on each GPU         [32, 1024, 2048]
```

The other tensors:

- **The optimizer state** follows its parameter, by the same names.
- **The batch:** its builder gives the tensor placement, the batch dimension along `data`.
- **The activations and the gradients** have no names, and the compiler derives their tensor
  placement (3.2.4). One constraint, `parallelism.constrain`, keeps an activation in the batch's
  tensor placement where a model applies it, so that under FSDP the weights are gathered and not
  the activations.

What a model gives. The contract (1.3) keeps its members.

| For | The model gives |
|---|---|
| DP | nothing |
| FSDP | `layers` on a dimension it scans over, which stays unsharded |
| TP | `heads`, `kv_heads`, `mlp` or `vocab` on the dimensions to shard |

- **A model steers a single parameter by the names it gives.** Llama names its input embedding
  `vocab_in` and not `vocab`, so TP does not shard it.
- **FSDP reads no name but `layers`,** so a model that names nothing else takes it too.
- **TP is for a model that has run with it,** which its builder says (5.2). The builder also
  checks the degree against the model's configuration, since a name does not say how many units a
  dimension holds: `heads` names a dimension of heads times their width, so the rule cannot tell
  whether a degree splits a head.

Which model takes what is in 5.4.

In `jax_titan.parallel`, with no change to a model:

- **A degree of TP that does not divide a dimension named for it is refused,** and not passed
  over.
- **The rule is written as the table above,** `parallel.RULE`, so that a further strategy is a
  further row.
- **The contract's documentation names the five logical axes** the rule reads.
- **A run reports the parameters that FSDP left unsharded,** and their size: a parameter that
  its model gives no names for, or that the degree divides on no dimension, stays a copy on each
  device.

Logical axes come from Flax. MaxText uses them with a table of rules that a user edits, where
JAX-Titan has one fixed rule (6.1).

## 4. MPMD: PP

PP cuts the layers of the model into stages and runs each stage on a device mesh
of its own: the MPMD form. It is no further axis. Every device mesh carries the whole
configuration of section 3, and this section has only what a pipeline adds. The step becomes one
Shardy MPMD program.

This section asks nothing new of the stack. Shardy MPMD provides the stages on their device
meshes, the calls of the microbatches, the schedules and the transfers; the reduction of gradients
once per step is JAX-Titan's own, built on top from a copy of the parameters for each device
(4.2.4). All of it has run through the trainer of `main`, with FSDP or with TP inside the stages
([../pipelines.md](../pipelines.md)), on JAX, XLA and Shardy at fixed revisions with three patches
to jaxlib and Shardy that are not upstream yet
([third_party/patches](../../third_party/patches/README.md)).

### 4.1 The flags

| Flag | Default | What it sets | TorchTitan |
|---|---|---|---|
| `--pipeline_parallel=N` | 1 | **PP:** N device meshes run the model as a pipeline | `pipeline_parallel_degree` |
| `--num_stages` | `--pipeline_parallel` | the stages the model is cut into, a multiple of N. More than one stage per device mesh is for the circular schedules | |
| `--stage_layers` | an even split | the layers of each stage | |
| `--microbatches` | 8 | the microbatches of a step, which go through the stages one after another | `num_pp_microbatches` |
| `--schedule` | `ZERO_BUBBLE_H1` | the order of the microbatches' forward and backward passes, a name of Shardy's registry | `pipeline_parallel_schedule`, `1F1B` by default |
| `--reduce_grads` | by the model | when a stage reduces its gradients across its `data` axis: `microbatch` or `step` (4.2.4) | |

- **The devices** are `pipeline_parallel × data_parallel × fsdp_parallel × tensor_parallel`, and
  the degree of FSDP is still the one derived.
- **A microbatch** is sharded along `data`, so `--microbatch_size` is a multiple of that axis's
  size.
- `--per_device` and `--mpmd_options` stay as they are.

On 8 GPUs, after `python -m jax_titan.trainer.train --model=llama3.1-8b`:

| Flags | PP × DP × FSDP × TP | Device meshes |
|---|---|---|
| `--pipeline_parallel=2` | 2 × 1 × 4 × 1 | two of 4, with FSDP inside each |
| `--pipeline_parallel=2 --data_parallel=4` | 2 × 4 × 1 × 1 | two of 4, with DP inside each |
| `--pipeline_parallel=2 --tensor_parallel=2` | 2 × 1 × 2 × 2 | two of 2 × 2 |
| `--pipeline_parallel=2 --num_stages=4 --schedule=CIRCULAR` | 2 × 1 × 4 × 1 | two of 4, two stages on each |
| `--num_stages=2` | 1 × 1 × 8 × 1 | one of 8, both stages on it: no pipeline |

### 4.2 From the flags to the program

A pipeline goes through the four steps of 3.2 and adds to each, one subsection each below. One
command, down to the program, where `mpmd` is Shardy's module and `jt_mpmd` is `jax_titan.mpmd`:

```
flags           --model=llama3.1-8b --pipeline_parallel=2      on 8 GPUs, 8 microbatches of 4 sequences
Parallelism     pipeline_parallel=2, data_parallel=1, fsdp_parallel=4, tensor_parallel=1,
                num_stages=2, schedule="ZERO_BUBBLE_H1", reduce_grads="step"
device meshes   mesh0 = GPUs 0-3, mesh1 = GPUs 4-7, each 4 along data and 1 along tensor
model           llama.Model(cfg, num_stages=2): 16 layers a stage, embed on stage 0, lm_head on stage 1
parameters      layers/wq   [16, 4096, 4096]   (layers, embed, heads)   P(None, "data")   on its stage's device mesh
                embed       [128256, 4096]     (vocab_in, embed)        P("data")         on mesh0
                lm_head     [4096, 128256]     (embed, vocab)           P("data")         on mesh1
batch           tokens      [8, 4, 2048]                                P(None, "data")   on mesh0, targets on mesh1
step            mpmd.jit(jt_mpmd.make_train_step(model.stage_fns(), optimizer, ...),
                         jt_mpmd.make_config({"mesh0": mesh0, "mesh1": mesh1}, "ZERO_BUBBLE_H1", ...),
                         in_shardings=..., out_shardings=...)
left to the     Shardy MPMD: the fragments of 2 stages and 8 microbatches in the schedule's order, and
compiler        the transfers of the activations and of their gradients between mesh0 and mesh1
                Shardy and XLA, in each device mesh: what section 3 leaves to them
```

#### 4.2.1 The `Parallelism`

The `Parallelism` also holds the number of device meshes, the stages and the layers of each, the
schedule and the time of the reduction (5.1). `parallel.resolve` derives the degree of FSDP from
what the others leave: `devices / (pipeline_parallel × data_parallel × tensor_parallel)`.

#### 4.2.2 The device meshes

`parallel.resolve` builds the device meshes, `mesh0`, `mesh1` and so on, each over the next
`data_parallel × fsdp_parallel × tensor_parallel` devices. All have one shape and the
configuration of section 3. Shardy MPMD assumes as much: it partitions every stage against one
representative mesh.

- **`--pipeline_parallel=N`** is the number of device meshes.
- **`--num_stages`:** stage `i` runs on device mesh `i % N`, so with more stages than device
  meshes several stages run on each.

```
8 GPUs = 2 device meshes, each 2 along data and 2 along tensor

               mesh0                 mesh1
               tensor ->             tensor ->
  data      GPU 0  GPU 1          GPU 4  GPU 5
    |       GPU 2  GPU 3          GPU 6  GPU 7
```

#### 4.2.3 The tensor placement

The rule of 3.3 places every stage's parameters and optimizer state on that stage's device mesh,
and the layout initializes them there (5.3). The inputs are placed on the first device mesh and
the targets on the last.

A checkpoint is tied to the stages and to the layers of each, and to nothing else of the
`Parallelism`: a run resumes with other degrees, and with or without a pipeline over the same
stages. Its record holds the number of parameters of each stage, which a run checks before it
restores anything. A checkpoint of `main` also tells a pipeline from none, and a tool converts it
(7).

#### 4.2.4 The program

The program is one Shardy MPMD program. Every stage is a named computation on its device mesh, and
every microbatch a call of the stages with its own counter. The gradient norm is one norm over all
stages, and every stage updates its own parameters with it.

Left to Shardy MPMD:

- **The fragments.** It cuts the step into them, each a stage's forward or backward pass for one
  microbatch, or a part of one.
- **Their order,** by the schedule that `--schedule` names.
- **The transfers between device meshes:** the activations forward, and their gradients back.

Inside each device mesh, Shardy and XLA do what section 3 leaves to them.

**When gradients are reduced.** A step runs many microbatches, and one flag says when a stage
reduces its gradients across its `data` axis:

| `--reduce_grads` | The gradient of a weight | A weight under FSDP |
|---|---|---|
| `microbatch` | reduced in the backward pass of every microbatch | gathered in every pass that uses it |
| `step` | kept by each device until the last microbatch, then reduced once | gathered once in a step, and kept for it |

- **With `step`** the program holds a copy of a stage's parameters for each device of its `data`
  axis.
- **The default goes by the model,** as on `main`: `step` for a model that takes it (5.4), and
  `microbatch` for the others. `step` is what TorchTitan and Megatron-LM do by default.
- **`step` was the faster where both were measured,** and held more memory. With FSDP inside the
  stages of Llama 3.1 8B, [../pipelines.md](../pipelines.md) has 1.528 s a step at 141 to 143 GiB
  per GPU with `step` under zero-bubble H1, and 2.550 s at 43 to 47 GiB with `microbatch` under
  1F1B.

**Stages without a pipeline.** `--num_stages=N` alone holds the parameters stage by stage in one
`jax.jit` program on one device mesh. It trains the same stages on the same weights and batches,
and is the reference a pipeline is tested against.

### 4.3 A model's part: stages

| For | The model gives | Through |
|---|---|---|
| a pipeline | its layers cut into stages, with a parameter tree and a function for each | its class takes the number of stages and the layers of each; `init`, `abstract`, `stage_fns` |
| `--reduce_grads=step` | stage functions that take and return one array and run on one device's slice of a microbatch, and no frozen parameter | its stage functions |

Llama as the example. Its functions take a stage (2.1), and its class the count:

```python
# jax_titan/models/llama.py
class Model:
  def __init__(self, config, *, num_stages=1, layers=None, dtype=jnp.bfloat16, remat=True,
               constrain=None):
    self.config, self.num_stages = config, num_stages
    self.layers = stage_layer_counts(config, num_stages, layers)   # decoder layers of each stage
    ...

  def init(self, seed=0):                         # every stage draws its own layers, in plain JAX
    key = jax.random.key(seed)
    return tuple(init_stage_params(self.config, key, i, self.num_stages, self.layers)
                 for i in range(self.num_stages))

  def abstract(self, seed=0): ...                 # the shapes of init(seed)

  def stage_fns(self):                            # stage 0 embeds; the last has the head and the loss
    return [functools.partial(stage_forward, cfg=self.config, stage=i,
                              num_stages=self.num_stages, ...)
            for i in range(self.num_stages)]

  def merge(self, stage_params): ...              # for --save_params: joined on the host, as one stage

def init_stage_params(cfg, key, stage, num_stages, layers=None) -> dict:
  ...                                             # parameter i of layer l of the whole model: fold_in(ks[i], l)
```

- **A layer draws its weights from the seed and from its index in the whole model.** A stage
  draws only its own layers, so no whole model is made first, and a seed gives the same weights
  for every cut. `main` drew every stage's weights from a key of its own, so a seed gave other
  weights for another cut. The weights of a seed are not those of `main`, with one stage too.
- `init` is plain JAX, so that the layout can run it for a stage on that stage's device mesh
  (5.3).
- Ideogram 4 and Command A+ have these members, and draw their layers the same way.

Which model takes a pipeline is in 5.4.

## 5. Models and parallelism together

Sections 1 and 2 have the model, and sections 3 and 4 the `Parallelism`. The trainer puts the two
together, and each of the three owns one thing:

| | Owns | Code |
|---|---|---|
| **Model** | what can be made parallel: the logical axes of its parameters, and the stages it can be cut into | `jax_titan/models`, read through the contract (1.3) |
| **Parallelism** | what the run asks for: the degrees, the device meshes, the stages, the schedule | `jax_titan/parallel` |
| **Layout** | the two put together: the tensor placement of the parameters and the optimizer state, and the step | `jax_titan/trainer/layout.py` |

One command, from the flags to the layout:

```
command        --model=llama3.1-8b --pipeline_parallel=2 --tensor_parallel=2        on 8 GPUs
Parallelism    pipeline_parallel=2, data_parallel=1, fsdp_parallel=2, tensor_parallel=2,
               num_stages=2
builder        _llama names all four: stages, FSDP inside a pipeline, TP, the reduction once
               per step, so reduce_grads="step". 2 divides the 32 query heads, the 8 KV heads,
               the 14336 columns of the MLP and the 128256 tokens of the vocabulary
model          llama.Model(cfg, num_stages=2, constrain=parallelism.constrain): 16 layers a stage
layout         mpmd_layout: the parameters of stage i on device mesh i, by the rule of 3.3;
               the step is one Shardy MPMD program
```

The three subsections below take the `Parallelism`, the builder and the layout in turn, and 5.4
has which model takes what.

### 5.1 The `Parallelism`

**Pattern:** value object.

A `Parallelism` is what the flags and the devices of a run come to (3.2.1, 4.2.1).

```python
# jax_titan/parallel/parallelism.py
@dataclasses.dataclass(frozen=True)
class Parallelism:
  devices: tuple                # the devices of the run, in the order of the device meshes
  pipeline_parallel: int        # PP: device meshes
  data_parallel: int            # DP: devices that each hold a copy of the parameters
  fsdp_parallel: int            # FSDP: devices that hold the parameters sharded across them
  tensor_parallel: int          # TP: the size of the tensor axis of each device mesh
  num_stages: int               # stages of the model, a multiple of pipeline_parallel
  stage_layers: tuple | None    # layers of each stage, or None for the model's even split
  schedule: str                 # the pipeline schedule
  reduce_grads: str | None      # "microbatch" or "step"; None until a builder settles it
  per_device: str               # "vmap" or "shard_map"
  mpmd_options: tuple           # Shardy MPMD's options, as pairs
  meshes: tuple                 # the device meshes, jax.sharding.Mesh, one per pipeline_parallel

  @property
  def data_axis_size(self) -> int: ...      # data_parallel * fsdp_parallel, which a batch divides
  @property
  def reduces_per_step(self) -> bool: ...   # a pipeline whose stages reduce once per step

  def constrain(self, x): ...   # keeps an activation in the batch's tensor placement (3.3)
  def describe(self) -> str: ...            # one line for a run's log

def resolve(devices, *, pipeline_parallel=1, data_parallel=1, fsdp_parallel=None,
            tensor_parallel=1, num_stages=None, stage_layers=None, schedule="ZERO_BUBBLE_H1",
            reduce_grads=None, per_device="vmap", mpmd_options=()) -> Parallelism:
  ...                           # derives fsdp_parallel, builds the device meshes
```

`jax_titan.parallel` names no model and reads no flag.

### 5.2 The builder

`build` resolves the `Parallelism` once and gives it to the builder. A builder reads it, and no
flag of parallelism. It says what its model takes, makes the model for the `Parallelism`, and
gives both to the layout.

```python
# jax_titan/trainer/builders.py
def build(args, devices, make_optimizer) -> tuple[Layout, Workload]:
  parallelism = parallel.resolve(
      devices, pipeline_parallel=args.pipeline_parallel, data_parallel=args.data_parallel,
      fsdp_parallel=args.fsdp_parallel, tensor_parallel=args.tensor_parallel,
      num_stages=args.num_stages, stage_layers=_stage_layers(args), schedule=args.schedule,
      reduce_grads=args.reduce_grads, per_device=args.per_device,
      mpmd_options=_mpmd_options(args))
  ...                                             # the batch divides along the data axis
  return BUILDERS[models.module_of(args.model)](args, parallelism, make_optimizer)

def _llama(args, parallelism, make_optimizer):
  parallelism = _takes(args.model, parallelism, "stages", "pipeline_fsdp", "tensor_parallel",
                       "reduce_per_step")
  cfg = config.resolve(llama, args.model, overrides=_overrides(args))
  _divides(args.model, parallelism.tensor_parallel, query_heads=cfg.num_query_heads,
           kv_heads=cfg.num_kv_heads, mlp_columns=cfg.mlp_dim, vocabulary_tokens=cfg.vocab_size)
  _needs_own_tokens(args, cfg.vocab_size)
  model = llama.Model(cfg, num_stages=parallelism.num_stages, layers=parallelism.stage_layers,
                      dtype=_dtype(args), remat=args.remat, constrain=parallelism.constrain)
  tokens, split_batch = ...                       # the specification and the split of a step's token windows
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch)
  work = Workload(num_params=cfg.num_params(), tokens_per_step=..., flops_per_step=...,
                  vocab_size=cfg.vocab_size, hardware_flops_per_step=...)
  return layout, work
```

- **`_takes` names what a model has been run with,** beyond DP and FSDP on one device mesh: more
  than one stage, FSDP inside a pipeline, TP, the reduction once per step. It refuses a
  `Parallelism` that asks for anything else, in one wording, and settles the default of
  `reduce_grads`.
- **`_divides`** refuses a degree of TP that does not divide the counts of the configuration,
  which the logical axes do not carry (3.3).

The builders of the other models, by what differs:

```python
def _ideogram(args, parallelism, make_optimizer, adapter=False):    # _command_a alike
  parallelism = _takes(args.model, parallelism, "stages")           # a pipeline, with DP inside
  ...
  constrain = parallelism.constrain if parallelism.fsdp_parallel > 1 else None
  model = ideogram.Model(cfg, num_stages=parallelism.num_stages, blocks=parallelism.stage_layers,
                         dtype=_dtype(args), remat=args.remat, constrain=constrain)

def _flux(args, parallelism, make_optimizer):
  parallelism = _takes(args.model, parallelism)                     # DP and FSDP alone
  ...

def _maxtext(args, parallelism, make_optimizer):
  parallelism = _takes(args.model, parallelism)                     # DP and FSDP alone
  ...
  mesh = mt.mesh(cfg, parallelism.devices)                          # MaxText's axis names
  model = mt.AdapterModel(_adapter_config(args, "maxtext"), cfg, mesh,
                          attention=_routed_attention(), fsdp=parallelism.fsdp_parallel > 1)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch, mesh=mesh)
```

- **The builder of a model without stages names nothing,** as FLUX.1's and MaxText's.
- **Ideogram 4, Command A+ and FLUX.1 take the constraint under FSDP alone,** where it is needed,
  and Llama always, as each did before: their steps under DP stay the programs they were.
- **An adapter model can bring a device mesh,** as MaxText's does, under MaxText's own axis names.
  Its builder builds it over `parallelism.devices` and gives it to the model and to `make_layout`.
  No other builder makes a device mesh.

### 5.3 The layout

`make_layout` is the one entry of `trainer/layout.py`: `spmd_layout` without a pipeline, and
`mpmd_layout` with one.

```python
# jax_titan/trainer/layout.py
def make_layout(args, parallelism, model, optimizer, inputs, targets, split_batch,
                mesh=None) -> Layout:
  if parallelism.pipeline_parallel == 1:
    return spmd_layout(args, parallelism, model, optimizer, inputs, targets, split_batch, mesh)
  return mpmd_layout(args, parallelism, model, optimizer, inputs, targets, split_batch)
```

A layout function reads the model through the contract (1.3), and everything else from the
`Parallelism`:

| From the model | From the `Parallelism` | The layout makes |
|---|---|---|
| `abstract`, the shapes of every stage's parameters, and `logical_axes`, their names | the device meshes and the degrees | the tensor placement of every stage's parameters and optimizer state, by the rule (3.3) |
| `init`, or `load` or `place` with `--init_from` | | the parameters, on those tensor placements |
| `stage_fns` | the schedule, the time of the reduction, `per_device` | the step: one `jax.jit` program (3.2.4) or one Shardy MPMD program (4.2.4) |

- **Both layout functions call the rule for every stage,** whatever the degrees.
- **The layout initializes a stage on its device mesh.** It compiles a JAX-Titan model's `init`
  with that stage's tensor placements as the outputs. A stage draws its own layers alone (4.3),
  so its initializer computes no parameter of another stage, and no device holds more than its
  share: on 8 GPUs, for Llama 3.1 8B, Ideogram 4 and FLUX.1 with and without a pipeline, the peak
  of every GPU after `init` is what the state holds on it. An adapter model is initialized by its
  library, and its parameters are then placed.
- **A value can differ in its last bit between two tensor placements:** an initializer compiled
  for another placement gives a few such values. `init` in plain JAX gives one set of weights for
  every cut, bit for bit.
- **The layout carries its `Parallelism`,** `Layout.parallelism`, which a run prints and records.

### 5.4 The strategies each model takes

A model takes what it has been run with, which is what its builder names (5.2).

| Model | DP or FSDP, no pipeline | TP | PP | FSDP inside a pipeline | `--reduce_grads=step` |
|---|---|---|---|---|---|
| Llama | yes | yes | yes | yes | yes |
| Ideogram 4 | yes | no; it names `heads` and `mlp` | yes | no | no: several tensors cross its stage boundary |
| Command A+ | yes | no; it names the four | yes, with its embedding frozen | no | no: frozen parameters |
| FLUX.1 | yes | no: it names `layers` alone | no: one stage | | |
| an adapter model | yes | no | no | | |
| `maxdiffusion:ideogram4` | yes | no | yes: the one adapter model with stages keeps its pipeline | no | no |

- **FSDP inside a pipeline is new for every model but Llama.** With FSDP the default, a pipeline
  of Ideogram 4, of Command A+ or of `maxdiffusion:ideogram4` asks for it, and is refused until
  the model has run with it. `--data_parallel` with the devices of one device mesh gives these
  models their pipeline, with DP inside.

Five commands on 8 GPUs, after `python -m jax_titan.trainer.train`:

| Command | What runs |
|---|---|
| `--model=llama3.1-8b --pipeline_parallel=2 --tensor_parallel=2` | a pipeline of two device meshes, each 2 along `data` and 2 along `tensor`, with FSDP inside and gradients reduced once per step |
| `--model=ideogram4 --pipeline_parallel=2 --data_parallel=4` | a pipeline of two device meshes of 4, with DP inside and gradients reduced in every microbatch |
| `--model=ideogram4 --pipeline_parallel=2` | refused: `ideogram4 has not run with FSDP inside a pipeline: write --data_parallel=4` |
| `--model=maxtext:llama3.1-8b` | FSDP over the 8 devices, on MaxText's own device mesh |
| `--model=flux-dev --tensor_parallel=2` | refused: `flux-dev has not run with TP` |

## 6. Limits and open choices

### 6.1 Limits

Left out of the first version:

- **Runs across nodes,** and a degree per interconnect.
- **Sequence, context and expert parallelism.** Each is one more axis.
- **Hybrid sharding,** DP and FSDP both above 1. The flags and the `Parallelism` can say it (3.1),
  and a run that asks for it is refused. It splits the `data` axis in two, which issue #62 plans
  for runs across nodes.
- **TP and PP for an adapter model.** It takes DP and FSDP alone, and no pipeline but that of
  `maxdiffusion:ideogram4` (5.4).
- **Rules written by the user** for the tensor placement, such as MaxText's
  `logical_axis_rules`. The rule is fixed (3.3).
- **Logical axes for activations.** Sequence and context parallelism will need them, where a
  model constrains an activation.
- **Preparing a model apart from its training.** A builder makes the model and its training
  workload in one function (1.2), and says what its model takes as the arguments of a call
  (5.2). A function that prepares a model alone, for supervised fine-tuning or reinforcement
  learning to use, and a table of what each model takes, which a tool can read without a builder,
  come after this pull request (7).

Two limits of the evidence:

- **No compiled step was read** for which collectives XLA issues, or for when it frees a gathered
  weight.
- **The measurements** cited are those of [../pipelines.md](../pipelines.md), taken with the
  trainer of `main`, whose steps this trainer compiles unchanged (7).

### 6.2 Open choices

Each is held one way in the design, and a reviewer may want it the other way:

- **The default of `--reduce_grads` goes by the model:** once per step for a model that takes it,
  in every microbatch for the others (4.2.4).
- **The names of the flags** are today's where one exists, and long (3.1, 4.1).
- **A degree of TP is checked by a model's builder** against its configuration, and not through a
  new member of the contract (3.3).
- **`maxdiffusion:ideogram4` keeps its pipeline,** the one adapter model with stages (5.4).

## 7. The pull request and issue #58

**The pull request.** One pull request holds the whole of this document. The two halves depend on
each other, and `main` never has one of them without the other. What changes for a user:

| Half | Sections | For a user |
|---|---|---|
| Models | 1 and 2 | the run options `--dtype`, `--freeze`, `--image_tiles`, `--timestep_mean` and `--timestep_std` as flags of their own; a checkpoint records the model's configuration, and a run with another one does not resume from it |
| Parallelism | 3 to 5 | the flags of 3.1 and 4.1 in place of `--parallel`, `--stage_fsdp` and `--stages_per_mesh`. With no flag a run is FSDP on one device mesh, where today's default is a pipeline of two stages. Llama's pipeline, with tensor parallelism, FSDP inside stages and the reduction of gradients once per step, runs through the layout functions of every model. A degree of tensor parallelism that a model does not take is refused, a run reports the parameters that FSDP left unsharded, and `--show_placement` is new. A seed gives other initial weights than before, the same for every cut of the model |

`python -m jax_titan.trainer.train --help` lists the flags. The generation commands move with
their models into packages: `python -m jax_titan.models.ideogram.generate` and
`python -m jax_titan.models.command_a.generate`.

**Compatibility with `main`.** For the runs of today, Llama's pipeline first:

- **Llama's pipeline is never missing on `main`:** both halves are in the one pull request.
- **A checkpoint of `main` is converted once, by a tool,** and the trainer reads the new form
  alone. A checkpoint holds one tree for each stage already, so its arrays stay and the tool
  rewrites its record (4.2.3). Llama without a pipeline is the exception: its checkpoint holds
  one tree for the whole model, which becomes its one stage. The tool refuses a checkpoint
  whose frozen parameters came from a seed: it does not hold them, and a seed gives other
  weights now.
- **A command of today has a translation that trains the same.** The flags and the defaults
  change (3.1, 4.1), and the documentation has the table from today's commands to the new ones.
  The pull request is accepted when a command of today and its translation compile the same
  step: the lowered programs are compared, and a difference is explained before the merge.

The last two were checked with Llama 3.1 8B on 8 GPUs. Eleven commands of `main` and their
translations compile the same step, every module of it the same text once names and source
locations are removed, and run at the same speed and peak memory. From one checkpoint of `main`,
`main` and this trainer, which reads it converted, have the same loss to the last bit on the first
step and to five digits ten steps later, with a pipeline and without one.

**Issue #58.** The issue asks for one way to prepare a model for the trainer, and keeps the
execution layout outside it. Sections 1 and 2 answer its model side with what the code already
had: the contract as a type and tables of names in place of a chain of `if`s. They do not take the
issue's classes, its facade, its `PreparedModel` and its capabilities object: the model contract
(1.3) is what a prepared model is, and 1.1 lists what is left out. Two things the issue asks for
are accepted and come after this pull request (6.1): a function that prepares a model apart
from its training workload, where a builder does both today, and what each model takes as a table
that is read without a builder. Sections 3 to 5 are the execution layout. They keep the three
things the issue asks of it: the tensor placement inside a stage comes from a model's logical
axes, the number of stages and the number of device meshes stay apart, and the same stages without
a pipeline stay the reference for a pipeline.
