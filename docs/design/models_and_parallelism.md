# RFC: models and parallelism

How a model is defined, how it gets into the trainer, and how a run is made parallel.

## Summary

- **Models, sections 1 and 2.** A model is a module with a frozen configuration and a class that
  meets one contract. A builder per model gives it to the trainer, and one table ties the names of
  `--model` to the modules. The code implements this, and
  [../adding_a_model.md](../adding_a_model.md) has the steps for a new model.
- **Parallelism, sections 3 and 4.** A user writes strategies and their degrees. JAX-Titan builds
  the device meshes from the degrees, writes the tensor placement of the training state from the
  model's logical axes, and compiles the step as one program: `jax.jit` without a pipeline, Shardy
  MPMD with one. This is a proposal, which the code does not implement yet.
  `python -m jax_titan.trainer.train --help` has the flags of today, and
  [../pipelines.md](../pipelines.md) the schedules and the measurements, which were taken with the
  trainer of `main`.

**Scope of the parallelism half.** One node. Data parallelism, FSDP, tensor parallelism and
pipeline parallelism, and their combinations, for JAX-Titan's own models. A model of another
repository takes data parallelism and FSDP. 3.1 lists what is left out.

**Issue #58.** The issue asks for one way to prepare a model for the trainer, and keeps the
execution layout outside it. Sections 1 and 2 answer its model side with what the code already
had: the contract as a type and tables of names in place of a chain of `if`s. They do not take the
issue's facade, its `PreparedModel` or its capabilities object: a builder per model does that
work, and 1.1 lists what is left out. Sections 3 and 4 are the execution layout. They keep the
three things the issue asks of it: the tensor placement inside a stage comes from a model's
logical axes, the number of stages and the number of device meshes stay apart, and the same stages
without a pipeline stay the reference for a pipeline.

**Pull requests.** The work is one draft until both halves are verified, and is then split:

| Pull request | Holds | For a user |
|---|---|---|
| Models | sections 1 and 2, and their code | the run options `--dtype`, `--freeze`, `--image_tiles`, `--timestep_mean` and `--timestep_std` as flags of their own; a checkpoint records the model's configuration, and a run with another one does not resume from it. Llama trains as one stage here: its pipeline, which `main` has, returns with the other pull request. Every other model compiles the step it compiled before, but for one default: without a pipeline `--num_stages` is 1 for every model |
| Parallelism | sections 3 and 4, and their code | the flags of 3.1 in place of `--parallel`, `--stage_fsdp` and `--stages_per_mesh`. With no flag a run is FSDP on one device mesh, where today's default is a pipeline of two stages. Llama's pipeline, tensor parallelism, FSDP inside stages and the reduction of gradients once per step run through the trainer again. A degree of tensor parallelism that a model does not take is refused, and `--show_placement` is new |

**Open choices.** Each is held one way in the proposal, and a reviewer may want it the other way:

- **One data axis with a policy.** DP and FSDP are one axis, with FSDP the default. TorchTitan and
  MaxText give each a degree of its own (3.1).
- **The default of `--reduce_grads` goes by the model:** once per step for a model that takes it,
  in every microbatch for the others (3.6).
- **The names of the flags** are today's where one exists, and long (3.1).
- **A degree of tensor parallelism is checked by a model's builder** against its configuration,
  and not through a new member of the contract (3.3).
- **`maxdiffusion:ideogram4` keeps its pipeline,** the one adapter model with stages (3.8).

## Overview

A run names a model and the parallelism it asks for. The model says what can be made parallel, and
the `Parallelism` what the run asks for. The trainer puts the two together in a `Layout`: the
training state as it is placed on the devices, and the function that runs one training step. The
dashed box is the proposal of section 3.

<p align="center">
  <img src="../images/models_and_parallelism.png" width="760" alt="Overview of the design. The JAX-Titan trainer takes a model's name and the flags of parallelism. The model, a JAX-Titan model or an adapter model behind one contract of parameters, stage functions and logical axes, says what can be made parallel. The Parallelism, which is proposed, says what the run asks for: DP, FSDP, TP and PP as degrees, stages and meshes. The two meet in the placed state and the training step, the Layout of the code. The step is one program of JAX JIT or Shardy MPMD, which XLA, IFRT and ROCm run.">
</p>

Section 1 has the model and its contract (1.3), and section 3 the way from what a user writes to
the program, with the `Parallelism` in 3.7.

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
def _llama(args, devices, make_optimizer) -> tuple[Layout, Workload]: ...
```

| | | What it is |
|---|---|---|
| in | `args` | every flag of the run |
| in | `devices` | the devices of the run, `jax.devices()` |
| in | `make_optimizer` | the trainer's function: `make_optimizer(decays)` gives the optimizer |
| out | `Layout` | how the training state is placed and stepped: `init`, `abstract_state`, `step`, `input_spec`, `target_spec`, `put_batch`, `structure`, `placement`, `eval_step`, `export`, `frozen` |
| out | `Workload` | what one step processes: `num_params`, `tokens_per_step`, `flops_per_step`, `hardware_flops_per_step`, `vocab_size`, `next_batch`, `data` |

`Layout` and `Workload` are the dataclasses of `trainer/layout.py`, as today but for one new field,
the model's `config` on `Layout` (1.4).

The model object is not returned. A builder makes the model and gives it to a layout function of
the trainer, `spmd_layout` or `mpmd_layout`, which reads it through the contract (1.3) and closes
it into the `Layout`. The trainer's loop holds a `Layout` and a `Workload`, and no model.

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
  ...                                   # the checks that name no model, as today
  return BUILDERS[models.module_of(args.model)](args, devices, make_optimizer)
```

Adding a model is its module, one builder, and its names in the table of names (1.5).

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
  own configuration, which stays inside the adapter.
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

- **The trainer** has one builder per module of this table (`BUILDERS`, 1.2). Planning and the
  other tools look a name up in the same table.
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
    layout.py                Layout, Workload, spmd_layout, mpmd_layout: moved from adapters.py as they are
```

- A model becomes a package once it has more than its definition: published weights, generation.
- The class is `Model` in a JAX-Titan model's module (`llama.Model`) and `AdapterModel` in an
  adapter's (`mt.AdapterModel`), beside `AdapterConfig`. A configuration class is `<Name>Config`.

## 2. Models: examples

Each example is today's code with the changes of section 1; `...` stands for what is left out.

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

def init_stage_params(cfg, key, stage, num_stages) -> dict: ...   # fp32 parameters of one stage
def logical_axes(path, leaf): ...
def decays(path, leaf) -> bool:
  return path[-1].key not in ("attn_norm", "mlp_norm", "final_norm")
def stage_forward(params, inputs, targets, *, cfg, stage, num_stages, remat, constrain, compute_dtype):
  ...                                             # the last stage returns losses.cross_entropy(logits, targets)


class Model:
  logical_axes = staticmethod(logical_axes)
  decays = staticmethod(decays)

  def __init__(self, config, *, dtype=jnp.bfloat16, remat=True, constrain=None):
    self.config, self.dtype, self._remat, self._constrain = config, dtype, remat, constrain

  def init(self, seed=0):
    return (jax.jit(lambda key: init_stage_params(self.config, key, 0, 1))(jax.random.key(seed)),)

  def abstract(self, seed=0):
    return (jax.eval_shape(lambda: init_stage_params(self.config, jax.random.key(seed), 0, 1)),)

  def stage_fns(self):
    return [functools.partial(stage_forward, cfg=self.config, stage=0, num_stages=1, remat=self._remat,
                              constrain=self._constrain, compute_dtype=self.dtype)]
```

`init_stage_params` and `stage_forward` keep their stage arguments: Llama runs as one stage until
its pipeline returns.

```python
# jax_titan/trainer/builders.py
def _llama(args, devices, make_optimizer):
  _one_stage(args, ops=True)                      # Llama has no pipeline yet
  cfg = config.resolve(llama, args.model, overrides=_overrides(args))
  _needs_own_tokens(args, cfg.vocab_size)
  mesh = _data_mesh(devices)
  model = llama.Model(cfg, dtype=_dtype(args), remat=args.remat,
                      constrain=_keep_batch_sharded(mesh))
  tokens, _ = _token_batches(args)                # the spec of a step's token windows
  layout = spmd_layout(args, mesh, model, make_optimizer(model.decays), tokens, tokens,
                       lambda batch: (batch[None, :, :-1], batch[None, :, 1:]))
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
def _maxtext(args, devices, make_optimizer):
  name = args.model.partition(":")[2]
  _one_stage(args, ops=True)
  overrides = {"remat_policy": "full", **_overrides(args), "max_target_length": args.seq_len}
  cfg = mt.config(name, **overrides)              # MaxText's own configuration
  _needs_own_tokens(args, cfg.vocab_size)
  mesh = mt.mesh(cfg, devices)                    # MaxText's own mesh
  model = mt.AdapterModel(AdapterConfig("maxtext", name, tuple(overrides.items())), cfg, mesh,
                          attention=_routed_attention(), fsdp=args.parallel == "fsdp")
  tokens, split_batch = _token_batches(args)
  layout = spmd_layout(args, mesh, model, make_optimizer(model.decays), tokens, tokens, split_batch)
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
def _maxdiffusion(args, devices, make_optimizer):
  name = args.model.partition(":")[2]
  _one_stage(args, ops=name not in md.WAN)
  kwargs = {"dtype": jnp.bfloat16, "weights_dtype": jnp.float32,
            "remat_policy": "FULL" if args.remat else "NONE", **_overrides(args)}
  mesh, fsdp = _data_mesh(devices), args.parallel == "fsdp"
  flux = md.transformer(name, **kwargs)           # Wan 2.1 goes through whole_wan in the same way
  model = md.whole_flux(AdapterConfig("maxdiffusion", name, tuple(kwargs.items())), flux, mesh,
                        fsdp=fsdp, attention=_routed_attention())
  batches, text_tokens = _flux_batches(args, in_channels=flux.in_channels, ...)
  inputs, targets = _batch_specs(batches)
  layout = spmd_layout(args, mesh, model, make_optimizer(model.decays), inputs, targets,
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
def _transformers(args, devices, make_optimizer):
  name, overrides = args.model.partition(":")[2], _overrides(args)
  _one_stage(args)
  cfg = hf.config(name, **overrides)              # refused unless its model type is verified
  vocab_size = hf.vocab_size(cfg)
  _needs_own_tokens(args, vocab_size)
  model = hf.causal_lm(AdapterConfig("transformers", name, tuple(overrides.items())), cfg,
                       seed=args.seed, dtype=_dtype(args), remat=args.remat,
                       init_from=args.init_from)
  tokens, split_batch = _token_batches(args)
  layout = spmd_layout(args, _data_mesh(devices), model, make_optimizer(model.decays),
                       tokens, tokens, split_batch)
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
def _diffusers(args, devices, make_optimizer):
  name, overrides = args.model.partition(":")[2], _overrides(args)
  _one_stage(args)
  cfg = hfd.config(name, **overrides)             # refused unless its class is verified
  model = hfd.denoiser(AdapterConfig("diffusers", name, tuple(overrides.items())), cfg,
                       seed=args.seed, dtype=_dtype(args), remat=args.remat)
  c = model.module.config
  batches, _ = _flux_batches(args, in_channels=c.in_channels, ...)
  inputs, targets = _batch_specs(batches)
  layout = spmd_layout(args, _data_mesh(devices), model, make_optimizer(model.decays),
                       inputs, targets, lambda batch: batch)
  work = Workload(num_params=_num_params(model.abstract(args.seed)), tokens_per_step=...,
                  flops_per_step=None, next_batch=batches.next_batch)
  return layout, work
```

### 2.6 A model's way into the trainer

The way is the same for every model: two registries, then the builder, then the layout function.
For `--model=llama3.1-8b`:

```
--model=llama3.1-8b
  -> MODELS["llama3.1-8b"] = "llama"       the table of names (1.5)
  -> BUILDERS["llama"] = _llama            the table of builders (1.2)
  -> _llama(args, devices, make_optimizer) makes llama.Model(cfg, ...) (2.1)
  -> spmd_layout(args, mesh, model, ...)   closes the model into the Layout it returns
```

```python
# jax_titan/trainer/train.py: the one call that builds a model
layout, work = builders.build(args, devices, make_optimizer)

# jax_titan/trainer/builders.py
def build(args, devices, make_optimizer):
  ...                                                      # the checks that name no model
  module = models.module_of(args.model)                    # "llama3.1-8b" -> "llama"
  return BUILDERS[module](args, devices, make_optimizer)   # _llama(...)

def _llama(args, devices, make_optimizer):
  ...
  model = llama.Model(cfg, ...)                            # the model object
  layout = spmd_layout(args, mesh, model, ...)             # given to the trainer here
  return layout, work

# jax_titan/trainer/layout.py
def spmd_layout(args, mesh, model, optimizer, inputs, targets, split_batch) -> Layout:
  ...                                                      # reads model.abstract, model.init, model.stage_fns()
  return Layout(init, abstract_state, step, ...)           # functions that hold the model
```

An adapter goes the same way through the other table: `--model=maxtext:llama3.1-8b` gives
`SOURCES["maxtext"] = "adapters.maxtext"`, then `BUILDERS["adapters.maxtext"] = _maxtext`, which
makes `mt.AdapterModel(...)` (2.2).

## 3. Parallelism (proposed)

A run is made parallel in two forms. Inside a device mesh every device runs the same program on its
own pieces of the tensors, the SPMD form: data parallelism, FSDP and tensor parallelism are of this
kind. Between device meshes each one runs its own part of the model, the MPMD form: pipeline
parallelism is of this kind, and in JAX-Titan it is one Shardy MPMD program and nothing else.

A configuration goes down in seven steps. 3.1 to 3.4 follow them on one device mesh, 3.5 adds the
pipeline, and 3.6 the time.

| | Step | Settled by | Through | Section |
|---|---|---|---|---|
| 1 | Strategies and degrees | the user | flags | 3.1 |
| 2 | The device mesh | JAX-Titan, from the degrees | `parallel.resolve`, new | 3.2 |
| 3 | Tensor placement of the training state, of the batch and of the activations | JAX-Titan, from the model's logical axes | `parallel.tree_specs`, which exists; the builder's batch specification; one constraint | 3.3 |
| 4 | Tensor placement of every other tensor, and the conversions | the compiler | Shardy and XLA | 3.4 |
| 5 | Stages and the pipeline schedule | the user names them, the model cuts itself, the compiler orders the fragments | flags, `stage_fns`, Shardy MPMD | 3.5 |
| 6 | A device mesh for every stage, and the transfers between them | JAX-Titan, then the compiler | `parallel.resolve`, Shardy MPMD | 3.5 |
| 7 | The time of the conversions | the user, or the model's default | a flag | 3.6 |

3.7 has the object that carries a resolved configuration, the `Parallelism`, 3.8 what a model
gives to it, and 3.9 what a run records. 4.1 has the commands of the common cases.

### 3.1 Strategies and degrees

A strategy cuts one thing into parts, and its degree is the number of parts. A run has three
strategies with a degree, and one policy on top of data parallelism.

| Strategy | What it cuts | Flag | Default |
|---|---|---|---|
| **DP**, data parallelism | the batch: every device of the data axis takes a slice | `--data_parallel=N` | what the others leave |
| **TP**, tensor parallelism | the attention heads and the MLP columns of every layer, and the vocabulary of the head | `--tensor_parallel=N` | 1 |
| **PP**, pipeline parallelism | the layers of the model, into stages on device meshes (3.5) | `--pipeline_parallel=N` | 1 |
| **FSDP**, fully sharded data parallelism | nothing more: a policy of the data axis, under which the training state is stored sharded along it | `--fsdp`, `--no-fsdp` | `--fsdp` |

- **One degree is derived.** The number of devices is known, so the degree of data parallelism
  is left unwritten: it is `devices / (pipeline_parallel × tensor_parallel)`. Where a user writes
  it too, the product of the three has to be the number of devices.
- **DP and FSDP are one axis.** Both cut the batch along the data axis. They differ in how the
  training state, the parameters and the optimizer state, is stored along it: replicated, a copy
  on each device, or sharded across them. With no flag a run is FSDP over all devices, and
  `--no-fsdp` makes it DP. In [../pipelines.md](../pipelines.md), for Llama 3.1 8B on 8 GPUs
  without a pipeline, a step took 0.795 s at 26 GiB per GPU under FSDP and 0.833 s at 127 GiB
  under DP.
- **The strategies multiply.** A pipeline of device meshes, and inside every one of them tensor
  parallelism and one of the two data parallelisms.
- **The batch** is as today: a step trains `--microbatches` times `--microbatch_size` samples.
  In a pipeline every microbatch is sharded along the data axis, so `--microbatch_size` is a
  multiple of the degree of data parallelism. Without a pipeline the microbatches are one batch.

The same in the mainstream:

| JAX-Titan | TorchTitan, `ParallelismConfig` | MaxText |
|---|---|---|
| the degree of DP under `--fsdp` | `data_parallel_shard_degree`, `-1` by default | `ici_fsdp_parallelism`, `-1` by default |
| the degree of DP under `--no-fsdp` | `data_parallel_replicate_degree` | `ici_data_parallelism` |
| `--tensor_parallel` | `tensor_parallel_degree` | `ici_tensor_parallelism` |
| `--pipeline_parallel` | `pipeline_parallel_degree` | `ici_pipeline_parallelism`, for a pipeline written inside one SPMD program |

Both give FSDP an axis and a degree of its own, beside those of DP, and FSDP is the one that takes
the devices left over. JAX-Titan has one data axis until hybrid sharding comes.

Left out of the first version:

- **Hybrid sharding**, DP and FSDP together. It is a second data axis with a degree of its own,
  which issue #62 plans for runs across nodes.
- **Sequence parallelism** beside TP, which TorchTitan turns on by default, and **context and
  expert parallelism**. Each is one more axis, or one more policy on an axis. Sequence parallelism
  also needs the constraint of 3.3 to know the dimensions of an activation.
- **Runs across nodes**, and with them a degree per interconnect, such as MaxText's `ici_` and
  `dcn_`.
- **Rules written by the user** for the tensor placement, such as MaxText's
  `logical_axis_rules`: JAX-Titan keeps its one rule (3.3).
- **Device meshes of different shapes** for different stages.
- **An accumulation of gradients without a pipeline.** There the microbatches of a step are one
  batch.
- **A Shardy MPMD program on one device mesh,** which `--parallel=mpmd --num_stages=1` runs
  today: with one device mesh the step is `jax.jit`.

### 3.2 The device mesh

A device mesh is the devices arranged along named axes, a `jax.sharding.Mesh`. A user writes none:
`parallel.resolve` (3.7) builds it from the degrees.

- **Two axes, `data` and `tensor`,** in that order, with the degrees as their sizes.
- **The devices** are taken in the order JAX lists them, and neighbouring devices differ in their
  position on the tensor axis.

```
8 GPUs = 4 along data × 2 along tensor

            tensor ->
  data    GPU 0  GPU 1
    |     GPU 2  GPU 3
          GPU 4  GPU 5
          GPU 6  GPU 7
```

The devices that differ only in their position on one axis are a group of that axis. A row above
is a group of the tensor axis: its devices hold slices of every layer, and exchange inside every
layer. A column is a group of the data axis: its devices hold the slices of the batch.

A pipeline has several device meshes, all of this shape (3.5).

### 3.3 The tensor placement

A tensor placement says how a tensor lies along each axis of the device mesh: sharded on one of
its dimensions, replicated, or partial, where every device holds a term of a sum that is still to
be taken, as with a gradient before its reduction. In JAX a tensor placement is written as a
`PartitionSpec` on a device mesh. A user writes none, and neither does a model.

**The training state.** A model names the logical axes of every parameter (1.3), and
`parallel.tree_specs` turns them into a tensor placement by one rule. The optimizer state mirrors
the parameters.

| Axis of the device mesh | The dimension sharded along it | When |
|---|---|---|
| `tensor` | the first one whose logical axis is `heads`, `kv_heads`, `mlp` or `vocab` | the degree of TP is above 1 |
| `data` | the first other one, never `layers`, which the model scans over | FSDP |

A parameter is replicated along an axis that shards none of its dimensions. For Llama 3.1 8B with
FSDP on a device mesh of 4 along `data` and 2 along `tensor`:

| Parameter | Shape | Logical axes | Tensor placement |
|---|---|---|---|
| `layers/wq` | `[32, 4096, 4096]` | `layers`, `embed`, `heads` | `P(None, "data", "tensor")` |
| `layers/attn_norm` | `[32, 4096]` | `layers`, `embed` | `P(None, "data")` |
| `embed` | `[128256, 4096]` | `vocab_in`, `embed` | `P("data")` |
| `lm_head` | `[4096, 128256]` | `embed`, `vocab` | `P("data", "tensor")` |

- **A dimension is sharded along one axis, by a degree that divides it.** On the data axis the
  rule then tries the next dimension, and a parameter with none stays replicated. On the tensor
  axis it does the same today, without a word.
- **Proposed: a degree of TP that a model does not take is refused.** `tree_specs` refuses a
  dimension named for TP that the degree does not divide. A model's builder refuses a degree that
  does not divide the counts the names stand for, which for Llama are the query heads, the KV
  heads, the MLP width and the vocabulary: `heads` names a dimension of heads times their width,
  so the shape alone does not show whether a head stays whole.
- **A model steers a single parameter by the names it gives.** Llama names its input embedding
  `vocab_in` and not `vocab`, so tensor parallelism leaves it replicated along the tensor axis.

**The batch** is sharded on its batch dimension along the data axis and replicated along the
tensor axis. The builder's specification of the batch says so.

**The activations.** One constraint, `parallelism.constrain` (3.7), holds an activation in the
batch's tensor placement where a model applies it: Llama where a stage begins and ends, and FLUX.1,
Ideogram 4 and Command A+ after every block too. It is there so that under FSDP the weights are
gathered, and not the activations. Under TP every device of a group of the tensor axis holds such an activation whole
for its slice of the batch: a higher degree of TP does not make it smaller, as sequence
parallelism would. Between two constraints the compiler chooses (3.4). Today three of the four
models get the constraint under FSDP alone. Proposed: every run gets it, but for one case in 3.6.

### 3.4 Propagation and partitioning

Shardy gives every other tensor a tensor placement by propagating the written ones through the
whole step, forward from the operands of an operation and back from its uses and from the step's
outputs. Where a tensor is not placed as its use needs, a conversion is inserted: a gather of a
sharded tensor, a reduction of a partial one, or a reduction into slices. JAX-Titan leaves both to
the compiler.

- **Every axis of a device mesh is of the type the compiler completes,** `AxisType.Auto`, which is
  JAX's default.
- **JAX-Titan writes three things,** all of 3.3: the tensor placement of the training state as the
  step takes and returns it, that of the batch, and the constraint on the activations. A model
  calls no collective.
- **Two things are written beyond them.** An operator kernel of `jax_titan.ops` brings its own
  rule of partitioning. With the reduction once per step, JAX-Titan also writes the tensor
  placement of each device's copy of the weights and of the reduced gradients (3.6).

MaxText makes the same choice for the same three strategies. For tensor parallelism TorchTitan
and Megatron-LM make the other one: the author of a layer writes each conversion in its forward.

The conversions that the tensor placements of 3.3 ask for:

| Strategy | Conversion |
|---|---|
| DP | the gradient of every parameter, partial along the data axis, is reduced |
| FSDP | a weight is gathered along the data axis before its use, and its gradient is reduced into slices |
| TP | the output of a pair of projections, partial along the tensor axis, is reduced, and so is the gradient of the pair's input in the backward pass. The loss normalizes over the whole vocabulary, so the logits of a head sharded on the vocabulary take one more |

Which collectives XLA issues for them, and when it frees a gathered weight, is the compiler's. This
document has not read them from a compiled step.

### 3.5 The pipeline

Pipeline parallelism cuts the layers of the model into stages, where every other strategy cuts a
dimension of a tensor. It is no axis of a device mesh, and no tensor has a tensor placement along
it. Every stage runs on a device mesh, with the whole configuration of 3.1 to 3.4 inside.

| Flag | Default | What it sets |
|---|---|---|
| `--pipeline_parallel=N` | 1 | the device meshes, which is the degree of PP |
| `--num_stages` | `--pipeline_parallel` | the stages the model is cut into, a multiple of the device meshes |
| `--stage_layers` | an even split | the layers of each stage |
| `--microbatches` | 8 | the microbatches of a step |
| `--schedule` | `ZERO_BUBBLE_H1` | the pipeline schedule, a name of Shardy's registry, or empty for Shardy's own order, as today |
| `--mpmd_options` | none | options handed on to Shardy MPMD's partitioner, as today |

The step is one Shardy MPMD program:

- **Stages and schedule.** The model cuts itself into the stages (3.8). Every stage is a named
  computation, and every microbatch a call with its own counter. Shardy cuts the step into
  fragments, one for each stage, microbatch and direction, and the schedule orders them. A
  zero-bubble schedule splits a backward fragment in two, the gradient of the input and the
  gradient of the weights. The default stays today's `ZERO_BUBBLE_H1`, the fastest schedule in
  [../pipelines.md](../pipelines.md); the default of TorchTitan and Megatron-LM is 1F1B, which is
  `ONE_FWD_ONE_BWD` here.
- **A device mesh for every stage.** `parallel.resolve` builds `--pipeline_parallel` device
  meshes, `mesh0`, `mesh1` and so on, each over the next `data_parallel × tensor_parallel` devices
  and all of one shape. Shardy MPMD assumes as much: it partitions every stage against one
  representative mesh. Stage `i` runs on device mesh `i % N`. More than one stage per device mesh
  is what the circular schedules are for, `CIRCULAR` and `CIRCULAR_WITH_REVERSED_BACKWARD`.

```
8 GPUs = 2 device meshes, each 2 along data and 2 along tensor

               mesh0                 mesh1
               tensor ->             tensor ->
  data      GPU 0  GPU 1          GPU 4  GPU 5
    |       GPU 2  GPU 3          GPU 6  GPU 7
```

- **The tensor placements of a stage.** The rule of 3.3 places every stage's parameters and
  optimizer state on that stage's device mesh, so a layer's weights have the same tensor placement
  whichever stage the layer falls in. The inputs are placed on the first device mesh and the
  targets on the last. The constraint of 3.3 is written on one device mesh and serves every stage,
  since Shardy MPMD reads only its axes. A parameter that two stages use is refused unless it is
  frozen, as with Command A+'s embedding today.
- **Transfers.** Where a tensor made on one device mesh is used on another, Shardy MPMD inserts a
  transfer: the activations forward to the device mesh of the next stage, and their gradients back.
  A transfer of Shardy MPMD changes no tensor placement, so every device sends its piece to its
  counterpart, the device at the same position of the other device mesh. Under TP the activations
  are replicated along the tensor axis at a stage boundary, so a piece crosses once for every
  device of a group of that axis. Sharding them before the transfer is left out.
- **Across the device meshes.** The gradient norm is one norm over all stages. Every stage sums
  the squares of its gradients on its own device mesh, the sums cross the device meshes, and every
  stage updates with the one norm. The norm and the update of a stage are fragments of the step,
  outside every microbatch.
- **Stages without a pipeline.** `--num_stages=N` with `--pipeline_parallel=1` holds the training
  state stage by stage in one `jax.jit` program, and no schedule is read. It trains the same
  stages on the same weights and batches, and is the reference a pipeline is tested against. Its
  loss is the pipeline's where every microbatch counts the same number of targets; a model whose
  microbatches differ takes the mean of their means itself, as Command A+ does.

### 3.6 The time of the conversions

The tensor placements say which conversions a stage has, and the schedule bounds when each can
run without fixing it. In a pipeline two things stay open: after how many microbatches the gradient
of a weight is reduced along the data axis, and how long a gathered weight is kept. JAX-Titan sets
both with one flag.

| `--reduce_grads` | The gradient of a weight | A weight under FSDP |
|---|---|---|
| `microbatch` | reduced in the backward fragment of every microbatch | gathered where the compiler places it, inside every fragment that uses it |
| `step` | partial along the data axis until the last microbatch, then reduced once | gathered once in a step, and kept for the step |

- **The default goes by the model,** as on `main`: `step` for a model that takes it, which today
  is Llama, and `microbatch` for the others, which take that alone.
- **`step` is the mainstream's default.** TorchTitan reduces a gradient once for the microbatches
  of a run of the schedule and keeps its gathered weights for them. Megatron-LM reduces once a
  step, with its default data parallelism and with its distributed optimizer. MaxText's pipeline
  gathers in every iteration unless `pipeline_fsdp_ag_once` is set.
- **`step` is the faster one where both were measured,** and holds more. Llama 3.1 8B on 8 GPUs,
  from [../pipelines.md](../pipelines.md); the rows of 2026-11-05 are 2 stages of 4 GPUs:

  | Date | Schedule | Inside a stage | `--reduce_grads` | Step | Peak memory per GPU |
  |---|---|---|---|---|---|
  | 2026-11-05 | zero-bubble H1 | DP | `step` | 1.454 s | 180 to 181 GiB |
  | 2026-11-05 | zero-bubble H1 | FSDP | `step` | 1.528 s | 141 to 143 GiB |
  | 2026-11-05 | 1F1B | FSDP | `microbatch` | 2.550 s | 43 to 47 GiB |
  | 2026-11-04 | 1F1B | not recorded | `microbatch`, then `step` | 2.20 s, then 1.70 s | 10 to 15 GiB more with `step` |

  No two rows differ in the flag alone, and FSDP with `microbatch` under a zero-bubble schedule
  has not been measured.
- **How a gradient is kept partial.** With `step`, every device of the data axis gets a copy of
  the stage's parameters for the step, and the stage runs once per device, on that device's copy
  and its slice of the microbatch. The gradient of a device's copy is its partial gradient, and
  the gradients of the copies are summed once. This is the form `jax_titan.mpmd` has and the
  parity tests hold. The direct form, a gradient whose tensor placement is partial along the data
  axis, has not been tried on Shardy MPMD.
- **What `step` asks of a model:** stage functions that take and return one array and run on one
  device's slice, a loss that is a mean over the same count of targets on every device, and no
  frozen parameter. Where a device's copy is stacked follows from the logical axes: after a
  leading `layers`, and in front otherwise. Where a stage runs per device,
  `parallelism.constrain` does nothing. The validation step runs the same stage functions on whole
  microbatches, so with `step` it runs without the constraint, as on `main`.
- **`--per_device`** says how a stage runs per device: `vmap` over the copies, or `shard_map`
  over the data axis, for an operator without a batching rule. `shard_map` has two limits. Shardy
  does not split a backward fragment that holds it, so a zero-bubble schedule runs like 1F1B. And
  with TP above 1 it covers the data axis alone, where an operator kernel that brings its own rule
  of partitioning cannot be partitioned: a run that routes an operator to such a kernel is refused
  there. JAX-Titan's own operators run under it, with TP or without.
- **Without a pipeline** a step is one batch and has one reduction. There is nothing to choose, and
  `--reduce_grads=step` is refused.

### 3.7 The `Parallelism`

**Pattern:** value object.

A `Parallelism` is what the flags and the devices of a run come to. It stands between a model and
a layout function, and each of the three owns one thing:

| | Owns | Code |
|---|---|---|
| **Model** | what can be made parallel: the logical axes of its parameters, and the stages it can be cut into | `jax_titan/models`, read through the contract (1.3) |
| **Parallelism** | what the run asks for: the degrees, the device meshes, the stages, the schedule, the time of the reduction | `jax_titan/parallel` |
| **Layout** | the two put together: the tensor placement of the training state, and the step | `jax_titan/trainer/layout.py` |

A JAX-Titan model names no flag and no device mesh, and `jax_titan.parallel` names no model and
reads no flag.

```python
# jax_titan/parallel/parallelism.py
@dataclasses.dataclass(frozen=True)
class Parallelism:
  devices: tuple                # the devices of the run, in the order of the device meshes
  pipeline_parallel: int        # device meshes
  data_parallel: int            # the size of the data axis of each
  tensor_parallel: int          # the size of the tensor axis of each
  fsdp: bool                    # the training state sharded along the data axis, or replicated
  num_stages: int               # stages of the model, a multiple of pipeline_parallel
  stage_layers: tuple | None    # layers of each stage, or None for the model's even split
  schedule: str                 # the pipeline schedule
  reduce_grads: str | None      # "microbatch" or "step"; None until a builder settles it
  per_device: str               # "vmap" or "shard_map"
  mpmd_options: tuple           # Shardy MPMD's options, as pairs
  meshes: tuple                 # the device meshes, jax.sharding.Mesh, one per pipeline_parallel

  def constrain(self, x): ...   # the constraint of 3.3

def degrees(num_devices, *, pipeline_parallel=1, data_parallel=None, tensor_parallel=1) -> tuple:
  ...                           # the three degrees, the derived one too; refuses what does not divide

def resolve(devices, *, pipeline_parallel=1, data_parallel=None, tensor_parallel=1, fsdp=True,
            num_stages=None, stage_layers=None, schedule="ZERO_BUBBLE_H1", reduce_grads=None,
            per_device="vmap", mpmd_options=()) -> Parallelism:
  ...                           # degrees, then the device meshes
```

- **Made once, before the builder.** `build` resolves the `Parallelism` from the flags and the
  devices and gives it to the builder in place of the devices: every builder's `devices` (1.2)
  becomes `parallelism`.
- **The builder of a JAX-Titan model reads the `Parallelism`, no flag of parallelism, and makes no
  device mesh.** It gives the model the number of stages, the layers of each and
  `parallelism.constrain`, and gives the `Parallelism` to the one entry of `trainer/layout.py`,
  `make_layout`, which is `spmd_layout` without a pipeline and `mpmd_layout` with one.
- **The layout functions take everything from it,** where today they take a mesh or a topology
  and read the flags: the device meshes, the tensor placement of every stage's training state, the
  schedule and the time of the reduction. Both call `parallel.tree_specs` for every stage, whatever
  the policy. Today `spmd_layout` calls it under FSDP alone and `mpmd_layout` replicates the
  training state of every stage.
- **The layout initializes a stage on its device mesh.** For every stage it compiles a JAX-Titan
  model's `init` with that stage's tensor placements as the outputs, as the Llama builders of
  `main` did. Today the layouts place what `init` returns, which a model made on one device. What
  such an initializer holds at its peak has not been measured, and has to be before a model
  larger than one device is promised. An adapter model is initialized as today: MaxText's and
  MaxDiffusion's place their own parameters, and the layout places what the others return.

What cannot run is refused before the training state is made:

| Refused | By |
|---|---|
| a degree or a number of stages below 1 | `resolve` |
| devices that the degrees do not divide, and stages that the device meshes do not divide | `resolve` |
| a schedule that is neither empty nor in Shardy's registry | `resolve` |
| `--reduce_grads=step` or `--per_device=shard_map` without a pipeline | `resolve` |
| a number of microbatches below 1, and a batch that the degree of DP does not divide: the step's without a pipeline, a microbatch in one | `build` |
| a validation batch that the degree of DP does not divide, and in a pipeline one other than a step's. Without a pipeline it can have another size, as Llama's can today | `build` |
| more than one stage, FSDP inside a pipeline, TP, or the reduction once per step, for a model whose builder does not name it | the builder, through `_takes` (3.8) |
| a parameter that two stages use, unless it is frozen | the model |
| a degree of TP that does not divide the counts of the model's configuration | the builder |
| MaxText's own degrees, `ici_` and `dcn_`, among `--model_overrides`, which its device mesh ignores today | MaxText's builder |
| frozen parameters with `--reduce_grads=step`; `--per_device=shard_map` with TP above 1 and an operator kernel that brings its own rule of partitioning | the layout |

The files of the parallelism half:

```
jax_titan/
  parallel/
    parallelism.py           Parallelism, resolve: new; the device meshes, today's mpmd.make_topology
    sharding.py              tree_specs, which refuses a degree of TP that does not divide; the copy axes
  mpmd/pipeline.py           make_topology goes into resolve
  models/llama.py            the class takes the stages (4.3)
  trainer/
    train.py                 the flags
    builders.py              build resolves the Parallelism; _takes; the builders take it
    layout.py                make_layout; spmd_layout and mpmd_layout take the Parallelism
  mlperf/, planning/, observability/    the readers of the flags (3.9)
```

### 3.8 A model's part

What a model gives, strategy by strategy. The contract (1.3) keeps its members.

| For | The model gives | Through |
|---|---|---|
| DP | nothing | |
| FSDP | the logical axes of every parameter | `logical_axes` |
| TP | among them `heads`, `kv_heads`, `mlp` or `vocab`, on the dimensions to shard | `logical_axes` |
| PP | its layers cut into stages, with a parameter tree and a function for each | its class takes the number of stages and the layers of each; `init`, `abstract`, `stage_fns` |
| `--reduce_grads=step` | what 3.6 asks | its stage functions |

- **A builder says what its model takes,** beyond DP and FSDP on one device mesh:
  `_takes(args.model, parallelism, "stages", "pipeline_fsdp", "tensor_parallel",
  "reduce_per_step")`. It names what its model has been run with, refuses a `Parallelism` that
  asks for anything else, in one wording, and settles the default of `reduce_grads`. It takes the
  place of `_one_stage`, whose refusal of `--ops` for a model that `jax_titan.ops` cannot reach
  stays a check of its own.

What each model has been run with, which is what its builder names:

| Model | `"stages"`: more than one stage | `"pipeline_fsdp"`: FSDP inside a pipeline | `"tensor_parallel"` | `"reduce_per_step"` |
|---|---|---|---|---|
| Llama, on the trainer of `main` | yes | yes | yes | yes |
| Ideogram 4 | yes | no | no; its logical axes name `heads` and `mlp` | no: several tensors cross its stage boundary |
| Command A+ | yes, with its embedding frozen | no | no; its logical axes name the four | no: frozen parameters |
| FLUX.1 | no | no | no: its logical axes name none of the four | no |
| an adapter model | no | no | no | no |
| `maxdiffusion:ideogram4` | yes | no | no | no |

- **FSDP inside a pipeline is new for every model but Llama.** With FSDP the default, a pipeline
  of Ideogram 4, of Command A+ or of `maxdiffusion:ideogram4` asks for it, and is refused until the
  model has run with it. `--no-fsdp` gives the pipeline these models run today.

- **An adapter model takes DP and FSDP alone.** The exception is `maxdiffusion:ideogram4`, the
  one adapter model with stages, which keeps the pipeline it has today.
- **An adapter model can bring a device mesh.** MaxText's model places its parameters itself, on a
  device mesh under MaxText's own axis names. Its builder builds that device mesh over
  `parallelism.devices` and gives it to the model and to `make_layout`, which uses it in place of
  the `Parallelism`'s. This is the one place where a builder makes a device mesh. MaxDiffusion's
  models place their parameters too, and their builder gives them `parallelism.fsdp` and the
  `Parallelism`'s device mesh.

### 3.9 The record of a run

- **A user sees what was resolved.** A run prints its `Parallelism` and records it in its `layout`
  event, beside the configuration: the degrees, the policy, the stages and their layers, the
  schedule, the reduction, and the devices of every device mesh. `--show_placement` prints the
  device meshes and the tensor placement of every parameter, the frozen ones too, and stops before
  the training state is made and the step compiled.
- **The tools that read the flags move with them:** `jax_titan/mlperf`, whose configuration passes
  `--parallel=fsdp` today, `jax_titan/planning` and `jax_titan/observability`.
  `parallel.degrees` needs the number of devices and no device, so a tool runs it on the flags of
  a recorded run, and reads a run recorded before the change by today's rule.
- **A checkpoint is tied to the cut of the model.** Proposed: it records the number of stages and
  the layers of each, as the model resolved them, a run with another cut is refused before anything
  is restored, and nothing else of the `Parallelism` ties it. Restoring places the training state on the tensor placements
  of the current `Parallelism`, so a run can resume with other degrees, with or without FSDP, and
  with or without a pipeline over the same stages. Today a checkpoint also tells a pipeline from
  none, and does not record the layers. A checkpoint of Llama written by the trainer of `main`
  holds one tree for the whole model and no such record: it is refused, and not converted.

## 4. Parallelism: examples (proposed)

### 4.1 Commands

On 8 GPUs, the flags after `python -m jax_titan.trainer.train --model=llama3.1-8b`:

| Flags | PP × data × TP | Device meshes | The training state | The step |
|---|---|---|---|---|
| none | 1 × 8 × 1 | one of 8 | sharded along `data` | one `jax.jit` program |
| `--no-fsdp` | 1 × 8 × 1 | one of 8 | replicated | one `jax.jit` program |
| `--tensor_parallel=2` | 1 × 4 × 2 | one of 4 × 2 | sharded along both axes | one `jax.jit` program |
| `--num_stages=2` | 1 × 8 × 1 | one of 8, both stages on it | a stage's, sharded along `data` | one `jax.jit` program, the reference of the next row |
| `--pipeline_parallel=2` | 2 × 4 × 1 | two of 4 | a stage's, sharded along `data` of its device mesh | one MPMD program |
| `--pipeline_parallel=2 --no-fsdp` | 2 × 4 × 1 | two of 4 | a stage's, replicated on its device mesh | one MPMD program |
| `--pipeline_parallel=2 --reduce_grads=microbatch` | 2 × 4 × 1 | two of 4 | a stage's, sharded along `data` | one MPMD program, with the gather of the weights left to the compiler in every fragment |
| `--pipeline_parallel=2 --tensor_parallel=2` | 2 × 2 × 2 | two of 2 × 2 | a stage's, sharded along both axes | one MPMD program |
| `--pipeline_parallel=2 --num_stages=4 --schedule=CIRCULAR` | 2 × 4 × 1 | two of 4, two stages on each | a stage's, sharded along `data` | one MPMD program |

From today's flags:

| Today | With this proposal |
|---|---|
| `--parallel=fsdp` | no flag |
| `--parallel=dp` | `--no-fsdp` |
| no flag, or `--parallel=mpmd`: a pipeline of two stages | `--pipeline_parallel=2 --no-fsdp` |
| `--num_stages=N`, a pipeline today, since `--parallel` is `mpmd` by default | `--pipeline_parallel=N --no-fsdp`. `--num_stages=N` alone now gives stages without a pipeline |
| `--num_stages=N --stage_fsdp` | `--pipeline_parallel=N` |
| `--stage_fsdp` alone, or `--tensor_parallel=N` alone: pipelines of two stages today | `--pipeline_parallel=2`, or `--pipeline_parallel=2 --no-fsdp --tensor_parallel=N` |
| `--num_stages=N --stages_per_mesh=K` | `--pipeline_parallel=N/K --num_stages=N --no-fsdp` |
| `--parallel=dp --num_stages=N` | `--num_stages=N --no-fsdp` |
| `--parallel=fsdp --num_stages=N` | `--num_stages=N` |
| `--parallel=mpmd --num_stages=1` | none (3.1) |
| `--tensor_parallel`, `--stage_layers`, `--schedule`, `--reduce_grads`, `--per_device`, `--mpmd_options` | the same |

For Llama the rows with stages, `--stage_fsdp`, `--tensor_parallel` above 1 and
`--reduce_grads=step` are of the trainer of `main`. The trainer of this draft runs Llama as one
stage and refuses the three flags for every model, until the parallelism half is implemented.

### 4.2 The `Parallelism` in `build` and in a builder

```python
# jax_titan/trainer/builders.py
def build(args, devices, make_optimizer) -> tuple[Layout, Workload]:
  parallelism = parallel.resolve(
      devices, pipeline_parallel=args.pipeline_parallel, data_parallel=args.data_parallel,
      tensor_parallel=args.tensor_parallel, fsdp=args.fsdp, num_stages=args.num_stages,
      stage_layers=_stage_layers(args), schedule=args.schedule, reduce_grads=args.reduce_grads,
      per_device=args.per_device, mpmd_options=_mpmd_options(args))
  ...                                             # the batch divides along the data axis
  return BUILDERS[models.module_of(args.model)](args, parallelism, make_optimizer)

def _llama(args, parallelism, make_optimizer):
  parallelism = _takes(args.model, parallelism, "stages", "pipeline_fsdp", "tensor_parallel",
                       "reduce_per_step")
  cfg = config.resolve(llama, args.model, overrides=_overrides(args))
  _divides(args.model, parallelism.tensor_parallel, query_heads=cfg.num_query_heads,
           kv_heads=cfg.num_kv_heads, mlp=cfg.mlp_dim, vocab=cfg.vocab_size)
  _needs_own_tokens(args, cfg.vocab_size)
  model = llama.Model(cfg, num_stages=parallelism.num_stages, layers=parallelism.stage_layers,
                      dtype=_dtype(args), remat=args.remat, constrain=parallelism.constrain)
  tokens, split_batch = ...                       # the specification and the split of a step's token windows
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch)
  work = Workload(num_params=cfg.num_params(), tokens_per_step=..., flops_per_step=...,
                  vocab_size=cfg.vocab_size, hardware_flops_per_step=...)
  return layout, work

def _maxtext(args, parallelism, make_optimizer):
  parallelism = _takes(args.model, parallelism)   # DP and FSDP alone
  ...
  mesh = mt.mesh(cfg, parallelism.devices)        # MaxText's axis names over the same devices
  model = mt.AdapterModel(AdapterConfig("maxtext", name, tuple(overrides.items())), cfg, mesh,
                          attention=_routed_attention(), fsdp=parallelism.fsdp)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch, mesh=mesh)
  ...

# jax_titan/trainer/layout.py
def make_layout(args, parallelism, model, optimizer, inputs, targets, split_batch,
                mesh=None) -> Layout:
  if parallelism.pipeline_parallel == 1:
    return spmd_layout(args, parallelism, model, optimizer, inputs, targets, split_batch, mesh)
  return mpmd_layout(args, parallelism, model, optimizer, inputs, targets, split_batch)
```

### 4.3 Llama with stages

What a model adds to take a pipeline. Llama's functions take a stage today (2.1), and its class
gets the count:

```python
# jax_titan/models/llama.py
class Model:
  def __init__(self, config, *, num_stages=1, layers=None, dtype=jnp.bfloat16, remat=True,
               constrain=None):
    self.config, self.num_stages = config, num_stages
    self.layers = stage_layer_counts(config, num_stages, layers)   # decoder layers of each stage
    ...

  def init(self, seed=0):                         # the whole model, then its stages, in plain JAX
    whole = init_stage_params(self.config, jax.random.key(seed), 0, 1)
    return split(whole, self.layers)

  def abstract(self, seed=0): ...                 # the shapes of init(seed)

  def stage_fns(self):                            # stage 0 embeds; the last has the head and the loss
    return [functools.partial(stage_forward, cfg=self.config, stage=i,
                              num_stages=self.num_stages, ...)
            for i in range(self.num_stages)]

  def merge(self, stage_params): ...              # for --save_params, the parameters of one stage
```

- `split` is new. With it a seed gives the same weights for every cut. `main` drew every stage's
  weights from a key of its own, so a seed gives other weights here than there.
- `init` is plain JAX, so that the layout can trace it onto the device meshes (3.7).
- `stage_forward` gets the default `targets=None`: a stage before the last is called without
  targets.
- `logical_axes` is as today: it names `heads`, `kv_heads`, `mlp` and `vocab`, so Llama takes
  tensor parallelism without a change.
- Ideogram 4 and Command A+ have these members today, each under its own keyword for the layers
  of the stages.

### 4.4 One command, down to the program

`mpmd` is Shardy's module, and `jt_mpmd` is `jax_titan.mpmd`.

```
flags           --model=llama3.1-8b --pipeline_parallel=2      on 8 GPUs, 8 microbatches of 4 sequences
parallelism     Parallelism(pipeline_parallel=2, data_parallel=4, tensor_parallel=1, fsdp=True,
                            num_stages=2, schedule="ZERO_BUBBLE_H1", reduce_grads="step", ...)
device meshes   mesh0 = GPUs 0-3, mesh1 = GPUs 4-7, each 4 along data and 1 along tensor
model           llama.Model(cfg, num_stages=2): 16 layers a stage, embed on stage 0, lm_head on stage 1
training state  layers/wq  [16, 4096, 4096]   (layers, embed, heads)   P(None, "data")   on its stage's device mesh
                embed      [128256, 4096]     (vocab_in, embed)        P("data")         on mesh0
                lm_head    [4096, 128256]     (embed, vocab)           P("data")         on mesh1
batch           tokens     [8, 4, 2048]                                P(None, "data")   on mesh0, targets on mesh1
step            mpmd.jit(jt_mpmd.make_train_step(model.stage_fns(), optimizer, max_grad_norm=...,
                                                 copy_axes=..., param_specs=..., mesh=mesh0,
                                                 per_device="vmap"),
                         jt_mpmd.make_config({"mesh0": mesh0, "mesh1": mesh1}, "ZERO_BUBBLE_H1",
                                             options, num_stages=2),
                         in_shardings=(parameters, optimizer state, tokens, targets),
                         out_shardings=(parameters, optimizer state, loss, gradient norm))
asked of the    Shardy MPMD: the fragments of 2 stages and 8 microbatches in the schedule's order, and
compiler        the transfers of the activations and of their gradients at the stage boundary
                Shardy and XLA, in each device mesh: a copy of the weights for every device, gathered
                along data once in the step, and the gradients of the copies reduced into slices once
```

With `--tensor_parallel=2` added, the device meshes are 2 along `data` and 2 along `tensor`, and
the three parameters get `P(None, "data", "tensor")`, `P("data")` and `P("data", "tensor")`: the
embedding names no logical axis of tensor parallelism and stays replicated along the tensor axis.
