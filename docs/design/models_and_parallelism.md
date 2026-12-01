# RFC: models and parallelism

How a model is defined, how it gets into the trainer, and how a run is made parallel.

## Summary

- **Models, sections 1 and 2.** A model is a module with a frozen configuration and a class that
  meets one contract. A builder per model gives it to the trainer, and one table ties the names of
  `--model` to the modules. The code implements this, and
  [../adding_a_model.md](../adding_a_model.md) has the steps for a new model.
- **Parallelism, sections 3 and 4.** A user writes strategies and their degrees. JAX-Titan builds
  the device meshes from the degrees, writes the tensor placement of the state from the model's
  logical axes, and compiles the step as one program: `jax.jit` without a pipeline, Shardy MPMD
  with one. This is a proposal, which the code does not implement yet.
  `python -m jax_titan.trainer.train --help` has the flags of today, and
  [../pipelines.md](../pipelines.md) the schedules and the measurements.

**Issue #58.** The issue asks for one way to prepare a model for the trainer, and keeps the
execution layout outside it. Sections 1 and 2 answer its model side with what the code already
had: the contract as a type, tables of names in place of a chain of `if`s, and no object between a
model and the trainer. Sections 3 and 4 are the execution layout. They keep the three things the
issue asks of it: the tensor placement inside a stage comes from a model's logical axes, the
number of stages and the number of device meshes stay apart, and the same stages without a
pipeline stay the reference for a pipeline.

**Pull requests.** The work is one draft until both halves are verified, and is then split:

| Pull request | Holds | For a user |
|---|---|---|
| Models | sections 1 and 2, and their code | the run options `--dtype`, `--freeze`, `--image_tiles`, `--timestep_mean` and `--timestep_std` as flags of their own; the step every model compiles stays the same |
| Parallelism | sections 3 and 4, and their code | the flags of 3.1 in place of `--parallel`, `--stage_fsdp` and `--stages_per_mesh`; Llama's pipeline, tensor parallelism, FSDP inside stages and the reduction of gradients once per step through the trainer |

In the draft as it stands Llama trains as one stage. Its pipeline left the trainer with the old
builders and returns with the parallelism half.

## Overview

A run names a model and the parallelism it asks for. The model says what can be made parallel, and
the `Parallelism` what the run asks for. The trainer puts the two together in a `Layout`: the state
as it is placed on the GPUs, and the function that runs one training step. The dashed box is the
proposal of section 3.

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
  model = llama.Model(cfg, dtype=jnp.dtype(args.dtype), remat=args.remat,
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
                       seed=args.seed, dtype=jnp.dtype(args.dtype), remat=args.remat,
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
                       seed=args.seed, dtype=jnp.dtype(args.dtype), remat=args.remat)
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
own piece of the data, the SPMD form: data parallelism, FSDP and tensor parallelism are of this
kind. Between device meshes each one runs its own part of the model, the MPMD form: pipeline
parallelism is of this kind, and in JAX-Titan it is one Shardy MPMD program and nothing else.

A configuration goes down in seven steps, and this section follows them:

| | Step | Settled by | Through | Section |
|---|---|---|---|---|
| 1 | Strategies and degrees | the user | flags | 3.1 |
| 2 | Device meshes | JAX-Titan, from the degrees | `parallel.resolve`, new | 3.2 |
| 3 | Tensor placement of the state and of the batch | JAX-Titan, from the model's logical axes | `parallel.tree_specs`, which exists | 3.3 |
| 4 | Tensor placement of every other tensor, and the conversions | the compiler | Shardy and XLA | 3.4 |
| 5 | Stages, microbatches and the pipeline schedule | the user, and the model, which cuts itself | flags, `stage_fns` | 3.5 |
| 6 | Transfers between device meshes, the order of the fragments | the compiler | Shardy MPMD | 3.5 |
| 7 | The time of the conversions | the user | a flag | 3.6 |

3.7 has the object that carries a resolved configuration, the `Parallelism`, and what a model
gives to it.

### 3.1 Strategies and degrees

A strategy cuts one thing into parts, and its degree is the number of parts. A run has four
strategies, which TorchTitan and MaxText have under the same names.

| Strategy | What it cuts | Flag | Default | TorchTitan | MaxText |
|---|---|---|---|---|---|
| **DP**, data parallelism | the batch: every device of the data axis takes a share | `--data_parallel=N` | what the others leave | `data_parallel_replicate_degree` | `ici_data_parallelism` |
| **FSDP**, fully sharded data parallelism | the batch as DP does; the parameters and the optimizer state are stored sharded along the same axis | `--fsdp`, `--no-fsdp` | `--fsdp` | `data_parallel_shard_degree`, `-1` by default | `ici_fsdp_parallelism`, `-1` by default |
| **TP**, tensor parallelism | the attention heads, the MLP columns and the vocabulary, inside every layer | `--tensor_parallel=N` | 1 | `tensor_parallel_degree` | `ici_tensor_parallelism` |
| **PP**, pipeline parallelism | the layers of the model, into stages | `--pipeline_parallel=N` | 1 | `pipeline_parallel_degree` | `ici_pipeline_parallelism`, in SPMD form |

- **One degree is derived.** The number of devices is known, so the degree of data parallelism
  is left unwritten: it is `devices / (pipeline_parallel × tensor_parallel)`. Where a user writes
  it too, the product of the three has to be the number of devices. A run whose degrees do not
  divide its devices is refused.
- **DP and FSDP are one axis.** Both cut the batch along the data axis. They differ in how the
  state is stored along it: replicated, a copy on each device, or sharded across them. With no flag a run is FSDP
  over all devices, as in TorchTitan and MaxText, and `--no-fsdp` makes it DP. In
  [../pipelines.md](../pipelines.md), without a pipeline, FSDP was the faster of the two at a
  fifth of the memory.
- **The strategies multiply.** A pipeline of device meshes, and inside every one of them tensor
  parallelism and one of the two data parallelisms.
- **The batch** is as today: a step trains `--microbatches` times `--microbatch_size` samples.
  Without a pipeline they are one batch. In a pipeline every microbatch is sharded along the
  data axis, so `--microbatch_size` is a multiple of the degree of data parallelism.

The flags of today, and what a user writes instead:

| Today | With this proposal |
|---|---|
| `--parallel=fsdp` | no flag |
| `--parallel=dp` | `--no-fsdp` |
| `--parallel=mpmd --num_stages=N` | `--pipeline_parallel=N --no-fsdp` |
| `--parallel=mpmd --num_stages=N --stage_fsdp` | `--pipeline_parallel=N` |
| `--num_stages=N --stages_per_mesh=K` | `--pipeline_parallel=N/K --num_stages=N` |
| `--parallel=dp --num_stages=N` | `--num_stages=N --no-fsdp` |
| `--tensor_parallel`, `--stage_layers`, `--schedule`, `--reduce_grads`, `--per_device`, `--mpmd_options` | the same |

Left out of the first version:

- **Hybrid sharding**, DP and FSDP together. It is a second data axis with a degree of its own,
  which issue #62 plans for runs across nodes.
- **Sequence parallelism** beside TP, which TorchTitan turns on by default, and **context and
  expert parallelism**. Each is one more axis or one more policy on an axis.
- **Runs across nodes**, and with them a degree per interconnect, such as MaxText's `ici_` and
  `dcn_`.
- **Rules written by the user** for the tensor placement, such as MaxText's
  `logical_axis_rules`: JAX-Titan keeps its one rule (3.3).
- **Device meshes of different shapes** for different stages.

### 3.2 The device meshes

A device mesh is the devices arranged along named axes, a `jax.sharding.Mesh`. A user writes none:
`parallel.resolve` builds them from the degrees.

- **One device mesh per `--pipeline_parallel`,** named `mesh0`, `mesh1` and so on, each over the
  next `data_parallel × tensor_parallel` devices of `jax.devices()`. Without a pipeline there is
  one.
- **Two axes, `data` and `tensor`,** in that order, with the degrees as their sizes. Neighbouring
  devices differ in their position on the tensor axis.
- **One shape.** Every device mesh has the same axes and sizes, so one configuration serves every
  stage. Shardy MPMD assumes as much: it partitions every stage against one representative mesh.

```
8 devices = 2 device meshes, each 2 along data and 2 along tensor

               mesh0                 mesh1
               tensor ->             tensor ->
  data      GPU 0  GPU 1          GPU 4  GPU 5
    |       GPU 2  GPU 3          GPU 6  GPU 7
```

The devices that differ only in their position on one axis are a group of that axis. A row above
is a group of the tensor axis and shares every layer. A column is a group of the data axis, and
its devices each take a share of the batch.

### 3.3 The tensor placement

A tensor placement says, for each axis of the device mesh, whether a tensor is sharded on one of
its dimensions along that axis or replicated along it. In JAX it is a `PartitionSpec` on a device
mesh. A user writes none, and neither does a model.

**The state.** A model names the logical axes of every parameter (1.3), and `parallel.tree_specs`
turns them into a tensor placement by one rule. The optimizer state mirrors the parameters.

| Axis of the device mesh | The dimension it cuts | When |
|---|---|---|
| `tensor` | the first one named `heads`, `kv_heads`, `mlp` or `vocab` | the degree of TP is above 1 |
| `data` | the first other one, never `layers`, which the model scans over | FSDP |
| neither | none: the tensor is replicated | |

For Llama 3.1 8B with FSDP on a device mesh of 4 along `data` and 2 along `tensor`:

| Parameter | Shape | Logical axes | Tensor placement |
|---|---|---|---|
| `layers/wq` | `[32, 4096, 4096]` | `layers`, `embed`, `heads` | `P(None, "data", "tensor")` |
| `layers/attn_norm` | `[32, 4096]` | `layers`, `embed` | `P(None, "data")` |
| `embed` | `[128256, 4096]` | `vocab_in`, `embed` | `P("data")` |
| `lm_head` | `[4096, 128256]` | `embed`, `vocab` | `P("data", "tensor")` |

- **A dimension is cut only by a degree that divides it.** On the data axis the rule then tries
  the next dimension, and a tensor with none stays replicated. On the tensor axis it does the same
  today, without a word. Proposed: a degree of TP that a model's shapes do not take is refused by
  the model's builder, before anything is compiled.
- **A model steers a single tensor by the names it gives.** Llama names its input embedding
  `vocab_in` and not `vocab`, so tensor parallelism leaves it replicated along the tensor axis.

**The batch** is sharded on its batch dimension along the data axis and replicated along the
tensor axis.

**The activations.** One constraint, `parallelism.constrain`, keeps the hidden states in the
batch's tensor placement where a stage begins and ends. With it FSDP gathers the weights and not
the activations. It also holds the hidden states replicated along the tensor axis there, which is
Megatron-LM's default; TorchTitan's default shards them on the sequence and MaxText's on their
features.

### 3.4 Propagation and partitioning

The tensor placement of every other tensor follows from the operands of the operation that makes
it, and where a tensor is not placed as its use needs, a conversion is inserted: a gather, a
reduction, or a reduction into slices. JAX-Titan leaves both to the compiler.

- **Every axis of a device mesh is of the type the compiler completes,** `AxisType.Auto`. Shardy
  propagates the tensor placements through the program, and XLA partitions it and issues the
  conversions.
- **JAX-Titan writes three things,** all of 3.3: the tensor placement of the state as the step
  takes and returns it, that of the batch, and the constraint on the hidden states. A model
  calls no collective.
- **Two regions are written by hand.** An operator kernel of `jax_titan.ops` brings its own rule
  of partitioning. The per-device copies of 3.6 run under `jax.vmap` or `jax.shard_map`.

MaxText makes the same choice for the same three strategies. For tensor parallelism TorchTitan
and Megatron-LM make the other one: the author of a layer writes each conversion in its forward.

What the tensor placements of 3.3 ask of the compiler:

| Strategy | Conversion |
|---|---|
| DP | the gradient of every parameter is reduced along the data axis |
| FSDP | a weight is gathered along the data axis before its use, and its gradient is reduced into slices |
| TP | the output of a pair of projections is reduced along the tensor axis |

### 3.5 The pipeline

Pipeline parallelism cuts the layers of the model into stages, where every other strategy cuts a
dimension of a tensor. It is no axis of a device mesh: every stage runs on a device mesh of its
own, with the whole configuration of 3.1 to 3.4 inside.

| Flag | Default | What it sets |
|---|---|---|
| `--pipeline_parallel=N` | 1 | the device meshes |
| `--num_stages` | `--pipeline_parallel` | the stages the model is cut into, a multiple of the device meshes. Stage `i` runs on device mesh `i % N`. More than one stage per device mesh takes a circular schedule, and is refused with another |
| `--stage_layers` | an even split | the layers of each stage |
| `--microbatches` | 8 | the microbatches of a step |
| `--schedule` | `ZERO_BUBBLE_H1` | the pipeline schedule, a name of Shardy's registry |

The step is one Shardy MPMD program:

- **Stages.** Every stage is a named computation assigned to its device mesh, and every
  microbatch a call with its own counter. Shardy cuts the step into fragments, one per stage,
  microbatch and direction, and the schedule orders them.
- **Transfers.** Where a tensor made on one device mesh is used on another, Shardy MPMD inserts a
  transfer: the hidden states forward, their gradients backward. A transfer changes no tensor
  placement, so every device sends its piece to the device at the same position of the next
  device mesh. The constraint of 3.3 gives the hidden states the same tensor placement on both
  sides.
- **Across the device meshes.** The inputs are placed on the first device mesh and the targets on
  the last. Every stage keeps its own optimizer state. The gradient norm is one norm over all
  stages: each sums its squares on its own device mesh, the sums meet on one, and the norm goes
  back to all.
- **Stages without a pipeline.** `--num_stages=N` with `--pipeline_parallel=1` holds the state
  stage by stage in one `jax.jit` program. It trains the same stages on the same weights and
  batches, and is the reference a pipeline is tested against.

### 3.6 The time of the conversions

The tensor placements say which conversions a stage has. In a pipeline they do not say when: a
step runs many microbatches. One flag settles it.

| `--reduce_grads` | The gradients of a stage | The weights under FSDP | What it asks of a model |
|---|---|---|---|
| `microbatch`, the default | reduced along the data axis in the backward fragment of every microbatch | gathered inside every fragment that uses them, and not kept beyond it | nothing |
| `step` | kept by each device, and reduced along the data axis once in a step | gathered once in a step into a copy for each device, and kept for the step | stage functions that run on one device's share of a microbatch, and a loss that is a mean over the same count on every device |

- **`microbatch` is the general form,** which every model with stages takes, and the default of
  the mainstream: TorchTitan's `fsdp_defer_gradient_reduction` and MaxText's
  `pipeline_fsdp_ag_once` are off. **`step` is the fast one.** In [../pipelines.md](../pipelines.md) it made a
  step 1.3 times faster for 10 to 15 GiB more per GPU, and with FSDP inside stages it held about
  three times the memory of `microbatch`.
- **With `step` a stage runs once per device,** on that device's copy of the parameters and its
  share of the microbatch. `--per_device` says how: `vmap` over the copies, or `shard_map` over the
  data axis, for operators without a batching rule. Under `shard_map` Shardy does not split a
  backward fragment, so a zero-bubble schedule runs like 1F1B. A model with frozen parameters
  takes `microbatch` alone.
- **Without a pipeline** a step is one batch and has one reduction, so there is nothing to choose.

### 3.7 The `Parallelism` and the model

**Pattern:** value object.

A `Parallelism` is what the flags and the devices of a run come to. It stands between a model and
a layout function, and each of the three owns one thing:

| | Owns | Code |
|---|---|---|
| **Model** | what can be made parallel: the logical axes of its parameters, and the stages it can be cut into | `jax_titan/models`, read through the contract (1.3) |
| **Parallelism** | what the run asks for: the degrees, the device meshes, the stages, the schedule, the time of the reduction | `jax_titan/parallel` |
| **Layout** | the two put together: the tensor placement of the state, and the step | `jax_titan/trainer/layout.py` |

A model names no flag and no device mesh, and `jax_titan.parallel` names no model and reads no
flag.

```python
# jax_titan/parallel/parallelism.py
@dataclasses.dataclass(frozen=True)
class Parallelism:
  pipeline_parallel: int        # device meshes
  data_parallel: int            # the size of the data axis of each
  tensor_parallel: int          # the size of the tensor axis of each
  fsdp: bool                    # the state sharded along the data axis, or replicated
  num_stages: int               # stages of the model, a multiple of pipeline_parallel
  stage_layers: tuple | None    # layers of each stage, or None for an even split
  schedule: str                 # the pipeline schedule
  reduce_grads: str             # "microbatch" or "step"
  meshes: dict                  # name -> jax.sharding.Mesh, the device meshes

  def constrain(self, x): ...   # the constraint of 3.3; nothing where a stage runs per device

def resolve(devices, *, pipeline_parallel=1, data_parallel=None, tensor_parallel=1, fsdp=True,
            num_stages=None, stage_layers=None, schedule="ZERO_BUBBLE_H1",
            reduce_grads="microbatch") -> Parallelism:
  ...                           # derives data_parallel, builds the device meshes
```

- **Made once, before the builder.** `build` resolves the `Parallelism` from the flags and the
  devices and gives it to the builder in place of the devices: every builder's `devices` (1.2)
  becomes `parallelism`.
- **What does not divide is refused before the builder.** `resolve` refuses devices that the degrees do
  not divide and stages that the device meshes do not divide, and `build` a batch that the degree
  of data parallelism does not divide.
- **The builder of a JAX-Titan model reads no flag of parallelism and makes no device mesh.** It
  gives the model
  `parallelism.num_stages`, `parallelism.stage_layers` and `parallelism.constrain`, and gives the
  `Parallelism` to the one entry of `trainer/layout.py`, `make_layout`, which is `spmd_layout`
  without a pipeline and `mpmd_layout` with one.
- **The layout functions take everything from it:** the device meshes, the tensor placement of
  every stage's state (`parallel.tree_specs` on that stage's device mesh), the schedule and the
  time of the reduction. Today `spmd_layout` shards the state under FSDP alone and `mpmd_layout`
  replicates the state of every stage.

What a model gives, strategy by strategy. The contract (1.3) keeps its members.

| For | The model gives | Through |
|---|---|---|
| DP | nothing | |
| FSDP | the logical axes of every parameter | `logical_axes` |
| TP | among them `heads`, `kv_heads`, `mlp` or `vocab`, on the dimensions to cut | `logical_axes` |
| PP | its layers cut into `num_stages` stages, with a parameter tree and a function for each | its class takes `num_stages` and `stage_layers`; `init`, `abstract`, `stage_fns` |
| `--reduce_grads=step` | stage functions that run on one device's share | the constraint is not given; where a device's copy is stacked follows from the logical axes |

- **A builder names what its model has been run with,** beyond DP and FSDP, as `_options` names
  its run options: `_strategies(args, parallelism, "stages", "tensor_parallel", "reduce_per_step")`.
  A `Parallelism` that asks for more is refused, in one place and one wording.
- **An adapter model takes DP and FSDP alone.** The exception is `maxdiffusion:ideogram4`, which
  keeps its pipeline. MaxText's and MaxDiffusion's models place their parameters themselves, so
  their builders give them `parallelism.fsdp` and a device mesh: the `Parallelism`'s, or for
  MaxText one of the same devices under MaxText's axis names.
- **A user sees what was resolved.** A run prints its `Parallelism` and records it in its
  `layout` event, beside the configuration. `--show_placement` prints the device meshes and the
  tensor placement of every parameter, and stops before anything is compiled. The tools that read
  a run's flags today, in `jax_titan/mlperf`, `jax_titan/planning` and `jax_titan/observability`,
  read the record.
- **A `Parallelism` is no part of a model's configuration** (1.4). A checkpoint is not tied to
  the degrees of DP and TP or to FSDP: restoring places the state on the tensor placements of the
  current `Parallelism`. It is tied to a pipeline or none, to the number of stages and to their
  layers, as today.

## 4. Parallelism: examples (proposed)

### 4.1 Commands

On 8 GPUs, the flags after `python -m jax_titan.trainer.train --model=llama3.1-8b`:

| Flags | PP × data × TP | Device meshes | The state | The step |
|---|---|---|---|---|
| none | 1 × 8 × 1 | one of 8 | sharded along `data` | one `jax.jit` program |
| `--no-fsdp` | 1 × 8 × 1 | one of 8 | replicated | one `jax.jit` program |
| `--tensor_parallel=2` | 1 × 4 × 2 | one of 4 × 2 | sharded along both axes | one `jax.jit` program |
| `--pipeline_parallel=2` | 2 × 4 × 1 | two of 4 | a stage's, sharded along `data` of its device mesh | one MPMD program |
| `--pipeline_parallel=2 --no-fsdp --reduce_grads=step` | 2 × 4 × 1 | two of 4 | a stage's, replicated on its device mesh | one MPMD program |
| `--pipeline_parallel=2 --tensor_parallel=2` | 2 × 2 × 2 | two of 2 × 2 | a stage's, sharded along both axes | one MPMD program |
| `--pipeline_parallel=2 --num_stages=4 --schedule=CIRCULAR` | 2 × 4 × 1 | two of 4, two stages on each | a stage's, sharded along `data` | one MPMD program |

### 4.2 The `Parallelism` in `build` and in a builder

```python
# jax_titan/trainer/builders.py
def build(args, devices, make_optimizer) -> tuple[Layout, Workload]:
  parallelism = parallel.resolve(
      devices, pipeline_parallel=args.pipeline_parallel, data_parallel=args.data_parallel,
      tensor_parallel=args.tensor_parallel, fsdp=args.fsdp, num_stages=args.num_stages,
      stage_layers=_stage_layers(args), schedule=args.schedule, reduce_grads=args.reduce_grads)
  ...                                             # the batch divides along the data axis
  return BUILDERS[models.module_of(args.model)](args, parallelism, make_optimizer)

def _llama(args, parallelism, make_optimizer):
  _strategies(args, parallelism, "stages", "tensor_parallel", "reduce_per_step")
  cfg = config.resolve(llama, args.model, overrides=_overrides(args))
  _needs_own_tokens(args, cfg.vocab_size)
  model = llama.Model(cfg, num_stages=parallelism.num_stages,
                      stage_layers=parallelism.stage_layers, dtype=_dtype(args),
                      remat=args.remat, constrain=parallelism.constrain)
  tokens, split_batch = ...                       # the spec and the split of a step's token windows
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch)
  work = Workload(num_params=cfg.num_params(), tokens_per_step=..., flops_per_step=...,
                  vocab_size=cfg.vocab_size, hardware_flops_per_step=...)
  return layout, work

# jax_titan/trainer/layout.py
def make_layout(args, parallelism, model, optimizer, inputs, targets, split_batch) -> Layout:
  if parallelism.pipeline_parallel == 1:
    return spmd_layout(args, parallelism, model, optimizer, inputs, targets, split_batch)
  return mpmd_layout(args, parallelism, model, optimizer, inputs, targets, split_batch)
```

The builder of a model without stages changes the same way and names no strategy:
`_strategies(args, parallelism)`.

### 4.3 Llama with stages

What a model adds to take a pipeline. Llama's functions take a stage today (2.1), and its class
gets the count:

```python
# jax_titan/models/llama.py
class Model:
  def __init__(self, config, *, num_stages=1, stage_layers=None, dtype=jnp.bfloat16, remat=True,
               constrain=None):
    self.config, self.num_stages = config, num_stages
    self.layers = stage_layer_counts(config, num_stages, stage_layers)   # decoder layers of each stage
    ...

  def init(self, seed=0):                         # the whole model first, so that every split
    whole = jax.jit(lambda key: init_stage_params(self.config, key, 0, 1))(jax.random.key(seed))
    return split(whole, self.layers)              # starts from the same weights; split is new

  def abstract(self, seed=0): ...                 # the shapes of init(seed)

  def stage_fns(self):                            # stage 0 embeds; the last has the head and the loss
    return [functools.partial(stage_forward, cfg=self.config, stage=i,
                              num_stages=self.num_stages, ...)
            for i in range(self.num_stages)]
```

`stage_forward` gets the default `targets=None`: a stage before the last is called without
targets. `logical_axes` is as today: it names `heads`, `kv_heads`, `mlp` and `vocab`, so Llama
takes tensor parallelism without a change.

### 4.4 One command, down to the program

```
flags          --model=llama3.1-8b --pipeline_parallel=2      on 8 GPUs, 8 microbatches of 4 sequences
parallelism    Parallelism(pipeline_parallel=2, data_parallel=4, tensor_parallel=1, fsdp=True,
                           num_stages=2, schedule="ZERO_BUBBLE_H1", reduce_grads="microbatch", ...)
device meshes  mesh0 = GPUs 0-3, mesh1 = GPUs 4-7, each 4 along data and 1 along tensor
model          llama.Model(cfg, num_stages=2): 16 layers a stage, embed on stage 0, lm_head on stage 1
state          layers/wq  [16, 4096, 4096]   (layers, embed, heads)   P(None, "data")   on its stage's device mesh
               embed      [128256, 4096]     (vocab_in, embed)        P("data")         on mesh0
               lm_head    [4096, 128256]     (embed, vocab)           P("data")         on mesh1
batch          tokens     [8, 4, 2048]                                P(None, "data")   on mesh0, targets on mesh1
step           mpmd.jit(make_train_step(model.stage_fns(), optimizer),
                        make_config(parallelism.meshes, "ZERO_BUBBLE_H1", num_stages=2))
below          Shardy MPMD: the fragments of 2 stages and 8 microbatches in the schedule's order, and a
               transfer of the hidden states at the stage boundary
               Shardy and XLA, in each device mesh: the weights gathered along data in every fragment,
               their gradients reduced into slices
```

With `--tensor_parallel=2` added, the device meshes are 2 along `data` and 2 along `tensor`, and
the three leaves get `P(None, "data", "tensor")`, `P("data")` and `P("data", "tensor")`: the
embedding names no tensor-parallel axis and stays replicated along the tensor axis.
