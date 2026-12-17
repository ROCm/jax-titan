# Adding a model and its parallel strategies

A model enters JAX-Titan in three places: its module in `jax_titan/models`,
its names in one table, and its builder in the trainer. The trainer's loop
names no model: it finds the builder by the model's module, and the builder
gives the model to a layout.

```
--model=llama3.1-8b
  -> MODELS["llama3.1-8b"] = "llama"                the table of names
  -> BUILDERS["llama"] = _llama                     the table of builders
  -> _llama(args, parallelism, make_optimizer)      makes llama.Model(cfg, ...)
  -> make_layout(args, parallelism, model, ...)     places the training state and makes the step
```

A model that does this much trains under data parallelism (DP) and under
fully sharded data parallelism (FSDP). Tensor parallelism (TP) and pipeline
parallelism (PP) each ask the model for one thing more, and its builder for
one name ([2](#2-parallel-strategies)).

Llama, `jax_titan/models/llama.py`, takes every strategy and is the example
on this page, which uses four terms:

- **Device mesh:** the devices of a run as a grid with the axes `data` and
  `tensor`. A pipeline has several.
- **Tensor placement:** along which axis of the device mesh each dimension of
  a tensor is sharded.
- **Degree:** the number of devices a strategy spreads over. The degrees of a
  run multiply to its devices.
- **Stage:** a run of consecutive layers of a model, with its own parameters.
  A model without a pipeline is one stage.

[pipelines.md](pipelines.md) has the flags of a run, and
[design/models_and_parallelism.md](design/models_and_parallelism.md) the
design.

## 1. A new model

### The module

A JAX-Titan model is `jax_titan/models/<name>.py`. It holds:

- **The configuration:** a frozen dataclass, `<Name>Config`, whose fields are
  the structural keys of the model's source under the source's names, and
  `CONFIGS`, the configurations by the names `--model` takes. A value that
  follows from other fields is a property, and `__post_init__` refuses what
  the module does not implement.
- **The parameters and the forward:** functions over a tree of fp32 arrays.
  Operators come from `jax_titan.ops`, never from a kernel library, and the
  loss from `jax_titan/models/losses.py`.
- **`class Model`:** what the trainer reads, with the members of
  `jax_titan/models/contract.py`.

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

def init_stage_params(cfg, key, stage, num_stages, layers=None) -> dict: ...   # fp32 parameters
def stage_forward(params, inputs, targets, *, cfg, stage, num_stages, ...): ...
def logical_axes(path, leaf): ...
def decays(path, leaf) -> bool: ...

class Model:
  logical_axes = staticmethod(logical_axes)
  decays = staticmethod(decays)

  def __init__(self, config, *, num_stages=1, layers=None, dtype=jnp.bfloat16, remat=True,
               constrain=None): ...
  def init(self, seed=0): ...
  def abstract(self, seed=0): ...
  def stage_fns(self): ...
```

| Member | What it gives |
|---|---|
| `config` | the configuration, which a run records |
| `init(seed)` | the parameters of each stage, a tuple of trees |
| `abstract(seed)` | their shapes and dtypes, without initializing |
| `stage_fns()` | one function per stage, `fn(params, x)`; the last is `fn(params, x, targets)` and returns the loss |
| `logical_axes(path, leaf)` | a name, or `None`, for each dimension of a parameter |
| `decays(path, leaf)` | whether a parameter takes weight decay |

A model without a pipeline is one stage: `init` returns a tuple of one tree,
and `stage_fns` a list of one function, which takes the targets and returns
the loss. Three points beyond the table:

- **`init` is plain JAX.** The layout compiles it with the tensor placements
  of the parameters as its outputs, so the parameters are made on the devices
  that hold them.
- **`logical_axes` names `layers` on a dimension the model scans over,**
  which FSDP then leaves whole. It may give `None` for every other dimension:
  the other names are for TP ([2](#2-parallel-strategies)).
- **The model applies `constrain` to its activations.** The builder passes it
  in. It keeps an activation in the batch's tensor placement, so that under
  FSDP the weights are gathered and not the activations.

A layout uses more members of a model that has them: `load(path)` for
`--init_from`, `merge(stage_params)` for `--save_params`, for a model that
trains only part of its parameters `is_frozen(path)` with `dtype` and
`place(path, targets)`, `default_region` for `--quantization`, and
`delayed_state_layers(quantizes)` for `--quantization=fp8_delayed`, which
Llama alone has: the weights of its linear layers in the region, each with
the number of layers that stack it. Its stage function finds their states in
`params["delayed_state"]` and hands each call its own as `state`.

**Quantization asks the model for names.** Every call of `ops.linear` and
`ops.swiglu` gives its linear layer a name, and `default_region` lists the
names, or dotted prefixes of names, that a recipe covers unless the run says
otherwise ([design/quantization.md](design/quantization.md)). A call without
a name is never quantized.

```python
# jax_titan/models/llama.py
q = ops.linear(x, p["wq"], name="attn.q")                           # and attn.k, attn.v, attn.o
y = ops.swiglu(x, p["w_gate"], p["w_up"], p["w_down"], name="mlp")  # three linear layers, one name

class Model:
  default_region = ("attn", "mlp")
```

A model with published weights or with generation is a package,
`jax_titan/models/<name>/`: `model.py` for the above, `weights.py` for its
published weights (their config and their tensors as the model's parameters)
and `generate.py`, run as `python -m jax_titan.models.<name>.generate`. Its
`__init__.py` exports the names of `model.py` and `weights.py`, so the
package is used as a module is. `jax_titan/models/weights.py` reads
safetensors files and saves and restores parameters for every model. A
model's module imports no other model's.

### The names

Add the names of `CONFIGS` to `MODELS` in `jax_titan/models/__init__.py`,
each with the module that implements it:

```python
MODELS = {
    "llama3.1-8b": "llama",
    "llama3-test": "llama",
    ...
}
```

`tests/test_models.py` holds the two together, and the help of `--model` is
made from the table.

### The builder

A builder makes the model for a run. It takes the flags, the run's
`Parallelism` and the trainer's `make_optimizer`, and returns a `Layout` and
a `Workload` (`jax_titan/trainer/layout.py`):

- **`Parallelism`:** the degrees, the stages and the device meshes of the
  run, which `jax_titan.parallel.resolve` makes from the flags and the
  devices.
- **`make_optimizer(decays)`:** the optimizer for the model's `decays`.
- **`Layout`:** how the training state is placed and stepped.
- **`Workload`:** what one step processes.

Add the builder to `jax_titan/trainer/builders.py` and to `BUILDERS`, under
the module's name. Llama's, shortened:

```python
def _llama(args, parallelism, make_optimizer):
  _options(args, "dtype", "eval_samples", "eval_batch_size", "synthetic_warmup")
  _no_init_from(args)
  parallelism = _takes(args.model, parallelism, "stages", "pipeline_fsdp", "tensor_parallel",
                       "reduce_per_step")
  cfg = config.resolve(llama, args.model, overrides=_overrides(args))
  _divides(args.model, parallelism.tensor_parallel, query_heads=cfg.num_query_heads, ...)
  model = llama.Model(cfg, num_stages=parallelism.num_stages, layers=parallelism.stage_layers,
                      dtype=_dtype(args), remat=args.remat, constrain=parallelism.constrain)
  tokens, split_batch = _token_batches(args)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch)
  work = Workload(num_params=..., tokens_per_step=..., flops_per_step=..., vocab_size=...)
  return layout, work
```

| Lines | What they do | In a new model's builder |
|---|---|---|
| `_options`, `_no_init_from` | refuse the run options of other models, and `--init_from` for a model that reads no parameters | `_options` with the run options the model takes |
| `_takes`, `_divides` | `_takes` names the strategies the model has run with, and `_divides` checks the degree of TP against the configuration ([2](#2-parallel-strategies)) | `parallelism = _takes(args.model, parallelism)`, which is DP and FSDP |
| `config.resolve` | the configuration: the entry of `CONFIGS`, or the config of the published weights that `--init_from` names, with the fields of `--model_overrides`. A key that is not a field is refused | the same |
| `llama.Model(...)` | the model of this run: its stages, its compute dtype and the constraint | `Model(cfg, dtype=_dtype(args), remat=args.remat, constrain=parallelism.constrain)` |
| `_token_batches` | the specification of a step's inputs and targets, and the split of a host batch into them | its own, with `Workload.next_batch`, for a model that does not train on token windows |
| `make_layout` | places the training state and makes the step: one `jax.jit` program without a pipeline, one Shardy MPMD program with one. It reads the model through the contract alone | the same |
| `Workload` | what a step processes: its tokens and its FLOPs | the same |

A run option that is no field of the configuration, such as the compute
dtype, is a flag of the trainer, and `_options` names the ones a model takes.

With the module, the names and this builder, `--model=<name>` trains under
FSDP, and under DP with `--data_parallel`.

## 2. Parallel strategies

### A model's part in each strategy

A strategy is a flag of the run
([pipelines.md](pipelines.md#running-a-pipeline)). A model takes one when its
module gives what the strategy needs and its builder names it in `_takes`:

| Strategy | The model gives | Its builder names | Taken by |
|---|---|---|---|
| DP | nothing | nothing | every model |
| FSDP | `layers` on a dimension it scans over, and the constraint on its activations ([1](#the-module)) | nothing | every model |
| TP | the names `heads`, `kv_heads`, `mlp` or `vocab` on the dimensions to shard | `tensor_parallel`, and `_divides` | Llama |
| PP | its layers cut into stages | `stages` | Llama, Ideogram 4, Command A+ |
| FSDP inside a pipeline | nothing more | `pipeline_fsdp` | Llama |
| Gradients reduced once per step, in a pipeline | stage functions that take and return one array, and no frozen parameters | `reduce_per_step` | Llama |

`_takes` records what a model has run with. The trainer refuses the rest with
a message that names the model, such as `flux-dev has not run with TP`.

### TP: the logical axes

A logical axis is the name a model gives to a dimension of a parameter. One
rule, `jax_titan.parallel.RULE`, reads the names and chooses for each
dimension the axis of the device mesh it is sharded along:

- **TP** shards the first dimension named `heads`, `kv_heads`, `mlp` or
  `vocab` along `tensor`.
- **FSDP** shards the first other dimension that its degree divides along
  `data`, and never one named `layers`.

Llama names every dimension of its parameters:

```python
# jax_titan/models/llama.py
_LAYER_AXES = {                       # a layer's parameters, after the leading `layers`
    "wq": ("embed", "heads"),
    "wk": ("embed", "kv_heads"),
    "wo": ("heads", "embed"),
    "w_gate": ("embed", "mlp"),
    "w_down": ("mlp", "embed"),
    ...
}
_OTHER_AXES = {
    "embed": ("vocab_in", "embed"),
    "final_norm": ("embed",),
    "lm_head": ("embed", "vocab"),
}
```

One parameter of Llama 3.1 8B on 8 GPUs with `--tensor_parallel=2`:

```
parameter           layers/wq                  [32, 4096, 4096]
logical axes        (layers, embed, heads)
TP                  heads   -> tensor, of 2    the first of the four names
FSDP                embed   -> data, of 4      the first other one; layers is never sharded
tensor placement    P(None, "data", "tensor")
```

- **The rule reads these five names,** and every other name is for the
  reader.
- **A model steers a single parameter by its names.** Llama names its input
  embedding `vocab_in` and not `vocab`, so TP does not shard it.
- **The builder names `tensor_parallel`,** and checks the degree with
  `_divides` against the counts of the configuration. A name does not say how
  many units a dimension holds: `heads` names a dimension of heads times
  their width.
- **`--show_placement`** prints the device meshes and the tensor placement of
  every parameter, and stops before the run. It shows what the names give.

### PP: the stages

A pipeline runs the stages of a model on its device meshes, stage `i` on
device mesh `i % pipeline_parallel`. The model cuts itself into stages: its
class takes the number of stages and the layers of each, and `init`,
`abstract` and `stage_fns` give one entry per stage. Llama's:

```python
# jax_titan/models/llama.py
class Model:
  def __init__(self, config, *, num_stages=1, layers=None, dtype=jnp.bfloat16, remat=True,
               constrain=None):
    self.config, self.num_stages = config, num_stages
    self.layers = stage_layer_counts(config, num_stages, layers)   # decoder layers of each stage
    ...

  def init(self, seed=0):
    key = jax.random.key(seed)
    return tuple(init_stage_params(self.config, key, i, self.num_stages, self.layers)
                 for i in range(self.num_stages))

  def stage_fns(self): ...            # stage 0 embeds the tokens; the last has the head and the loss
  def merge(self, stage_params): ...  # for --save_params: the parameters as one stage
```

- **What a stage function returns is what the next one takes.** A stage of
  Llama passes on the activations of its last layer.
- **A layer draws its weights from the seed and its index in the whole
  model:** each of its parameters from a key of its own, folded with the
  index, `jax.random.fold_in(ks[i], layer)`. A stage then draws only its own
  layers, and a seed gives the same weights for every cut.
- **The builder gives the class** `parallelism.num_stages` and
  `parallelism.stage_layers`, and names `stages`.
- **The same stages without a pipeline,** `--num_stages` without
  `--pipeline_parallel`, are one `jax.jit` program on one device mesh: the
  reference a pipeline is tested against.

### Inside a pipeline: FSDP and the reduction of gradients

Inside the device meshes of a pipeline a model runs with DP. Two names of
`_takes` give it more:

- **`pipeline_fsdp`:** FSDP inside the device meshes, which is what a
  pipeline's flags ask for by default. A model without the name is run with
  `--data_parallel` and the devices of one device mesh.
- **`reduce_per_step`:** `--reduce_grads=step`. Each device of a data axis
  trains its own copy of a stage's parameters, and the gradients are reduced
  once per step and not in every microbatch. A stage function then runs on
  one device's share of a microbatch: it takes and returns one array, and
  constrains no tensor placement but through `constrain`, which does nothing
  there. A model with frozen parameters reduces in every microbatch.

`_takes` settles the default of `--reduce_grads`: `step` for a model that
names `reduce_per_step`, and `microbatch` for the others.

### A strategy for a model that exists

A model takes a further strategy in the same two places: its module gives
what the table asks, and its builder names the strategy in `_takes`. The
trainer, the layouts and the other models do not change. The name is a claim,
which the tests of [4](#4-tests-and-pages) back.

## 3. A model of another repository

An adapter runs a model of another repository as that repository wrote it. It
is a module of `jax_titan/models/adapters`, named in `SOURCES` under its
source, with a builder under the adapter's module:
`--model=maxtext:llama3.1-8b` finds `SOURCES["maxtext"]`, then `_maxtext`.

- **Its class is `AdapterModel`,** with the members of the contract. Its
  `config` is an `AdapterConfig`: the source, the model's name there and the
  overrides the user gave. The source's own configuration stays inside the
  adapter.
- **The model stays the source's:** its initialization, its parameter names
  and its layers. The adapter adds the loss, from `models/losses.py`, and
  names `layers` on a dimension the source scans over.
- **An adapter takes DP and FSDP:** its builder writes
  `_takes(args.model, parallelism)`. TP and PP need the names and the stages
  of [2](#2-parallel-strategies) inside the model, and a model written that
  way is a JAX-Titan model.
- **An adapter can bring a device mesh.** MaxText builds its layers on one
  with its own axis names: `_maxtext` makes it over `parallelism.devices` and
  gives it to the model and to `make_layout`.

[adapters](adapters) has a page for each source.

## 4. Tests and pages

`python -m pytest tests/` runs on 8 CPU devices. By what was added:

| Added | Tests |
|---|---|
| A model | `tests/test_models.py` checks its names, its builder and its imports without a change to the file, and the contract once the model is added to `test_models_meet_the_contract`. The model's own tests set it against its reference implementation, check that every parameter is sharded under FSDP and that only its norms take no weight decay, and train it through the trainer and resume it. `tests/test_quantization.py` gets a case with the names of its linear layers and its default region |
| TP | the degree its builder refuses, in `tests/test_parallelism.py`, and a case with `--tensor_parallel` among the parity tests of the next row |
| PP | a case in `tests/test_mpmd_parity.py`: four steps of the pipeline give the losses, the gradient norms and the parameters of the same stages in one `jax.jit` program, in fp32 with SGD. In `tests/test_parallelism.py`, a seed gives the same weights for every cut |
| An adapter | its own test file: the contract (`test_meets_the_contract`), the refusal of TP and of a pipeline, the loss and the gradients of the source's own model, and FSDP against DP |

- **On GPUs.** A test that needs a GPU is marked `gpu`, or `gpu(n)` for n
  GPUs, and runs with `python -m pytest tests/ --gpus=N`. The CPU tests say
  that a strategy computes what it should. What it costs is measured by a run
  at real size on an idle node, against the same model without the strategy
  on the same stack.
- **Pages.** A recipe page in `docs/recipes/` says how to train the model and
  what was measured. [pipelines.md](pipelines.md#running-a-pipeline) says
  which model takes which strategy, and gets the new one.

## 5. A new strategy

A strategy that places the training state by the names of its dimensions, as
TP does, is a change in four places:

- **The flag:** `jax_titan/trainer/train.py`, and the call of
  `parallel.resolve` in `build`.
- **The degree and the axis of the device mesh:** the `Parallelism`, in
  `jax_titan/parallel/parallelism.py`.
- **A row of `RULE`,** which says the dimension the strategy shards and the
  axis it shards it along: `jax_titan/parallel/sharding.py`.
- **A name for `_takes`,** so that a model that has not run with the strategy
  refuses it: `jax_titan/trainer/builders.py`.

No model changes but the ones that take the strategy. No strategy has been
added since the four of this page, so the list says where to look and is not
a tested recipe. A strategy that also shards activations, as sequence
parallelism would, needs names for them too, which a model does not give yet.
[The design](design/models_and_parallelism.md#61-limits) has what the first
version leaves out.
