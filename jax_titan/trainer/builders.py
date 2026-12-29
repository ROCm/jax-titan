"""The trainer's builders: one function per JAX-Titan model and per repository
of models. A builder makes, from the flags and the `Parallelism` of the run
(`jax_titan.parallel`), the model that `--model` names and gives both to
`make_layout`; it returns the `Layout` and the `Workload`
(`jax_titan.trainer.layout`). `build` resolves the `Parallelism` and finds the
builder in `BUILDERS` by the module that implements the model
(`jax_titan.models`).

A builder says what its model has been run with, through `_takes`: beyond data
parallelism and FSDP on one device mesh, which every model takes, more than
one stage, FSDP inside a pipeline, tensor parallelism, and gradients reduced
once per step. A `Parallelism` that asks for anything else is refused.

A model of another repository trains as one stage, the repository's model
called whole: `--model=maxtext:<name>` a MaxText model config (e.g.
`maxtext:llama3.1-8b` or `maxtext:qwen3-8b`) on the token data,
`--model=maxdiffusion:<name>` FLUX.1 (`flux-dev`, `flux-schnell`) or Wan 2.1
(`wan2.1-t2v-1.3b`) on synthetic rectified-flow batches,
`--model=transformers:<name>` a decoder-only causal language model of Hugging
Face transformers, a directory with a `config.json`, a model type or a model
on the Hub, and `--model=diffusers:<name>` a denoiser of diffusers on synthetic
batches. The last two run through torchax (`models/adapters/torch_bridge.py`)
and rematerialize through the library's own gradient-checkpointing switch.
MaxText's and MaxDiffusion's FLUX.1 attention is their own JAX implementation
unless the ops policy names attention.

`--model=llama3.1-8b` trains JAX-Titan's Llama (`jax_titan.models.llama`) on
token windows, with every strategy. `--model=ideogram4` trains JAX-Titan's own
Ideogram 4 (`jax_titan.models.ideogram`) on synthetic rectified-flow batches or
on a cache of image tokens and text features (`jax_titan.data.ideogram`), and
`--model=maxdiffusion:ideogram4` the model of MaxDiffusion's Ideogram branch
on the same batches; `--model=command-a-plus` trains JAX-Titan's Command A+
(`jax_titan.models.command_a`) on token windows or on a cache of conversations
(`jax_titan.data.command_a`). These three run as one stage or as a pipeline
with data parallelism inside each stage, Command A+ only with its embedding
frozen. Ideogram 4's attention does not follow the ops policy: JAX-Titan's
model passes a mask, which the providers decline, and the branch's model runs
its own attention. `--model=flux-dev` and `flux-schnell` train JAX-Titan's own
FLUX.1 (`jax_titan.models.flux`) on the synthetic batches of the two FLUX.1
adapters, as one stage. `--model=qwen3-30b-a3b` trains JAX-Titan's Qwen3 with a
mixture of experts (`jax_titan.models.qwen3_moe`) on token windows, as one
stage.

The same stages without a pipeline, `--num_stages` without
`--pipeline_parallel`, are one `jax.jit` program on one device mesh: the
reference a pipeline is tested against.
"""

import dataclasses
import json
import os

from jax_titan import models
from jax_titan.models import config
from jax_titan.models.config import AdapterConfig
from jax_titan.trainer.layout import EVAL_STEPS
from jax_titan.trainer.layout import Layout
from jax_titan.trainer.layout import make_layout
from jax_titan.trainer.layout import region_entries
from jax_titan.trainer.layout import Workload


def _overrides(args) -> dict:
  return json.loads(args.model_overrides) if args.model_overrides else {}


def _adapter_config(args, source: str) -> AdapterConfig:
  """What a run records of an adapter model's configuration: the source, the model's name
  there and the overrides the user gave, by name. A run option such as `--seq_len` is no
  part of it."""
  given = {k: tuple(v) if isinstance(v, list) else v for k, v in _overrides(args).items()}
  return AdapterConfig(source, args.model.partition(":")[2], tuple(sorted(given.items())))


def _options(args, *taken):
  """Refuses the run options of other models: the flags `--dtype`, `--freeze`,
  `--image_tiles`, `--timestep_mean`, `--timestep_std`, `--eval_samples`,
  `--eval_batch_size` and `--synthetic_warmup` but for those `taken`."""
  for flag in ("dtype", "freeze", "image_tiles", "timestep_mean", "timestep_std", "eval_samples",
               "eval_batch_size", "synthetic_warmup"):
    if flag not in taken and getattr(args, flag) not in ("", 0, None):
      raise NotImplementedError(f"{args.model} takes no --{flag}")


def _dtype(args):
  import jax.numpy as jnp  # pylint: disable=g-import-not-at-top

  return jnp.dtype(args.dtype or "bfloat16")


def _stage_layers(args):
  return tuple(int(n) for n in args.stage_layers.split(",")) if args.stage_layers else None


def _mpmd_options(args) -> tuple:
  return tuple(json.loads(args.mpmd_options).items()) if args.mpmd_options else ()


def _num_params(shapes) -> int:
  import jax  # pylint: disable=g-import-not-at-top

  return sum(x.size for x in jax.tree.leaves(shapes))


def _token_batches(args):
  """The spec of a step's token windows, inputs and targets alike, and the
  function that splits a host batch of windows of `seq_len + 1` into them."""
  import jax  # pylint: disable=g-import-not-at-top
  import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
  from jax_titan import mpmd as jt_mpmd  # pylint: disable=g-import-not-at-top

  mb, num_mb, seq = args.microbatch_size, args.microbatches, args.seq_len
  tokens = (jax.ShapeDtypeStruct((num_mb, mb, seq), jnp.int32),
            jax.sharding.PartitionSpec(None, jt_mpmd.DATA_AXIS, None))

  def split_batch(batch):
    batch = batch.reshape(num_mb, mb, seq + 1)
    return batch[..., :-1], batch[..., 1:]

  return tokens, split_batch


def _needs_own_tokens(args, vocab_size: int):
  """Refuses the default token files, which hold Llama 3's tokens, for another vocabulary."""
  from jax_titan.models import llama  # pylint: disable=g-import-not-at-top

  own_tokens = vocab_size != llama.CONFIGS["llama3.1-8b"].vocab_size
  held_out = args.eval_every and args.data != "synthetic" and not args.eval_data
  if own_tokens and (not args.data or held_out):
    raise ValueError(
        f"{args.model} does not read Llama 3's tokens, which the default --data and --eval_data "
        "hold: name its own token files (python -m jax_titan.data.text --tokenizer)")


def _takes(model: str, parallelism, *names: str):
  """`parallelism` for a model that has been run with what `names` say, beyond
  data parallelism and FSDP on one device mesh: `stages` (more than one
  stage), `pipeline_fsdp` (FSDP inside a pipeline), `tensor_parallel`, and
  `reduce_per_step` (gradients reduced once per step).

  Refuses a `Parallelism` that asks for anything else, and settles
  `reduce_grads` in a pipeline: `step` for a model that takes it, else
  `microbatch`.
  """
  p = parallelism
  pipeline = p.pipeline_parallel > 1
  if p.num_stages > 1 and "stages" not in names:
    raise NotImplementedError(
        f"{model} has no stages: no --pipeline_parallel and no --num_stages")
  if p.stage_layers and "stages" not in names:
    raise NotImplementedError(f"{model} has no stages: no --stage_layers")
  if pipeline and p.fsdp_parallel > 1 and "pipeline_fsdp" not in names:
    raise NotImplementedError(
        f"{model} has not run with FSDP inside a pipeline: write "
        f"--data_parallel={p.fsdp_parallel}")
  if p.tensor_parallel > 1 and "tensor_parallel" not in names:
    raise NotImplementedError(f"{model} has not run with TP")
  if p.reduce_grads == "step" and "reduce_per_step" not in names:
    raise NotImplementedError(
        f"{model} has not run with gradients reduced once per step: --reduce_grads=microbatch")
  if pipeline and p.reduce_grads is None:
    p = dataclasses.replace(
        p, reduce_grads="step" if "reduce_per_step" in names else "microbatch")
  return p


def _divides(model: str, degree: int, **counts: int):
  """Refuses a degree of tensor parallelism that does not divide every one of
  `counts`, the units of the model's configuration that it splits."""
  for name, count in counts.items():
    if count % degree:
      raise ValueError(
          f"--tensor_parallel={degree} does not divide the {count} {name} of {model}")


def _quantization(args, parallelism):
  """Refuses what `--quantization` does not take: a region without a recipe,
  another `--dtype` than bfloat16, a model of another repository,
  `fp8_delayed` with a pipeline, `fp8` on `te` with FSDP, and an entry of
  `--quantization_include` or `--quantization_exclude` for a stage that the
  run does not have. A model without the state of `fp8_delayed` is refused
  where its layout is made."""
  from jax_titan.ops import registry  # pylint: disable=g-import-not-at-top

  if not args.quantization:
    if args.quantization_include or args.quantization_exclude:
      raise ValueError("--quantization_include and --quantization_exclude change the region of "
                       "--quantization, which the run does not set")
    return
  if args.dtype not in ("", "bfloat16"):
    raise ValueError(f"--quantization={args.quantization} takes --dtype=bfloat16, not {args.dtype}")
  if models.module_of(args.model).startswith("adapters."):
    raise NotImplementedError(
        f"{args.model} runs its own linear layers, which no recipe reaches: no --quantization")
  # A stage of a pipeline runs once per microbatch, and each run would write the state.
  if args.quantization == "fp8_delayed" and parallelism.pipeline_parallel > 1:
    raise NotImplementedError(
        "--quantization=fp8_delayed has not run with a pipeline: use --quantization=fp8")
  # TE decodes the gathered shards of a weight with one device's scale.
  policy = registry.Policy.parse(args.ops)
  te = any("te" in prefs.get(op, ())
           for prefs in (policy.prefs, *policy.stages.values()) for op in ("linear", "swiglu"))
  if args.quantization == "fp8" and te and parallelism.fsdp_parallel > 1:
    raise NotImplementedError(
        "--quantization=fp8 on te is wrong with FSDP (docs/design/quantization.md, 4.1): use "
        "--data_parallel, or xla for linear and swiglu")
  for flag in ("quantization_include", "quantization_exclude"):
    for entry in region_entries(getattr(args, flag)):
      stage = registry.entry_stage(entry)
      if stage is not None and stage >= parallelism.num_stages:
        raise ValueError(f"--{flag}={entry} names stage {stage}, and the run has "
                         f"{parallelism.num_stages} stage(s)")


def _ops(args, reached: bool):
  """Refuses `--ops` for a model whose operators `jax_titan.ops` cannot reach."""
  if args.ops and not reached:
    raise NotImplementedError(f"{args.model} runs its own operators: no --ops")


def _no_init_from(args):
  """Refuses `--init_from` for a model that reads no parameters."""
  if args.init_from:
    raise NotImplementedError(
        "--init_from loads parameters of maxtext: and transformers: models, ideogram4, "
        "command-a-plus and qwen3-30b-a3b")


def _synthetic_only(args):
  """Refuses `--data` for a model that trains on synthetic batches alone."""
  if args.data not in ("", "synthetic"):
    raise NotImplementedError(f"{args.model} trains on synthetic batches only")


def _routed_attention():
  """`jax_titan.ops.attention` when the ops policy names attention, else None.

  Unrouted, a reference model keeps its own attention implementation.
  """
  from jax_titan import ops  # pylint: disable=g-import-not-at-top

  policy = ops.current_policy()
  routed = "attention" in policy.prefs or any("attention" in s for s in policy.stages.values())
  return ops.attention if routed else None


def _maxtext(args, parallelism, make_optimizer):
  from jax_titan.models.adapters import maxtext as mt  # pylint: disable=g-import-not-at-top

  name = args.model.partition(":")[2]
  _options(args)
  parallelism = _takes(args.model, parallelism)
  if not args.remat:
    raise NotImplementedError(
        f"{args.model}: MaxText rematerializes its scanned layers under every remat_policy")
  overrides = {"remat_policy": "full", **_overrides(args), "max_target_length": args.seq_len}
  cfg = mt.config(name, **overrides)
  _needs_own_tokens(args, cfg.vocab_size)
  mesh = mt.mesh(cfg, parallelism.devices)
  model = mt.AdapterModel(_adapter_config(args, "maxtext"), cfg, mesh,
                          attention=_routed_attention(), fsdp=parallelism.fsdp_parallel > 1)
  tokens, split_batch = _token_batches(args)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch, mesh=mesh)
  tokens_per_step = args.microbatches * args.microbatch_size * args.seq_len
  work = Workload(
      num_params=_num_params(model.abstract(args.seed)),
      tokens_per_step=tokens_per_step,
      flops_per_step=model.flops_per_token() * tokens_per_step,
      vocab_size=cfg.vocab_size,
  )
  return layout, work


def _transformers(args, parallelism, make_optimizer):
  from jax_titan.models.adapters import transformers as hf  # pylint: disable=g-import-not-at-top

  name = args.model.partition(":")[2]
  _options(args, "dtype")
  parallelism = _takes(args.model, parallelism)
  _ops(args, False)
  overrides = _overrides(args)
  cfg = hf.config(name, **overrides)
  if cfg.model_type not in hf.VERIFIED:
    raise NotImplementedError(
        f"{args.model} is of transformers' model type {cfg.model_type!r}, which was not "
        f"compared with PyTorch through torchax: {', '.join(hf.VERIFIED)}")
  vocab_size = hf.vocab_size(cfg)
  _needs_own_tokens(args, vocab_size)
  model = hf.causal_lm(_adapter_config(args, "transformers"), cfg, seed=args.seed,
                       dtype=_dtype(args), remat=args.remat, init_from=args.init_from)
  tokens, split_batch = _token_batches(args)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch)
  work = Workload(
      num_params=_num_params(model.abstract(args.seed)),
      tokens_per_step=args.microbatches * args.microbatch_size * args.seq_len,
      flops_per_step=None,
      vocab_size=vocab_size,
  )
  return layout, work


def _batch_specs(batches):
  """The specs of a family's batches (`jax_titan.data.diffusion`): inputs and target."""
  import jax  # pylint: disable=g-import-not-at-top
  import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
  from jax_titan import mpmd as jt_mpmd  # pylint: disable=g-import-not-at-top

  P = jax.sharding.PartitionSpec  # pylint: disable=invalid-name
  x, target = batches.next_batch(0)

  def spec(name, a):
    return (jax.ShapeDtypeStruct(a.shape, jnp.float32),
            P() if name in batches.constants else P(None, jt_mpmd.DATA_AXIS))

  return {k: spec(k, v) for k, v in x.items()}, spec("", target)


def _flux_batches(args, *, in_channels, joint_attention_dim, pooled_projection_dim,
                  guidance_embeds):
  """FLUX.1's batches at `--resolution` and `--text_tokens`, and its text tokens."""
  from jax_titan.data import diffusion  # pylint: disable=g-import-not-at-top

  text_tokens = args.text_tokens or (512 if guidance_embeds else 256)
  batches = diffusion.flux(
      args.seed, (args.microbatches, args.microbatch_size), image_side=args.resolution // 16,
      text_tokens=text_tokens, in_channels=in_channels, joint_attention_dim=joint_attention_dim,
      pooled_projection_dim=pooled_projection_dim, guidance_embeds=guidance_embeds)
  return batches, text_tokens


def _diffusers(args, parallelism, make_optimizer):
  from jax_titan.models.adapters import diffusers as hfd  # pylint: disable=g-import-not-at-top

  name = args.model.partition(":")[2]
  _options(args, "dtype")
  _no_init_from(args)
  _synthetic_only(args)
  parallelism = _takes(args.model, parallelism)
  _ops(args, False)
  overrides = {k: tuple(v) if isinstance(v, list) else v for k, v in _overrides(args).items()}
  cfg = hfd.config(name, **overrides)
  if cfg["_class_name"] not in hfd.FAMILIES:
    raise NotImplementedError(
        f"{args.model} is diffusers' {cfg['_class_name']}, which was not compared with PyTorch "
        f"through torchax: {', '.join(hfd.FAMILIES)}")
  model = hfd.denoiser(_adapter_config(args, "diffusers"), cfg, seed=args.seed,
                       dtype=_dtype(args), remat=args.remat)
  c = model.module.config
  batches, _ = _flux_batches(
      args, in_channels=c.in_channels, joint_attention_dim=c.joint_attention_dim,
      pooled_projection_dim=c.pooled_projection_dim, guidance_embeds=c.guidance_embeds)
  inputs, targets = _batch_specs(batches)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), inputs, targets,
                       lambda batch: batch)
  work = Workload(
      num_params=_num_params(model.abstract(args.seed)),
      tokens_per_step=args.microbatches * args.microbatch_size * batches.tokens,
      flops_per_step=None,
      next_batch=batches.next_batch,
  )
  return layout, work


def _maxdiffusion(args, parallelism, make_optimizer):
  name = args.model.partition(":")[2]
  _no_init_from(args)
  if name == "ideogram4":
    return _ideogram(args, parallelism, make_optimizer, adapter=True)
  import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
  from jax_titan.data import diffusion  # pylint: disable=g-import-not-at-top
  from jax_titan.models.adapters import maxdiffusion as md  # pylint: disable=g-import-not-at-top

  _options(args)
  _synthetic_only(args)
  parallelism = _takes(args.model, parallelism)
  # FLUX.1's attention can run through jax_titan.ops; Wan 2.1's cannot.
  _ops(args, name not in md.WAN)
  overrides = {
      "dtype": "bfloat16",
      "weights_dtype": "float32",
      "remat_policy": "FULL" if args.remat else "NONE",
      **{k: tuple(v) if isinstance(v, list) else v for k, v in _overrides(args).items()},
  }
  reference = _adapter_config(args, "maxdiffusion")
  kwargs = overrides | {k: jnp.dtype(overrides[k]) for k in ("dtype", "weights_dtype")}
  mesh, fsdp = parallelism.meshes[0], parallelism.fsdp_parallel > 1
  samples = args.microbatches * args.microbatch_size
  if name in md.WAN:
    cfg = {**md.WAN[name], **kwargs}
    model = md.whole_wan(reference, mesh, fsdp=fsdp, **cfg)
    batches = diffusion.wan(
        args.seed, (args.microbatches, args.microbatch_size),
        frames=(args.frames - 1) // 4 + 1, height=args.resolution // 8, width=args.resolution // 8,
        patch=cfg["patch_size"], text_tokens=args.text_tokens or 512,
        in_channels=cfg["in_channels"], text_dim=cfg["text_dim"])
    flops = None
  else:
    flux = md.transformer(name, **kwargs)
    model = md.whole_flux(reference, flux, mesh, fsdp=fsdp, attention=_routed_attention())
    batches, text_tokens = _flux_batches(
        args, in_channels=flux.in_channels, joint_attention_dim=flux.joint_attention_dim,
        pooled_projection_dim=flux.pooled_projection_dim, guidance_embeds=flux.guidance_embeds)
    flops = samples * md.flux_flops_per_sample(flux, batches.tokens - text_tokens, text_tokens)
  inputs, targets = _batch_specs(batches)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), inputs, targets,
                       lambda batch: batch)
  work = Workload(
      num_params=_num_params(model.abstract(args.seed)),
      tokens_per_step=samples * batches.tokens,
      flops_per_step=flops,
      next_batch=batches.next_batch,
  )
  return layout, work


def _flux(args, parallelism, make_optimizer):
  """JAX-Titan's FLUX.1 on the batches of `_flux_batches`."""
  from jax_titan.models import flux  # pylint: disable=g-import-not-at-top

  _options(args, "dtype")
  _no_init_from(args)
  _synthetic_only(args)
  parallelism = _takes(args.model, parallelism)
  cfg = config.resolve(flux, args.model, overrides=_overrides(args))
  constrain = parallelism.constrain if parallelism.fsdp_parallel > 1 else None
  model = flux.Model(cfg, dtype=_dtype(args), remat=args.remat, constrain=constrain)
  batches, text_tokens = _flux_batches(
      args, in_channels=cfg.in_channels, joint_attention_dim=cfg.joint_attention_dim,
      pooled_projection_dim=cfg.pooled_projection_dim, guidance_embeds=cfg.guidance_embeds)
  inputs, targets = _batch_specs(batches)
  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), inputs, targets,
                       lambda batch: batch)
  samples = args.microbatches * args.microbatch_size
  work = Workload(
      num_params=_num_params(model.abstract(args.seed)),
      tokens_per_step=samples * batches.tokens,
      flops_per_step=samples * cfg.flops_per_sample(batches.tokens - text_tokens, text_tokens),
      next_batch=batches.next_batch,
  )
  return layout, work


def _llama(args, parallelism, make_optimizer):
  """JAX-Titan's Llama on token windows."""
  from jax_titan.models import llama  # pylint: disable=g-import-not-at-top
  from jax_titan.observability import flops as flops_lib  # pylint: disable=g-import-not-at-top

  _options(args, "dtype", "eval_samples", "eval_batch_size", "synthetic_warmup")
  _no_init_from(args)
  parallelism = _takes(args.model, parallelism, "stages", "pipeline_fsdp", "tensor_parallel",
                       "reduce_per_step")
  cfg = config.resolve(llama, args.model, overrides=_overrides(args))
  _divides(args.model, parallelism.tensor_parallel, query_heads=cfg.num_query_heads,
           kv_heads=cfg.num_kv_heads, mlp_columns=cfg.mlp_dim, vocabulary_tokens=cfg.vocab_size)
  _needs_own_tokens(args, cfg.vocab_size)
  model = llama.Model(cfg, num_stages=parallelism.num_stages, layers=parallelism.stage_layers,
                      dtype=_dtype(args), remat=args.remat, constrain=parallelism.constrain)
  tokens, split_batch = _token_batches(args)
  step_batch = args.microbatches * args.microbatch_size
  if parallelism.pipeline_parallel == 1:
    # One microbatch of any size: a validation batch need not have the step's.
    def split_batch(batch):
      return batch[None, :, :-1], batch[None, :, 1:]
  elif args.eval_batch_size not in (0, step_batch):
    raise ValueError(f"a pipeline validates batches of one step's {step_batch} sequences, "
                     f"not --eval_batch_size={args.eval_batch_size}")

  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch)
  seq = args.seq_len
  tokens_per_step = args.microbatches * args.microbatch_size * seq
  work = Workload(
      num_params=cfg.num_params(),
      tokens_per_step=tokens_per_step,
      flops_per_step=cfg.flops_per_token(seq) * tokens_per_step,
      vocab_size=cfg.vocab_size,
      hardware_flops_per_step=(cfg.flops_per_token(seq) + flops_lib.recompute_flops_per_token(
          cfg, seq, args.remat)) * tokens_per_step,
  )
  return layout, work


def _ideogram(args, parallelism, make_optimizer, adapter: bool = False):
  """Ideogram 4: JAX-Titan's model or, with `adapter`, the one of MaxDiffusion's
  Ideogram branch (`--model=maxdiffusion:ideogram4`).

  JAX-Titan's model takes `--timestep_mean` and `--timestep_std` of the
  training timesteps, and its config starts from the `config.json` of
  published weights that `--init_from` names. It also trains on a cache of
  real samples (`--data`), with a tenth of its images, at least one, held out
  for validation when `--eval_every` is set, so a run that resumes with that
  flag changed trains on other images.
  """
  import jax  # pylint: disable=g-import-not-at-top
  import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top
  from jax_titan import mpmd as jt_mpmd  # pylint: disable=g-import-not-at-top
  from jax_titan.models import ideogram  # pylint: disable=g-import-not-at-top

  P = jax.sharding.PartitionSpec  # pylint: disable=invalid-name

  parallelism = _takes(args.model, parallelism, "stages")
  constrain = parallelism.constrain if parallelism.fsdp_parallel > 1 else None
  kwargs = dict(num_stages=parallelism.num_stages, blocks=parallelism.stage_layers,
                dtype=_dtype(args), remat=args.remat, constrain=constrain)
  schedule = {}
  if adapter:
    from jax_titan.models.adapters import ideogram as ig  # pylint: disable=g-import-not-at-top

    _options(args, "dtype")
    fields = {k: tuple(v) if isinstance(v, list) else v for k, v in _overrides(args).items()}
    cfg = ig.Ideogram4Config(**fields)
    model = ig.AdapterModel(_adapter_config(args, "maxdiffusion"), cfg, **kwargs)
  else:
    ig = ideogram
    _options(args, "dtype", "timestep_mean", "timestep_std")
    schedule = {k: getattr(args, f"timestep_{k}") for k in ("mean", "std")
                if getattr(args, f"timestep_{k}") is not None}
    cfg = config.resolve(ideogram, args.model, args.init_from, _overrides(args))
    model = ideogram.Model(cfg, **kwargs)

  side = args.resolution // 16
  image_tokens = side * side
  text_tokens = args.text_tokens or 256
  cache, held_out = None, 0
  if args.data not in ("", "synthetic"):
    if adapter:
      raise NotImplementedError("--data reads a cache of samples for ideogram4 only")
    from jax_titan.data import ideogram as data  # pylint: disable=g-import-not-at-top

    cache = data.Cache.open(args.data)
    if cache.resolution != args.resolution:
      raise ValueError(
          f"{args.data} holds images of {cache.resolution} pixels, not {args.resolution}")
    text_tokens = cache.text_tokens
    held_out = max(1, len(cache) // 10) if args.eval_every else 0
    if held_out >= len(cache):
      raise ValueError(f"{args.data} has {len(cache)} images, too few to hold one out")
  ids = ig.sequence_ids(side, text_tokens)
  mb, num_mb = args.microbatch_size, args.microbatches
  b = (num_mb, mb)
  latent_shape = b + (image_tokens, cfg.in_channels)
  text_shape = b + (text_tokens, cfg.llm_features_dim)
  f32 = jnp.float32
  batched = P(None, jt_mpmd.DATA_AXIS)
  inputs = {
      "img": (jax.ShapeDtypeStruct(latent_shape, f32), batched),
      "txt": (jax.ShapeDtypeStruct(text_shape, f32), batched),
      "timestep": (jax.ShapeDtypeStruct(b, f32), batched),
      **{k: (jax.ShapeDtypeStruct(b + v.shape, v.dtype), batched) for k, v in ids.items()},
  }
  targets = (jax.ShapeDtypeStruct(latent_shape, f32), batched)
  # The synthetic text features are the largest input by far, and the same every step.
  txt = None if cache else np.random.default_rng(args.seed).standard_normal(text_shape, np.float32)

  def next_batch(step):
    """Noised latents and velocity targets with their text features: random ones,
    or the cache's samples, the held-out images for a validation step."""
    rng = np.random.default_rng((args.seed, step))
    if cache is None:
      latents = rng.standard_normal(latent_shape, np.float32)
      text, batch_ids = txt, {k: np.broadcast_to(v, b + v.shape) for k, v in ids.items()}
    else:
      train = len(cache) - held_out
      if step >= EVAL_STEPS:
        images = train + rng.integers(0, held_out, b)
      else:
        images = rng.integers(0, train, b)
      latents, text, valid = (x.reshape(b + x.shape[1:]) for x in cache.samples(images.reshape(-1)))
      batch_ids = ig.padded_sequence_ids(side, valid)
    noise = rng.standard_normal(latent_shape, np.float32)
    t = ig.timesteps(rng.standard_normal(b), args.resolution, **schedule)
    img, target = ideogram.noised(latents, noise, t)
    x = {"img": img, "txt": text, "timestep": t, **batch_ids}
    return x, target

  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), inputs, targets,
                       lambda batch: batch)
  samples = num_mb * mb
  work = Workload(
      num_params=_num_params(model.abstract(args.seed)),
      tokens_per_step=samples * (image_tokens + text_tokens),
      flops_per_step=model.flops_per_sample(image_tokens, text_tokens) * samples,
      next_batch=next_batch,
      data="synthetic" if cache is None else
      f"{args.data} ({len(cache) - held_out} images, {held_out} more held out)",
  )
  return layout, work


def _command_a(args, parallelism, make_optimizer):
  """Command A+ on token windows, or on a cache of conversations.

  With `--image_tiles`, every sequence of a synthetic batch opens with that
  many random image tiles, and the vision tower and the projector train with
  the language model; without, they are not part of the trained state.
  `--freeze` lists what is not trained, of `experts` and `embed`; the model
  runs as more than one stage only with its embedding frozen. The config starts
  from the `config.json` of the published checkpoint that `--init_from` names.

  `--data`, when a directory, is a cache that `jax_titan.data.command_a`
  wrote: a step trains on random conversations of it, and with `--eval_every`
  its last tenth, at least one, is held out and validated on in turn.
  """
  import jax  # pylint: disable=g-import-not-at-top
  import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top
  from jax_titan import mpmd as jt_mpmd  # pylint: disable=g-import-not-at-top
  from jax_titan.data import command_a as data  # pylint: disable=g-import-not-at-top
  from jax_titan.models import command_a  # pylint: disable=g-import-not-at-top

  P = jax.sharding.PartitionSpec  # pylint: disable=invalid-name

  _options(args, "dtype", "freeze", "image_tiles")
  parallelism = _takes(args.model, parallelism, "stages")
  tiles = args.image_tiles
  freeze = tuple(args.freeze.split(",")) if args.freeze else ()
  cfg = config.resolve(command_a, args.model, args.init_from, _overrides(args))

  constrain = parallelism.constrain if parallelism.fsdp_parallel > 1 else None
  mb, num_mb, seq = args.microbatch_size, args.microbatches, args.seq_len
  cache = data.Cache.open(args.data) if os.path.isdir(args.data) else None
  if cache is not None:
    seq = cache.tokens.shape[1]
  # Conversations give microbatches different numbers of targets: the layouts without a
  # pipeline then take the pipeline's mean of the microbatches' means.
  flat = cache is not None and parallelism.pipeline_parallel == 1
  model = command_a.Model(cfg, num_stages=parallelism.num_stages,
                          layers=parallelism.stage_layers,
                          dtype=_dtype(args), remat=args.remat, constrain=constrain,
                          images=tiles > 0, freeze=freeze, microbatches=num_mb if flat else 1)
  b = (num_mb, mb)
  batched = P(None, jt_mpmd.DATA_AXIS)
  tokens = (jax.ShapeDtypeStruct(b + (seq,), jnp.int32), batched)
  source = "synthetic"

  def whole(batch):
    return batch

  def windows(batch):
    batch = batch.reshape(num_mb, mb, seq + 1)
    return batch[..., :-1], batch[..., 1:]

  split_batch = whole
  if cache is not None and not tiles:
    held_out = max(1, len(cache) // 10) if args.eval_every else 0
    train = len(cache) - held_out
    if train < 1:
      raise ValueError(f"{args.data} has {len(cache)} conversations, too few to hold one out")
    inputs = tokens
    source = f"{args.data} ({train} conversations, {held_out} more held out)"

    def next_batch(step):
      """Conversations of the cache: random ones, or for a validation step the
      held-out ones in turn."""
      if step >= EVAL_STEPS:
        picks = train + (np.arange(num_mb * mb) + (step - EVAL_STEPS) * num_mb * mb) % held_out
      else:
        picks = np.random.default_rng((args.seed, step)).integers(0, train, num_mb * mb)
      picks = picks.reshape(b)
      return cache.tokens[picks], cache.targets[picks]
  elif not tiles:
    inputs, next_batch, split_batch = tokens, None, windows
  else:
    if args.data not in ("", "synthetic"):
      raise NotImplementedError("command-a-plus trains with image tiles on synthetic batches only")
    image_tokens, size = tiles * cfg.tile_tokens, cfg.vision_image_size
    if image_tokens >= seq:
      raise ValueError(f"{tiles} tiles are {image_tokens} tokens, more than --seq_len={seq} holds")
    pixel_shape = b + (tiles, cfg.vision_num_channels, size, size)
    inputs = {"tokens": tokens, "pixels": (jax.ShapeDtypeStruct(pixel_shape, jnp.float32), batched)}

    def next_batch(step):
      """Random tiles, their image tokens and random text; the text is the target."""
      rng = np.random.default_rng((args.seed, step))
      text = rng.integers(0, cfg.vocab_size, b + (seq + 1 - image_tokens,), dtype=np.int32)
      text[text == cfg.image_token_id] = cfg.pad_token_id
      image = np.full(b + (image_tokens,), cfg.image_token_id, np.int32)
      window = np.concatenate([image, text], axis=-1)
      x = {"tokens": window[..., :-1], "pixels": rng.standard_normal(pixel_shape, np.float32)}
      return x, np.where(window == cfg.image_token_id, -1, window)[..., 1:]

  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), inputs, tokens,
                       split_batch)
  tokens_per_step = num_mb * mb * seq
  # Not the stages' parameters: with several stages the embedding is held twice.
  shapes = jax.eval_shape(lambda: command_a.init_params(cfg, jax.random.key(0), tiles > 0))
  work = Workload(
      num_params=_num_params(shapes),
      tokens_per_step=tokens_per_step,
      flops_per_step=model.flops_per_token(seq) * tokens_per_step,
      vocab_size=cfg.vocab_size,
      next_batch=next_batch,
      data=source,
  )
  return layout, work


def _qwen3_moe(args, parallelism, make_optimizer):
  """JAX-Titan's Qwen3 with a mixture of experts on token windows, as one
  stage. The config starts from the `config.json` of the published weights
  that `--init_from` names."""
  from jax_titan.models import qwen3_moe  # pylint: disable=g-import-not-at-top

  _options(args, "dtype", "eval_samples", "eval_batch_size")
  parallelism = _takes(args.model, parallelism)
  cfg = config.resolve(qwen3_moe, args.model, args.init_from, _overrides(args))
  _needs_own_tokens(args, cfg.vocab_size)
  model = qwen3_moe.Model(cfg, dtype=_dtype(args), remat=args.remat,
                          constrain=parallelism.constrain)
  tokens, _ = _token_batches(args)

  # One microbatch of any size: a validation batch need not have the step's.
  def split_batch(batch):
    return batch[None, :, :-1], batch[None, :, 1:]

  layout = make_layout(args, parallelism, model, make_optimizer(model.decays), tokens, tokens,
                       split_batch)
  seq = args.seq_len
  tokens_per_step = args.microbatches * args.microbatch_size * seq
  work = Workload(
      num_params=cfg.num_params(),
      tokens_per_step=tokens_per_step,
      flops_per_step=cfg.flops_per_token(seq) * tokens_per_step,
      vocab_size=cfg.vocab_size,
  )
  return layout, work


# The module of a model (`jax_titan.models`) -> its builder.
BUILDERS = {
    "llama": _llama,
    "flux": _flux,
    "ideogram": _ideogram,
    "command_a": _command_a,
    "qwen3_moe": _qwen3_moe,
    "adapters.maxtext": _maxtext,
    "adapters.maxdiffusion": _maxdiffusion,
    "adapters.transformers": _transformers,
    "adapters.diffusers": _diffusers,
}


def build(args, devices, make_optimizer) -> tuple[Layout, Workload]:
  """The layout and workload of `--model`, from the builder of its module.

  The `Parallelism` of the run is resolved here from the flags and `devices`,
  and given to the builder. `make_optimizer(decays)` gives the optimizer for a
  model's `decays(path, leaf)`, which says which parameters take weight decay.
  """
  from jax_titan import parallel  # pylint: disable=g-import-not-at-top

  parallelism = parallel.resolve(
      devices, pipeline_parallel=args.pipeline_parallel, data_parallel=args.data_parallel,
      fsdp_parallel=args.fsdp_parallel, tensor_parallel=args.tensor_parallel,
      num_stages=args.num_stages, stage_layers=_stage_layers(args), schedule=args.schedule,
      reduce_grads=args.reduce_grads, per_device=args.per_device,
      mpmd_options=_mpmd_options(args))
  size = parallelism.data_axis_size
  if parallelism.pipeline_parallel > 1:
    if args.microbatch_size % size:
      raise ValueError(
          f"--microbatch_size={args.microbatch_size} does not split across the {size} devices "
          "of a device mesh's data axis")
  elif (args.microbatches * args.microbatch_size) % size:
    raise ValueError(
        f"the {args.microbatches * args.microbatch_size} sequences of a step do not split "
        f"across the {size} devices of the data axis")
  _quantization(args, parallelism)
  return BUILDERS[models.module_of(args.model)](args, parallelism, make_optimizer)
