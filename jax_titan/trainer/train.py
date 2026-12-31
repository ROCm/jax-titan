"""Pretrains a model, with Shardy MPMD pipeline parallelism or without a pipeline.

  python -m jax_titan.trainer.train --model=llama3.1-8b

`--model` is a JAX-Titan model, Llama (`llama3.1-8b`, `llama3-test`), `ideogram4`,
`command-a-plus` or FLUX.1 (`flux-dev`, `flux-schnell`), or a model of another
repository: `maxtext:<name>`, `maxdiffusion:<name>`, `transformers:<name>` or
`diffusers:<name>` (see `jax_titan.trainer.builders` and docs/adapters).

Every strategy of parallelism has a degree, and the degrees multiply to the
devices of the run. FSDP's is what the others leave, so a run without a flag
is FSDP over all devices in one `jax.jit` program. `--pipeline_parallel=N`
runs the model's stages as a pipeline on N device meshes, with FSDP,
`--data_parallel` or `--tensor_parallel` inside each; `--num_stages` without
it runs the stages in one `jax.jit` program. Llama takes every strategy;
Ideogram 4, `maxdiffusion:ideogram4` and Command A+ take a pipeline with data
parallelism inside; FLUX.1 and the models of other repositories run on one
device mesh, with FSDP or data parallelism (see docs/pipelines.md).

`--quantization` computes the GEMMs of the model's linear layers in 8 or 4
bits, those of its default region unless `--quantization_include` and
`--quantization_exclude` say otherwise (docs/quantization.md).

With `--checkpoint_dir`, training resumes from the latest checkpoint there.
"""

import argparse
import dataclasses
import json
import os
import socket
import time

from jax_titan import models
from jax_titan import paths
from jax_titan.runtime import distributed
from jax_titan.runtime import placement
from jax_titan.runtime import status as step_status
from jax_titan.trainer import builders
from jax_titan.trainer.layout import EVAL_STEPS

# Flags that may differ between the processes of one run (jax_titan.runtime): their own, and
# --profile_dir, which defaults to a directory of the host's JAX_TITAN_ROOT.
_PER_PROCESS = ("process_id", "local_device_ids", "transfer_address", "log_file", "profile_dir",
                "events")
# How long --pause_at_step waits to be stopped.
_PAUSE_S = 3600


def parse_args(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--model", default="llama3.1-8b",
      help=f"A JAX-Titan model ({', '.join(models.MODELS)}), or a model of another repository "
      f"as <source>:<name>, with a source of {', '.join(models.SOURCES)}: "
      "maxtext:<MaxText model name>, maxdiffusion:flux-dev, maxdiffusion:flux-schnell or "
      "maxdiffusion:wan2.1-t2v-1.3b, transformers:<directory or model type>, "
      "diffusers:<denoiser class or directory>. FLUX.1 and a model of another repository "
      "run on one device mesh, with data parallelism or FSDP; maxdiffusion:ideogram4 is the "
      "model of MaxDiffusion's Ideogram branch, which also runs as a pipeline.",
  )
  parser.add_argument(
      "--model_overrides", default="",
      help="JSON object of overrides of the model's configuration: fields of a JAX-Titan "
      "model's configuration, e.g. '{\"num_layers\": 4}', or keys of the configuration of a "
      "model of another repository, e.g. '{\"base_num_decoder_layers\": 4}'. A key that a "
      "JAX-Titan model's configuration does not have is refused.",
  )
  parser.add_argument(
      "--dtype", default="",
      help="The dtype a JAX-Titan model, or a transformers: or diffusers: model, computes "
      "in; default bfloat16. Parameters and optimizer state are float32. A maxtext: or "
      "maxdiffusion: model takes the dtype keys of its repository in --model_overrides.",
  )
  parser.add_argument(
      "--freeze", default="",
      help="command-a-plus: comma-separated groups of parameters that are not trained, of "
      "experts and embed. The model runs as more than one stage only with its embedding "
      "frozen.",
  )
  parser.add_argument(
      "--image_tiles", type=int, default=0,
      help="command-a-plus: image tiles that every sequence of a synthetic batch opens "
      "with. With them, the vision tower and the projector train with the language model.",
  )
  parser.add_argument(
      "--timestep_mean", type=float, default=None,
      help="ideogram4: the mean of the logit-normal noise level of the training timesteps, "
      "before the shift that grows with --resolution; default 0.",
  )
  parser.add_argument(
      "--timestep_std", type=float, default=None,
      help="ideogram4: the standard deviation of that noise level; default 1.5.",
  )
  parser.add_argument(
      "--ops", default="",
      help="Operator providers per op, e.g. 'attention=te,rms_norm=aiter:te' "
      "(see jax_titan.ops); 'stageN.op=...' overrides one stage. Default: "
      "native JAX everywhere.",
  )
  parser.add_argument(
      "--quantization", default="", choices=["fp8", "fp8_delayed", "mxfp8", "mxfp4"],
      help="The recipe of the GEMMs of the linear layers in the region: fp8 (E4M3, the gradient "
      "in E5M2, a scale for each tensor), fp8_delayed (the same, each scale from the amaxes of "
      "the last 1,024 steps; Llama without a pipeline), mxfp8 (E4M3) or mxfp4 (E2M1), both "
      "with an E8M0 scale for each block of 32 values. They run on xla unless --ops names "
      "other backends for linear and swiglu. Default: BF16. JAX-Titan's own models only.",
  )
  parser.add_argument(
      "--quantization_include", default="",
      help="Comma-separated linear layers added to the model's default region: a name (attn.o), "
      "a prefix of names (attn), stageN.name for one stage, or stageN for all of a stage.",
  )
  parser.add_argument(
      "--quantization_exclude", default="",
      help="Comma-separated linear layers taken out of the region, which compute in BF16; "
      "entries as for --quantization_include.",
  )
  parser.add_argument(
      "--pipeline_parallel", type=int, default=1,
      help="Degree of pipeline parallelism: the device meshes that run the model's stages as "
      "one Shardy MPMD program. 1 is no pipeline: one jax.jit program on one device mesh. The "
      "degrees multiply to the devices of the run.",
  )
  parser.add_argument(
      "--data_parallel", type=int, default=1,
      help="Degree of data parallelism: the devices of a device mesh that each hold a copy of "
      "the parameters and the optimizer state, and a slice of the batch.",
  )
  parser.add_argument(
      "--fsdp_parallel", type=int, default=None,
      help="Degree of FSDP: the devices of a device mesh that hold the parameters and the "
      "optimizer state sharded across them, and a slice of the batch each. Default: what the "
      "other degrees leave, so a run without a flag is FSDP over all devices. Written, it is "
      "checked. With --data_parallel above 1 it is 1: both above 1 is hybrid sharding, which "
      "is refused.",
  )
  parser.add_argument(
      "--tensor_parallel", type=int, default=1,
      help="Degree of tensor parallelism: the devices that share every layer, inside each "
      "device mesh.",
  )
  parser.add_argument(
      "--num_stages", type=int, default=None,
      help="Stages the model is cut into, a multiple of --pipeline_parallel and by default "
      "equal to it: stage i runs on device mesh i %% pipeline_parallel, so more stages than "
      "device meshes are for the circular schedules. Without --pipeline_parallel, the stages "
      "run in one jax.jit program on one device mesh, the reference of the pipeline of the "
      "same stages.",
  )
  parser.add_argument(
      "--stage_layers", default="",
      help="Comma-separated decoder layers per stage, e.g. 17,15; default even.",
  )
  parser.add_argument(
      "--schedule", default="ZERO_BUBBLE_H1",
      help="Shardy pipeline schedule name, e.g. ONE_FWD_ONE_BWD, GPIPE or "
      "CIRCULAR, or empty for the default order.",
  )
  parser.add_argument(
      "--mpmd_options", default="",
      help="JSON object of extra Shardy MPMD partitioning options, e.g. "
      '\'{"mpmd_merge_inferred_after_scheduling": true}\'.',
  )
  parser.add_argument(
      "--reduce_grads", default=None, choices=["microbatch", "step"],
      help="When a stage of a pipeline sums its gradients across its data axis: in every "
      "microbatch's backward pass, or once per step from a copy of the stage's parameters for "
      "each device of that axis. Default: step for a model that takes it (Llama), else "
      "microbatch.",
  )
  parser.add_argument(
      "--per_device", default="vmap", choices=["vmap", "shard_map"],
      help="With --reduce_grads=step, how each device's parameter copy runs: "
      "vmap over the copies, or shard_map over the data axis, which also runs "
      "operators without a batching rule (JAX-AITER).",
  )
  parser.add_argument(
      "--show_placement", action="store_true",
      help="Print the device meshes and the tensor placement of every parameter, and stop "
      "before the training state is made.",
  )
  placement.add_flags(parser)
  parser.add_argument("--microbatches", type=int, default=8)
  parser.add_argument(
      "--microbatch_size", type=int, default=4,
      help="Sequences per microbatch, sharded across the data axis of a device mesh. "
      "Without a pipeline, all microbatches of a step run as one batch.",
  )
  parser.add_argument(
      "--seq_len", type=int, default=2048,
      help="Tokens per sequence. A cache of conversations (--data) sets its own.",
  )
  parser.add_argument(
      "--resolution", type=int, default=1024,
      help="Image models: image side in pixels; the model sees (resolution / 16)^2 "
      "latent tokens.",
  )
  parser.add_argument(
      "--frames", type=int, default=81,
      help="Video models: frames of a sample, of side --resolution; Wan sees "
      "(frames - 1) / 4 + 1 latent frames of (resolution / 16)^2 tokens each.",
  )
  parser.add_argument(
      "--text_tokens", type=int, default=0,
      help="Image models: text tokens per sample; default 512 for flux-dev and "
      "256 for flux-schnell and Ideogram 4. A cache of samples (--data) sets its own.",
  )
  parser.add_argument("--steps", type=int, default=50)
  parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate.")
  parser.add_argument("--warmup_steps", type=int, default=10)
  parser.add_argument(
      "--lr_schedule", default="cosine", choices=["cosine", "nemo_cosine"],
      help="cosine: optax's, from 0 at the first update to --lr over the warm-up, then a "
      "cosine to a tenth of it. nemo_cosine: NeMo's CosineAnnealing, as the MLPerf "
      "reference runs it: --lr * (s + 1) / (warm-up + 1) for update s up to the warm-up, "
      "then the same cosine (jax_titan.trainer.schedules).",
  )
  parser.add_argument(
      "--lr_decay_steps", type=int, default=0,
      help="Updates of the cosine after the warm-up; default: the rest of --steps. MLPerf "
      "fixes it at 1,200,000 minus the warm-up.",
  )
  parser.add_argument("--adam_b1", type=float, default=0.9, help="AdamW beta1.")
  parser.add_argument("--adam_b2", type=float, default=0.95, help="AdamW beta2.")
  parser.add_argument(
      "--adam_eps", type=float, default=1e-8,
      help="AdamW epsilon, added to the square root of the second moment.")
  parser.add_argument(
      "--weight_decay", type=float, default=0.1,
      help="AdamW's decoupled weight decay, for every parameter but the norms' weights.")
  parser.add_argument(
      "--max_grad_norm", type=float, default=1.0,
      help="Clip by the gradient norm over all stages together.",
  )
  parser.add_argument(
      "--data", default="",
      help="Token models: a uint32 token file (default: the WikiText-103 train file in "
      "Llama 3's tokens; a model with another tokenizer takes its own file, from "
      "python -m jax_titan.data.text --tokenizer), the prefix of a Megatron indexed "
      "dataset (PREFIX.bin and PREFIX.idx, read in the order Megatron's GPTDataset gives "
      "--seed, --seq_len and --steps; jax_titan.data.megatron) or "
      "'synthetic'. Image models train on synthetic batches; ideogram4 also on a cache "
      "directory that jax_titan.data.ideogram wrote. command-a-plus also takes a cache of "
      "conversations that jax_titan.data.command_a wrote.",
  )
  parser.add_argument("--remat", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument(
      "--peak_tflops_per_device", type=float, default=2500.0,
      help="Dense BF16 peak used for MFU; 2500 for MI355X.",
  )
  parser.add_argument(
      "--log_file", default="",
      help="JSONL of step records and timeline events (jax_titan.observability.records).",
  )
  parser.add_argument(
      "--run_dir", default="",
      help="Writes train.jsonl (unless --log_file is given), env.json, power.jsonl and, at "
      "the end, results.json here, the ROCm scaling book's runs/<cell>/ layout; see "
      "docs/metrics.md.",
  )
  parser.add_argument(
      "--eval_every", type=int, default=0,
      help="Steps between validation passes, and one after the last step; 0 turns them off.",
  )
  parser.add_argument(
      "--eval_batches", type=int, default=4,
      help="Batches of --eval_batch_size per validation pass, the same every pass.",
  )
  parser.add_argument(
      "--eval_samples", type=int, default=0,
      help="Llama: sequences per validation pass, the same ones every pass, in "
      "batches of --eval_batch_size; default --eval_batches batches.",
  )
  parser.add_argument(
      "--eval_batch_size", type=int, default=0,
      help="Llama: sequences per validation batch, a multiple of the devices of the data "
      "axis; default one step's batch, the only size a pipeline takes.",
  )
  parser.add_argument(
      "--target_eval_loss", type=float, default=0.0,
      help="Stop after the first validation whose loss is at or below this, as MLPerf runs "
      "stop at their quality target; 0 trains all --steps.",
  )
  parser.add_argument(
      "--synthetic_warmup", type=int, default=0,
      help="Llama: train this many steps, and validate once, on synthetic tokens "
      "before the run starts, so both programs are compiled and warm; the state is then "
      "initialized (or restored) again. The run_start event, where MLPerf's clock starts, "
      "follows it, and the first tokens of a Megatron dataset are read after it.",
  )
  parser.add_argument(
      "--eval_data", default="",
      help="uint32 token file to validate on (default: WikiText-103's validation split in "
      "Llama 3's tokens; a model with another tokenizer takes its own file), or the prefix "
      "of a Megatron indexed dataset, whose first sequences in file order are validated on. "
      "Synthetic training data validates on held-out synthetic batches, and a cache on the "
      "samples it holds out.",
  )
  parser.add_argument(
      "--power_sample_s", type=float, default=1.0,
      help="With --run_dir, seconds between GPU power, energy, clock and throttle samples "
      "into power.jsonl; 0 turns sampling off.",
  )
  parser.add_argument(
      "--rccl_inspector", action="store_true",
      help="Load the RCCL Inspector (scripts/build_rccl_inspector.sh, or "
      "$JAX_TITAN_RCCL_INSPECTOR) to record every collective into <run_dir>/rccl_inspector.",
  )
  parser.add_argument(
      "--checkpoint_dir", default="",
      help="Saves training state here, and resumes from its latest checkpoint.",
  )
  parser.add_argument(
      "--init_from", default="",
      help="maxtext: models start from this MaxText parameter checkpoint, e.g. "
      "pretrained weights converted with MaxText's checkpoint_conversion/to_maxtext.py, "
      "transformers: models from a directory of published weights, "
      "and ideogram4 and command-a-plus from published weights (a directory of safetensors "
      "files) or from parameters that --save_params wrote, instead of a random initialization. "
      "A checkpoint in --checkpoint_dir wins for the trained parameters; the parameters a model "
      "keeps frozen are not checkpointed and are read from here again, so a run that resumes "
      "keeps this flag.",
  )
  parser.add_argument(
      "--save_params", default="",
      help="Writes the model's parameters here after the last step, those of the model as "
      "one stage (Llama, ideogram4, command-a-plus), as --init_from reads them for the last "
      "two. A model with frozen parameters writes the trained "
      "ones alone, which command_a.generate --params reads and --init_from does not. The "
      "directory must not exist.",
  )
  parser.add_argument(
      "--checkpoint_every", type=int, default=0,
      help="Steps between checkpoints; 0 saves only after the last step.",
  )
  parser.add_argument(
      "--checkpoint_keep", type=int, default=2,
      help="The latest checkpoints to keep in --checkpoint_dir; 0 keeps every one, as under "
      "the driver, which deletes the ones a restart cannot need.",
  )
  parser.add_argument(
      "--restore_from", default="",
      help="A checkpoint directory to restore from, which the run only reads, in place of "
      "resuming from --checkpoint_dir: a restart of the driver (jax_titan.runtime.driver) "
      "restores another attempt's checkpoint and writes its own into a new --checkpoint_dir.",
  )
  parser.add_argument(
      "--restore_step", type=int, default=None,
      help="The step of --restore_from to restore, which must be complete; default its latest "
      "complete step.",
  )
  parser.add_argument(
      "--events", default="",
      help="fd:N or tcp:HOST:PORT: where the process sends its records "
      "(jax_titan.runtime.events), for the driver; default none.",
  )
  parser.add_argument("--run_id", default="", help="The run that the records name.")
  parser.add_argument("--attempt", type=int, default=0, help="The attempt that the records name.")
  parser.add_argument("--plan_digest", default="",
                      help="The driver's digest of the run's plan, which every record carries.")
  parser.add_argument(
      "--ready_every", type=int, default=0,
      help="Every this many updates, wait until the training state is on the devices and report "
      "it ready to --events; 0 reports it ready only at saves.",
  )
  parser.add_argument(
      "--pause_at_step", type=int, default=0,
      help="For recovery drills: once the state after this many updates is ready and the "
      "checkpoints saved so far are written, report it and wait until the process is stopped.",
  )
  parser.add_argument(
      "--profile_steps", default="",
      help="START:END traces steps [START, END) with jax.profiler into "
      "--profile_dir.",
  )
  parser.add_argument(
      "--profile_dir", default=str(paths.work_dir() / "profiles"),
  )
  parser.add_argument(
      "--step_timeout", type=float, default=300.0,
      help="Exit when the first step runs longer than this many seconds, or a "
      "later step longer than this or 10x the median step; 0 turns it off.",
  )
  parser.add_argument(
      "--fail_at_step", type=int, default=0,
      help="Exit at once with code 75 after this many steps, without finishing saves or "
      "logging an end event, to rehearse a restart (ETTR, restart cost, lost work).",
  )
  parser.add_argument(
      "--platform", default="",
      help="'cpu' runs on 8 CPU devices, shared out among --num_processes processes.")
  parser.add_argument("--seed", type=int, default=0)
  distributed.add_flags(parser)
  return parser.parse_args(argv)


def _show_placement(layout) -> None:
  """Prints the device meshes of `layout` and the tensor placement of every
  parameter, stage by stage."""
  import jax  # pylint: disable=g-import-not-at-top

  from jax_titan.parallel import sharding  # pylint: disable=g-import-not-at-top

  def rows(tree, note=""):
    found = []

    def row(path, leaf):
      found.append((sharding._path_name(path), list(leaf.shape), leaf.dtype.name,  # pylint: disable=protected-access
                    str(leaf.sharding.spec) + note))

    jax.tree_util.tree_map_with_path(row, tree)
    return found

  meshes = layout.placement["meshes"]
  print("device meshes:")
  stage_meshes = [jax.tree.leaves(stage)[0].sharding.mesh for stage in layout.abstract_state[0]]
  for name, ids in meshes.items():
    mesh = next(m for m, n in zip(stage_meshes, layout.placement["stages"]) if n == name)
    shape = " x ".join(f"{size} along {axis}" for axis, size in mesh.shape.items() if size > 1)
    print(f"  {name}: devices {ids}, {shape or 'one device'}")
  frozen = layout.abstract_frozen or [None] * len(stage_meshes)
  for i, (stage, held) in enumerate(zip(layout.abstract_state[0], frozen)):
    table = rows(stage) + (rows(held, "  (frozen)") if held else [])
    width = max(len(r[0]) for r in table)
    print(f"stage {i} on {layout.placement['stages'][i]}:")
    for name, shape, dtype, spec in table:
      print(f"  {name:<{width}}  {str(shape):<22} {dtype:<8} {spec}")


def _mkdir(*parts):
  import pathlib  # pylint: disable=g-import-not-at-top

  path = pathlib.Path(*parts)
  path.mkdir(parents=True, exist_ok=True)
  return path


def step_programs(lowered) -> dict[str, int]:
  """The compiled programs one step runs, by HLO module name, and how often:
  each MPMD fragment once per call in the IFRT program, or the one jit program."""
  from jax_titan.observability import gemms  # pylint: disable=g-import-not-at-top

  return gemms.program_calls(lowered.as_text())


def _enable_rccl_inspector(run_dir: str):
  """Loads the RCCL Inspector into RCCL, which reads these before JAX starts it."""
  plugin = os.environ.get("JAX_TITAN_RCCL_INSPECTOR") or str(
      paths.work_dir() / "lib/librccl-profiler-inspector.so")
  if not os.path.exists(plugin):
    raise FileNotFoundError(f"{plugin} is missing; build it with scripts/build_rccl_inspector.sh")
  out = os.path.join(run_dir or ".", "rccl_inspector")
  os.makedirs(out, exist_ok=True)
  os.environ.setdefault("NCCL_PROFILER_PLUGIN", plugin)
  os.environ.setdefault("NCCL_INSPECTOR_ENABLE", "1")
  os.environ.setdefault("NCCL_INSPECTOR_DUMP_DIR", out)
  os.environ.setdefault("NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS", "1000000")


def main(argv=None, listeners=()):
  """Trains; `listeners` get every step record and event as the log is written."""
  main_start = time.time()
  args = parse_args(argv)
  if args.platform == "cpu":
    os.environ["JAX_PLATFORMS"] = "cpu"
  if args.run_dir:
    os.makedirs(args.run_dir, exist_ok=True)
  if args.rccl_inspector:
    _enable_rccl_inspector(args.run_dir)

  import jax  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top
  import optax  # pylint: disable=g-import-not-at-top

  if args.platform == "cpu":
    if 8 % args.num_processes:
      raise ValueError(f"--platform=cpu shares 8 devices out among the processes, and "
                       f"--num_processes={args.num_processes} does not divide 8")
    jax.config.update("jax_num_cpu_devices", 8 // args.num_processes)
  distributed.initialize(args)

  import jax_titan  # noqa: F401  pylint: disable=g-import-not-at-top,unused-import
  from jax_titan import ops  # pylint: disable=g-import-not-at-top
  from jax_titan.data import megatron  # pylint: disable=g-import-not-at-top
  from jax_titan.data.text import WindowSampler  # pylint: disable=g-import-not-at-top
  from jax_titan.observability import records  # pylint: disable=g-import-not-at-top
  from jax_titan.trainer import schedules  # pylint: disable=g-import-not-at-top

  devices = jax.devices()
  distributed.check(args, devices)
  devices = placement.order(devices, args.stage_devices, args.pipeline_parallel)
  jax_ready = time.time()
  if args.num_processes > 1 and args.save_params:
    raise NotImplementedError("--save_params writes the parameters from one process: it takes "
                              "--num_processes=1")
  distributed.agree("flags", {k: v for k, v in vars(args).items() if k not in _PER_PROCESS})
  if args.run_dir and not args.log_file:
    index = jax.process_index()
    args.log_file = os.path.join(args.run_dir, f"train.p{index}.jsonl" if index else "train.jsonl")
  # --show_placement is no attempt of a run: it writes no record.
  log = records.Log(None if args.show_placement else args.log_file, listeners)
  launch = os.environ.get("JAX_TITAN_LAUNCH_TIME")
  log.event(
      "start", launch_time=float(launch) if launch else None,
      process_start=records.process_start_time(), main_start=main_start, jax_ready=jax_ready,
      host=socket.gethostname(), pid=os.getpid(), process_index=jax.process_index(),
      process_count=jax.process_count(), num_devices=len(devices),
      local_devices=[int(d.id) for d in jax.local_devices()],
      device_kind=devices[0].device_kind, jax_version=jax.__version__, args=vars(args),
      clocks=distributed.clocks("start"),
  )
  events = None
  if args.events:
    from jax_titan.runtime import events as events_lib  # pylint: disable=g-import-not-at-top

    events = events_lib.Sender(args.events, {
        "run_id": args.run_id, "attempt": args.attempt, "plan_digest": args.plan_digest,
        "rank": jax.process_index()})

  def report(kind, step=None, phase="", **payload):
    if events:
      events.send(kind, step, phase, **payload)

  report("start", phase="start", pid=os.getpid(), host=socket.gethostname(),
         processes=jax.process_count(), local_devices=[int(d.id) for d in jax.local_devices()])

  decay_steps = (args.lr_decay_steps
                 or max(args.steps, args.warmup_steps + 1) - args.warmup_steps)
  lr = schedules.SCHEDULES[args.lr_schedule](args.lr, args.warmup_steps, decay_steps,
                                             args.lr * 0.1)

  def make_optimizer(decays):
    """AdamW; `decays(path, leaf)`, the model's, says which parameters take weight decay."""
    # Each step clips by the global gradient norm (--max_grad_norm) before this.
    return optax.adamw(lr, b1=args.adam_b1, b2=args.adam_b2, eps=args.adam_eps,
                       weight_decay=args.weight_decay,
                       mask=lambda params: jax.tree_util.tree_map_with_path(decays, params))

  mb, num_mb, seq = args.microbatch_size, args.microbatches, args.seq_len
  eval_batch = args.eval_batch_size or num_mb * mb
  eval_count = args.eval_samples or args.eval_batches * eval_batch
  if args.target_eval_loss and not args.eval_every:
    raise ValueError("--target_eval_loss needs validation passes: set --eval_every")
  if eval_count % eval_batch:
    raise ValueError(f"--eval_samples={eval_count} is not whole batches of {eval_batch}")
  layout, work = builders.build(args, devices, make_optimizer)
  parallelism = layout.parallelism
  meshes = placement.describe(parallelism)
  distributed.agree("placement", meshes)
  description = parallelism.describe()
  if args.ops:
    description += f" | ops {args.ops}"
  if args.quantization:
    description += f" | quantization {args.quantization}"
  print(
      f"jax {jax.__version__} | {len(devices)} x {devices[0].device_kind} | "
      f"{args.model} ({work.num_params / 1e9:.2f}B params) | {description}",
      flush=True,
  )
  left = []
  if parallelism.fsdp_parallel > 1:
    from jax_titan import parallel  # pylint: disable=g-import-not-at-top

    left = [x for stage in layout.abstract_state[0] for x in parallel.unsharded(stage)]
    if left:
      names = ", ".join(name for name, _, _ in left[:6]) + (" ..." if len(left) > 6 else "")
      print(
          f"FSDP left {len(left)} parameters unsharded, "
          f"{sum(b for _, _, b in left) / 2**30:.3f} GiB on every device: {names}", flush=True)
  if args.show_placement:
    _show_placement(layout)
    distributed.shutdown()
    return
  if layout.frozen:
    trained = sum(x.size for x in jax.tree.leaves(layout.abstract_state[0]))
    print(f"{trained / 1e9:.2f}B of the parameters are trained, the others are frozen", flush=True)
  # The model's configuration as a checkpoint holds it, to tell a resumed run's from it.
  config = json.loads(json.dumps(dataclasses.asdict(layout.config)))
  log.event(
      "layout", structure=layout.structure, num_params=work.num_params,
      tokens_per_step=work.tokens_per_step, flops_per_step=work.flops_per_step,
      hardware_flops_per_step=work.hardware_flops_per_step, placement=layout.placement,
      mesh_processes=meshes["processes"], config=config,
      parallelism={k: getattr(parallelism, k) for k in records.PARALLELISM},
      fsdp_unsharded_bytes=sum(b for _, _, b in left),
  )
  if args.run_dir:
    from jax_titan.observability import env as env_lib  # pylint: disable=g-import-not-at-top

    # Each process writes the rank map of its own devices.
    index = jax.process_index()
    env_lib.write(os.path.join(args.run_dir, f"env.p{index}.json" if index else "env.json"),
                  args=args, devices=devices, placement=layout.placement)
  if args.eval_every and layout.eval_step is None:
    raise ValueError(f"{layout.structure} has no validation step")
  if args.save_params:
    if layout.export is None:
      raise NotImplementedError(
          "--save_params writes the parameters of Llama, ideogram4 and command-a-plus only")
    if os.path.exists(args.save_params):
      raise FileExistsError(f"--save_params={args.save_params} exists")

  # Frozen parameters are not checkpointed; a run that resumes reads them again.
  frozen_from = os.path.abspath(args.init_from) if args.init_from else f"seed {args.seed}"
  ckpt = source = None
  start = 0
  if args.checkpoint_dir or args.restore_from:
    from jax_titan.runtime import commits  # pylint: disable=g-import-not-at-top
    from jax_titan.trainer import checkpoint  # pylint: disable=g-import-not-at-top

    if args.checkpoint_dir:
      ckpt = source = checkpoint.Checkpointer(args.checkpoint_dir,
                                              save_every=args.checkpoint_every,
                                              keep=args.checkpoint_keep or None)
    if args.restore_from:
      source = checkpoint.Checkpointer(args.restore_from, keep=None)
      if args.restore_step is not None and not commits.complete(args.restore_from,
                                                                args.restore_step):
        raise ValueError(f"--restore_from={args.restore_from} holds no complete checkpoint of "
                         f"step {args.restore_step}")
    start = (args.restore_step if args.restore_from and args.restore_step is not None
             else source.latest_step() or 0)
  t0 = time.time()
  if start:
    # The cut of the model into stages ties a checkpoint; the degrees and the pipeline do not.
    stages = checkpoint.stage_sizes(layout.abstract_state[0])
    meta = source.meta(start)
    if "stages" not in meta:
      raise ValueError(
          f"{args.checkpoint_dir} was written before checkpoints recorded the stages of the "
          "model: convert it once with python -m jax_titan.trainer.convert_checkpoint")
    if meta["model"] != args.model:
      raise ValueError(f"the checkpoint holds {meta['model']}, not {args.model}")
    # A checkpoint written before configurations were recorded has none.
    saved = meta.get("config", config)
    if saved != config:
      differ = sorted(k for k in saved.keys() | config.keys() if saved.get(k) != config.get(k))
      raise ValueError(
          f"the checkpoint's run had another configuration of {args.model}, in "
          + ", ".join(f"{k} ({saved.get(k)!r}, now {config.get(k)!r})" for k in differ)
          + ": resume with the same --model_overrides and --init_from")
    if layout.frozen and meta.get("frozen_from") != frozen_from:
      raise ValueError(
          f"the checkpoint's run took its frozen parameters from {meta.get('frozen_from')}, "
          f"and this one would take them from {frozen_from}: resume with the same --init_from "
          "and --seed"
      )
    if meta["stages"] != stages:
      raise ValueError(
          f"the checkpoint holds {meta['model']} in stages of {meta['stages']} parameters, "
          f"not {args.model} in stages of {stages}: resume with the same --num_stages and "
          "--stage_layers")
    (params, opt_states), _ = source.restore(start, layout.abstract_state,
                                             discard_after=source is ckpt)
    state_s = time.time() - t0
    print(f"restored step {start} from {args.restore_from or args.checkpoint_dir} in "
          f"{state_s:.1f}s", flush=True)
    report("restored", start, "restore", seconds=state_s)
  else:
    params, opt_states = layout.init()
    state_s = time.time() - t0
    print(f"initialized params and optimizer state in {state_s:.1f}s", flush=True)
    report("initialized", 0, "restore", seconds=state_s)
  log.event("state", seconds=state_s, restored_step=start)
  frozen = (layout.frozen(),) if layout.frozen else ()
  # The weights whose linear layers keep a state under fp8_delayed, by stage: a checkpoint
  # holds the state of the linear layers in its run's region.
  delayed_keys = ([sorted(s) for s in layout.abstract_delayed_state]
                  if layout.init_delayed_state else None)
  restore_delayed = bool(layout.init_delayed_state and start
                         and source.meta(start).get("delayed_state_keys") == delayed_keys)
  if layout.init_delayed_state and start and not restore_delayed:
    print("fp8_delayed: the checkpoint holds no state for these linear layers, so it starts "
          "new", flush=True)

  def delayed_at_start():
    """The state of fp8_delayed that the run starts with, as the step takes it: none under
    another recipe."""
    if not layout.init_delayed_state:
      return ()
    if restore_delayed:
      return (source.restore_delayed_state(start, layout.abstract_delayed_state),)
    return (layout.init_delayed_state(),)

  delayed = delayed_at_start()

  t0 = time.time()
  ops.reset_selections()
  lowered = layout.step.lower(params, opt_states, *delayed, *frozen, layout.input_spec,
                              layout.target_spec)
  ops.check_region()
  t1 = time.time()
  compiled = lowered.compile()
  t2 = time.time()
  print(f"lowered in {t1 - t0:.1f}s, compiled in {t2 - t1:.1f}s", flush=True)
  log.event("compile", lower_s=t1 - t0, compile_s=t2 - t1, programs=step_programs(lowered))
  report("compiled", start, "compile", lower_s=t1 - t0, compile_s=t2 - t1)
  selected = [dataclasses.asdict(s) for s in ops.selections()]
  print("ops:\n  " + ops.summary().replace("\n", "\n  "), flush=True)

  t0 = time.time()
  eval_batches = []
  if work.next_batch is not None:
    next_batch = work.next_batch
    print(f"data: {work.data}", flush=True)
  elif args.data == "synthetic":

    def next_batch(step):
      rng = np.random.default_rng((args.seed, step))
      return rng.integers(0, work.vocab_size, (num_mb * mb, seq + 1), dtype=np.int32)

  else:
    path = args.data or str(paths.work_dir() / "data/wikitext103_train.llama3.bin")
    prefix = megatron.prefix_of(path)
    if prefix:
      # Megatron's order for a run of --steps global batches. The tokens are read batch by
      # batch, so their ids are checked batch by batch too.
      sampler = megatron.Sampler(prefix, seq, num_samples=args.steps * num_mb * mb,
                                 seed=args.seed, step=start)
      print(f"data: {prefix} (Megatron indexed dataset, {sampler.num_tokens / 1e6:.1f}M "
            f"tokens, {len(sampler.samples)} samples of {seq + 1})", flush=True)
    else:
      sampler = WindowSampler(path, seq, seed=args.seed, step=start)
      print(f"data: {path} ({sampler.num_tokens / 1e6:.1f}M tokens)", flush=True)
      if sampler.max_token() >= work.vocab_size:
        raise ValueError(
            f"{path} has token ids up to {sampler.max_token()}, beyond "
            f"{args.model}'s vocabulary of {work.vocab_size}"
        )

    def next_batch(step):
      assert sampler.step == step, (sampler.step, step)
      batch = sampler.next(num_mb * mb)
      if prefix and batch.max() >= work.vocab_size:
        raise ValueError(f"{prefix} has token ids up to {batch.max()} in step {step}, beyond "
                         f"{args.model}'s vocabulary of {work.vocab_size}")
      return batch

  load_eval = None
  if args.eval_every:
    num_eval = eval_count // eval_batch
    if work.next_batch is not None:
      eval_batches = [next_batch(EVAL_STEPS + i) for i in range(num_eval)]
    elif args.data == "synthetic":
      eval_batches = [
          np.random.default_rng((args.seed, EVAL_STEPS + i)).integers(
              0, work.vocab_size, (eval_batch, seq + 1), dtype=np.int32)
          for i in range(num_eval)]
    else:
      eval_path = args.eval_data or str(
          paths.work_dir() / "data/wikitext103_validation.llama3.bin")
      if megatron.prefix_of(eval_path):
        # The index is read here; the tokens at the first validation, after run_start.
        held_out = megatron.validation_samples(megatron.prefix_of(eval_path), seq, eval_count)

        def load_eval():
          tokens = held_out.batch(0, eval_count)
          if tokens.max() >= work.vocab_size:
            raise ValueError(f"{eval_path} has token ids beyond the vocabulary")
          return list(tokens.reshape(num_eval, eval_batch, seq + 1))
      else:
        held_out = WindowSampler(eval_path, seq, seed=args.seed, step=0)
        if held_out.max_token() >= work.vocab_size:
          raise ValueError(f"{eval_path} has token ids beyond the vocabulary")
        eval_batches = [held_out.next(eval_batch) for _ in range(num_eval)]
  log.event("data", seconds=time.time() - t0)
  if args.quantization and (eval_batches or load_eval):
    # A validation batch of another size than a step's may hold a linear layer that the recipe
    # cannot run on: trace the evaluation step before training, not at the first validation.
    first = eval_batches[0] if eval_batches else np.zeros((eval_batch, seq + 1), np.int32)
    layout.eval_step.lower(params, *delayed, *frozen, *layout.put_batch(first))

  def meta(step):
    return {
        "step": step, "model": args.model, "config": config,
        "stages": checkpoint.stage_sizes(layout.abstract_state[0]),
        "data": {"seed": args.seed, "step": step}, "ops": selected,
        **({"frozen_from": frozen_from} if layout.frozen else {}),
        **({"delayed_state_keys": delayed_keys} if layout.init_delayed_state else {}),
    }

  profile = [int(s) for s in args.profile_steps.split(":")] if args.profile_steps else None
  tokens_per_step, flops_per_step = work.tokens_per_step, work.flops_per_step
  peak_flops = len(devices) * args.peak_tflops_per_device * 1e12
  watchdog = None
  if args.step_timeout > 0:
    from jax_titan.observability import watchdog as wd  # pylint: disable=g-import-not-at-top

    watchdog = wd.StepWatchdog(args.step_timeout)
  power_sampler = None
  if args.run_dir and args.power_sample_s > 0 and jax.process_index() == 0:
    from jax_titan.observability import power  # pylint: disable=g-import-not-at-top

    power_sampler = power.Sampler(
        os.path.join(args.run_dir, "power.jsonl"), args.power_sample_s).start()

  compiled_eval = None
  if args.synthetic_warmup:
    t0 = time.time()
    rng = np.random.default_rng(0)

    def synthetic(batch):
      return layout.put_batch(rng.integers(0, work.vocab_size, (batch, seq + 1), dtype=np.int32))

    for _ in range(args.synthetic_warmup):
      params, opt_states, *delayed, _, _ = compiled(
          params, opt_states, *delayed, *frozen, *synthetic(num_mb * mb))
    if load_eval or eval_batches:
      placed = synthetic(eval_batch)
      compiled_eval = layout.eval_step.lower(params, *delayed, *frozen, *placed).compile()
      jax.block_until_ready(compiled_eval(params, *delayed, *frozen, *placed))
    jax.block_until_ready((params, opt_states))
    # The warm-up changed the state: start again from the initial or restored one.
    params = opt_states = None
    if start:
      (params, opt_states), _ = source.restore(start, layout.abstract_state,
                                               discard_after=False)
    else:
      params, opt_states = layout.init()
    delayed = delayed_at_start()
    print(f"warmed up on {args.synthetic_warmup} synthetic steps in {time.time() - t0:.1f}s",
          flush=True)
    log.event("warmup", seconds=time.time() - t0, steps=args.synthetic_warmup)

  log.event("run_start", step=start)
  status, done, reached = "completed", start, False
  try:
    for step in range(start, args.steps):
      if profile and step == profile[0]:
        jax.block_until_ready((params, opt_states))
        jax.profiler.start_trace(args.profile_dir)
      tokens, targets = layout.put_batch(next_batch(step))
      t0 = time.time()
      if watchdog:
        watchdog.start(step)
      with jax.profiler.StepTraceAnnotation("train_step", step_num=step):
        params, opt_states, *delayed, loss, grad_norm = compiled(
            params, opt_states, *delayed, *frozen, tokens, targets)
        loss, grad_norm = step_status.read((loss, grad_norm), step)
      if watchdog:
        watchdog.stop()
      dt = time.time() - t0
      if profile and step == profile[1] - 1:
        jax.block_until_ready((params, opt_states))
        jax.profiler.stop_trace()
        print(f"traced steps {profile[0]}-{step} into {args.profile_dir}", flush=True)
        if args.run_dir:
          from jax_titan.observability import profile as profile_lib  # pylint: disable=g-import-not-at-top

          profile_lib.write_json(args.profile_dir, profile[1] - profile[0],
                                 os.path.join(args.run_dir, "profile.json"))
      record = {
          "step": step,
          "loss": loss,
          "grad_norm": grad_norm,
          "step_time_s": dt,
          "tokens_per_s": tokens_per_step / dt,
          "tokens_per_s_per_gpu": tokens_per_step / dt / len(devices),
          **({"mfu": flops_per_step / dt / peak_flops} if flops_per_step else {}),
          "time": time.time(),
      }
      print(
          f"step {step:4d} | loss {loss:8.4f} | grad norm {grad_norm:8.3f} | {dt * 1e3:8.1f} ms | "
          f"{record['tokens_per_s']:10.0f} tok/s"
          + (f" | MFU {100 * record['mfu']:5.1f}%" if flops_per_step else ""),
          flush=True,
      )
      log.write(record)
      report("step", step + 1, "train", loss=loss, grad_norm=grad_norm, step_time_s=dt)
      if step == start:
        peaks = [
            (d.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**30
            for d in jax.local_devices()
        ]
        print("peak HBM per device (GiB): " + " ".join(f"{p:.1f}" for p in peaks), flush=True)
        log.event("memory", step=step, peak_hbm_gib=peaks)
      if not np.isfinite(loss):
        raise FloatingPointError(
            f"non-finite loss or gradient norm ({grad_norm}) at step {step}; the step "
            "made no update, and nothing was saved after it")
      done = step + 1
      if (eval_batches or load_eval) and (done % args.eval_every == 0 or done == args.steps):
        t0 = time.time()
        if load_eval:
          eval_batches, load_eval = load_eval(), None
        placed = [layout.put_batch(b) for b in eval_batches]
        compile_s = 0.0
        if compiled_eval is None:
          compiled_eval = layout.eval_step.lower(params, *delayed, *frozen, *placed[0]).compile()
          compile_s = time.time() - t0
        t1 = time.time()
        # Every batch has eval_batch sequences of seq tokens, so the mean of the batch means
        # is the mean loss over every validation token.
        eval_loss = float(np.mean(
            [step_status.read([compiled_eval(params, *delayed, *frozen, x, t)], done)[0]
             for x, t in placed]))
        eval_s = time.time() - t1
        reached = bool(args.target_eval_loss) and eval_loss <= args.target_eval_loss
        print(f"step {done:4d} | validation loss {eval_loss:.4f} over {len(placed)} batches "
              f"in {eval_s:.1f}s" + (f" | at or below {args.target_eval_loss}" if reached else ""),
              flush=True)
        log.event("eval", step=done, loss=eval_loss, seconds=time.time() - t0,
                  compile_s=compile_s, samples=done * num_mb * mb, eval_samples=eval_count)
      ready = False
      if ckpt:
        t0 = time.time()
        force = step + 1 == args.steps or reached
        if ckpt.save(step + 1, (params, opt_states), meta(step + 1), *delayed, force=force):
          blocking = time.time() - t0
          print(f"saved step {step + 1} in {blocking:.1f}s", flush=True)
          log.event("save", step=step + 1, blocking_s=blocking)
          # A save returns once the state is in host memory.
          report("ready", done, "save")
          report("saving", done, "save")
          ready = True
      if not ready and (done == args.pause_at_step
                        or args.ready_every and done % args.ready_every == 0):
        jax.block_until_ready((params, opt_states, *delayed))
        report("ready", done, "train")
      if done == args.pause_at_step:
        # A drill restores the last checkpoint saved before the pause, which must be on storage.
        if ckpt:
          ckpt.wait_until_finished()
        report("paused", done, "pause")
        print(f"--pause_at_step: the state after step {step} is ready; waiting to be stopped",
              flush=True)
        time.sleep(_PAUSE_S)
        raise TimeoutError(f"--pause_at_step: nothing stopped the process in {_PAUSE_S} s")
      if done == args.fail_at_step:
        print(f"--fail_at_step: exiting after step {step}", flush=True)
        os._exit(75)
      if reached:
        break
    if ckpt:
      t0 = time.time()
      ckpt.close()
      log.event("checkpoint_closed", seconds=time.time() - t0)
    if args.save_params:
      from jax_titan.models import weights  # pylint: disable=g-import-not-at-top

      t0 = time.time()
      weights.save_params(args.save_params, layout.export(params))
      print(f"saved parameters to {args.save_params} in {time.time() - t0:.1f}s", flush=True)
  except BaseException as e:
    status = f"{type(e).__name__}: {e}"[:500]
    raise
  finally:
    if power_sampler:
      power_sampler.stop()
    log.event("end", status=status, steps_done=done - start,
              **({"target_reached": reached} if args.target_eval_loss else {}))
    log.close()
    report("end", done, "end", status=status)
    if events:
      events.close()
  if args.run_dir and jax.process_index() == 0:
    from jax_titan.observability import summarize  # pylint: disable=g-import-not-at-top

    try:
      summarize.write_results(args.run_dir, skip=min(5, (args.steps - start) // 2))
      print(f"results: {os.path.join(args.run_dir, 'results.json')}", flush=True)
    except (ValueError, KeyError, OSError) as e:
      print(f"no results.json: {type(e).__name__}: {e}", flush=True)
    try:
      from jax_titan.observability import plot  # pylint: disable=g-import-not-at-top

      figures = plot.plot_run(plot.series(args.run_dir), _mkdir(args.run_dir, "figures"))
      print(f"figures: {', '.join(map(str, figures))}", flush=True)
    except ImportError:
      pass
  distributed.shutdown()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
