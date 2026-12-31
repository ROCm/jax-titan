---
name: jax_titan_training
description: >-
  Runs, monitors, compares and cleans up JAX-Titan training jobs on AMD
  Instinct GPUs. Use when launching or benchmarking jax_titan.trainer.train or
  the examples, when checking a shared dev node before a job (disk space
  left, the top disk users, which users hold the GPUs), when a run hangs,
  slows down, runs out of memory or diverges, when comparing pipeline
  schedules or layouts against the no-pipeline baseline, and after a job
  finishes, fails or is stopped, to stop its processes, free the GPUs and
  remove checkpoints.
---

# JAX-Titan Training Guide

## Core Principle

GPU time on a shared node is the scarce resource. Start a run only on an idle
node, put a timeout on every run, judge every result against a baseline
measured on the same stack, and free the GPUs and disk as soon as a job is
over. Keep notes in `${JAX_TITAN_ROOT}/notes/debug-log.md` (`JAX_TITAN_ROOT`
defaults to `.jax_titan` next to the repo); read it at the start of every new
debug session.

## Before a Run

1. On the host, run `scripts/preflight_dev.sh` (about 25 s): disk space left
   on each filesystem, the top 10 users by disk (`--top N`; home and temp
   directories plus container layers), and which users hold each GPU, with
   the GPUs that have no load. `scripts/gpus_free.sh` must print `free`. If
   either shows busy GPUs, wait or ask the user. Never stop another user's
   process without the user's explicit permission.
2. In the container: `source scripts/env.sh`, and pass
   `XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS"` to GPU runs.
3. After code changes, run the CPU tests first: `python -m pytest tests/`.
4. Plan checkpoint space against the free space the preflight reports: a
   Llama 3.1 8B checkpoint is 80 GB and the trainer keeps the latest two.
   `/dev/shm` is host RAM, so do not leave checkpoints there.
5. Wrap the run in `timeout -s KILL <seconds>`, record it with `--run_dir`
   (step records and timeline events, `env.json`, GPU power, `results.json`;
   see `docs/metrics.md`), and send stdout and stderr to
   `${JAX_TITAN_ROOT}/logs/<topic>/<run>.out`.
6. To answer how long a training run takes on given GPUs, or whether it fits,
   use `python -m jax_titan.planning.budget` (CPU only; `docs/planning.md`).
   Pass `--from_run` with a measured run directory rather than relying on the
   assumed 40% MFU, and say which MFU the estimate used. To predict a larger
   GPU count, calibrate first: `python -m jax_titan.planning.step --calibrate
   RUN --ladder ...` sets each part of the step (compute, collectives, bubble,
   runtime gaps) against the run's profile. When a part disagrees, report that
   part, not a lower MFU.
7. `scripts/bench_collectives.sh` measures RCCL (and MORI-EP when installed)
   on every GPU of the node: check `scripts/gpus_free.sh` first, as for a
   training run.

## Launch

```bash
# Pipeline: 2 stages x 4 GPUs, data parallelism inside each, zero-bubble
# schedule (default).
export JAX_TITAN_LAUNCH_TIME=$(date +%s.%N)
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" timeout -s KILL 1800 python -m jax_titan.trainer.train \
  --model=llama3.1-8b --pipeline_parallel=2 --data_parallel=4 --microbatches=8 \
  --microbatch_size=4 --seq_len=2048 --steps=30 --run_dir=$RUN > $RUN.out 2>&1

# The same step without a pipeline: no flag (FSDP over all GPUs) or
# --data_parallel=8; --num_stages=2 alone keeps the pipeline's stages.

# A model of another repository is called whole (docs/adapters/): FSDP
# (no flag) or --data_parallel=8. MaxDiffusion's FLUX.1 on synthetic batches:
... --model=maxdiffusion:flux-dev --microbatches=1 \
  --microbatch_size=8 --resolution=512 --lr=1e-5 ...

# A MaxText model on its own token file
# (python -m jax_titan.data.text --tokenizer=DIR --name=qwen3).
... --model=maxtext:qwen3-8b --microbatches=1 \
  --microbatch_size=32 --data=$JAX_TITAN_ROOT/data/wikitext103_train.qwen3.bin ...

# A causal language model of transformers, or FLUX.1's denoiser of diffusers,
# traced through torchax (docs/adapters/).
... --model=transformers:$MODELS/qwen3-8b \
  --microbatches=1 --microbatch_size=32 --data=$JAX_TITAN_ROOT/data/wikitext103_train.qwen3.bin ...
... --model=diffusers:FluxTransformer2DModel --model_overrides='{"guidance_embeds": true}' \
  --microbatches=1 --microbatch_size=8 --resolution=512 --lr=1e-5 ...

# MaxDiffusion's Wan 2.1 1.3B on clips of 17 frames.
... --model=maxdiffusion:wan2.1-t2v-1.3b --microbatches=1 \
  --microbatch_size=8 --resolution=480 --frames=17 --lr=1e-5 ...

# JAX-Titan's own FLUX.1 on the batches of the two FLUX.1 adapters, no pipeline.
... --model=flux-dev --microbatches=1 --microbatch_size=8 \
  --resolution=512 --lr=1e-5 ...

# JAX-Titan's own Ideogram 4, on synthetic batches (docs/recipes/ideogram4.md).
... --model=ideogram4 --microbatches=1 --microbatch_size=8 --lr=1e-5 ...

# Fine-tuned on images: a cache from jax_titan.data.ideogram, the published
# transformer to start from, the trained parameters written at the end.
... --model=ideogram4 --microbatches=1 \
  --microbatch_size=8 --resolution=512 --lr=1e-5 --data=$CACHE \
  --init_from=$CKPT/transformer --save_params=$OUT ...

# JAX-Titan's own Command A+ on token windows, as one stage
# (docs/recipes/command_a_plus.md); --init_from takes a checkpoint in the
# published layout.
... --model=command-a-plus --lr=1e-5 ...

# The published Command A+ (218.75B) fine-tuned on a cache of conversations
# from jax_titan.data.command_a: a pipeline of 4 stages on 4 GPUs, the experts
# and the embedding frozen, 176-185 GiB in use per GPU.
... --model=command-a-plus --pipeline_parallel=4 --microbatches=4 \
  --microbatch_size=2 --lr=1e-5 --data=$CACHE --init_from=$CKPT \
  --freeze=experts,embed --save_params=$OUT ...
```

Several processes (docs/multi_process.md): every process takes the same
flags plus `--num_processes=N --process_id=I --coordinator_address=HOST:PORT`
and, on one host, `--local_device_ids` for its GPUs. Start them together, each
with its own timeout; one that dies leaves the others in a collective until
`--heartbeat_timeout_s` (100 s by default) or `--step_timeout` ends them, so
stop every process of the run before cleaning up. Process 0 writes
`train.jsonl`, the others `train.p<i>.jsonl`. The driver starts them and
restarts them from the last committed checkpoint when one fails, under a
timeout of its own: `python -m jax_titan.runtime.driver --run_dir=$RUN
--num_processes=2 --local_device_ids=0,1,2,3/4,5,6,7 -- TRAINER_FLAGS`;
`$RUN/driver/summary.json` has the outcome and each recovery. `--agent=PATH`
runs each process under SeleneRT's agent (docs/selene_rt.md).

Layout flags: the degrees multiply to the GPUs of the run, and FSDP takes
what the others leave, so no flag is FSDP over all GPUs with no pipeline.
`--pipeline_parallel=N` (N device meshes), `--data_parallel=N` (copies of the
state along a device mesh's data axis; with FSDP above 1 as well it is hybrid
sharding, which is refused), `--tensor_parallel=N`, `--num_stages` (a
multiple of `--pipeline_parallel`, more for the circular schedules; alone,
the stages run in one `jax.jit` program), `--stage_layers`, `--schedule`,
`--reduce_grads` (pipelines only). `--show_placement` prints the device
meshes and every parameter's tensor placement and stops; the first log line
gives the parallelism, as `PP 2 x DP 4 | 2 stages | ...`. Checkpoints:
`--checkpoint_dir`, `--checkpoint_every`; rerunning resumes, also with other
degrees, as long as the stages are the same; `python -m
jax_titan.trainer.convert_checkpoint DIR` converts a checkpoint the trainer
refuses for recording no stages. See `docs/pipelines.md`. Operators:
`--ops=attention=te` (TE fused attention) or `--ops=attention=aiter`; TE's
FP8 GEMMs and every JAX-AITER op need `--per_device=shard_map` with per-step
reduction, and the `ops:` lines after `compiled in` show what each op ran
on. `--quantization=fp8|fp8_delayed|mxfp8|mxfp4` quantizes the linear
layers of the model's default region, on `xla` unless `--ops` names `te`, or
`aiter` for `mxfp4`, for `linear` and `swiglu` (`fp8` on `te` is refused with
FSDP: write `--data_parallel`); a linear layer that the recipe cannot run on stops the
run while the step is traced, and `--quantization_exclude` leaves it in BF16.
`fp8_delayed` (Llama, no pipeline) keeps a scale and an amax history per GEMM,
which its checkpoints hold (docs/quantization.md). `ideogram4`, `maxdiffusion:ideogram4` and `command-a-plus` take a
pipeline only with data parallelism inside, so name `--data_parallel` with
the GPUs of a device mesh (`--pipeline_parallel=2 --data_parallel=4` on 8),
and gradients are reduced per microbatch; `--stage_layers` counts their
layers or blocks, and `--model_overrides` takes JSON config overrides.
`command-a-plus` is one stage, or more with `--freeze=embed`. Any other
`maxtext:`, `maxdiffusion:`, `transformers:` or `diffusers:` model, and
`flux-dev` and `flux-schnell`, has no pipeline: it trains with FSDP (no
flag) or `--data_parallel`, a language model on token files of its own
tokenizer (`--data` and `--eval_data` default to Llama 3's).

## Monitor

- Compiling a 2-stage pipeline step takes 66-116 s, since MPMD programs
  bypass the persistent cache; step 0 adds 20-25 s.
- Read the `peak HBM per device` line after step 0.
- Report step time from `python -m jax_titan.observability.summarize RUN`
  (p50, p95 and max over steady steps; `--skip` drops warmup). Exclude
  profiled steps (`--profile_steps`): the first traced step carries profiler
  startup cost.
- Red flags:
  - No step 0 within 3 minutes of `compiled in`: grep the log for
    `may be stuck` with `Initialize clique`. That RCCL hang happens when
    another job uses the same GPUs and does not recover. Stop the run, see
    who holds the GPUs with `scripts/preflight_dev.sh`, and rerun on an idle
    node.
  - `RESOURCE_EXHAUSTED` in a fragment such as `p33_stage1_fwd_call15`: use
    fewer microbatches, FSDP inside the stages (drop `--data_parallel`), or
    `--tensor_parallel`.
  - `NotImplementedError` before compiling, naming the model (`has not run
    with FSDP inside a pipeline`, `has no stages`, `has not run with TP`) or
    hybrid sharding: the flags ask for what the model or the trainer does
    not run; most messages name the flag to write instead. Check the first
    log line's parallelism, or `--show_placement`, before a long run.
  - `Input signature does not match the signature of the compiled function`
    at step 1: see `jax_titan_debug`.
  - A non-finite loss or gradient norm: the step made no update, nothing is
    saved after it, and the trainer raises `FloatingPointError`; stop and
    compare against the last good run.
  - `step watchdog: ... exiting` and exit code 124: a step ran past
    `--step_timeout` (or 10x the median); the log holds every thread's stack.
    See `jax_titan_debug`.

## Compare

- Include the no-pipeline baseline (`--data_parallel=8` and no flag, FSDP),
  measured on the same day and stack. Check every new pipeline layout with
  Gate 0 against the same stages without a pipeline (`--num_stages=N`
  alone): `summarize --gate0 REFERENCE RUN --gate0_steps 10 --gate0_rtol
  2e-3`. With 16,384 tokens per step, bf16 rounding alone moved
  two runs of one layout apart by more than that; compare such layouts in fp32
  (`--dtype=float32`, or `--model_overrides='{"dtype": "float32"}'` for `maxtext:`
  models).
- For a published number, run three repeats and report the median and
  spread (`summarize` prints both and a regression threshold), and MFU
  against the calibrated ceiling too (`--ceilings`, from
  `python -m jax_titan.observability.ceilings`).
- To set an adapter against JAX-Titan's own model of the same structure, train
  both with the same arguments but `--model` (and the `--model_overrides` that
  make the model structures the same), three runs each, and read them
  with `python -m jax_titan.observability.compare REFERENCE RUN ...`
  (`docs/adapters/comparison.md`): it groups the repeats and prints the
  loss per window of steps, the validation loss and tokens/s per GPU against
  the reference.
- Change one thing at a time. To A/B a code change, run the old variant from
  a `git worktree` with `JAX_TITAN_ROOT` exported.
- `--steps` sets the cosine decay length, so compare loss curves only between
  runs with the same `--steps`. GPU runs are not bitwise reproducible; the
  CPU parity check (`examples/llama_mpmd_parity.py`) is the numerics
  reference.
- Put per-step JSONL under `docs/results/<date>/`, and the table on the
  model's recipe page in `docs/recipes/`, or in `docs/pipelines.md` for a
  pipeline, a layout or an operator.

## After the Job: Free the GPUs and Disk

Do this as soon as a job finishes, fails, hangs or is no longer needed.

```
Cleanup progress:
- [ ] The job is over: the log shows the last step, or you decided to stop it
- [ ] Dry run: scripts/cleanup_after_train.sh [--checkpoint DIR ...]
- [ ] Apply:   scripts/cleanup_after_train.sh --yes [--checkpoint DIR ...]
- [ ] scripts/gpus_free.sh prints free, or lists only other users
- [ ] Large artifacts you created are removed or kept on purpose
- [ ] A SPUR allocation you made is released
- [ ] Report what was stopped and deleted, with sizes, and the GPU state
```

`scripts/cleanup_after_train.sh` touches only the current user's processes
and files. With `--yes` it:
1. stops JAX-Titan processes (trainer, examples, tests): SIGTERM, then
   SIGKILL after 30 s;
2. waits until none of the user's processes hold a GPU;
3. removes the user's stale RCCL segments, `/dev/shm/nccl-*`, which killed
   runs leave behind at about 40 MB each;
4. removes each `--checkpoint DIR` that is below `/dev/shm`, `/tmp` or
   `${JAX_TITAN_ROOT}`, owned by the user, and holds an Orbax checkpoint;
5. removes the user's GPU core dumps, `gpucore.<pid>.gpu`, from the
   repository and `${JAX_TITAN_ROOT}`.

Other artifacts to check: profiler traces under `--profile_dir`, IR dumps
under `${JAX_TITAN_ROOT}/dumps/`, and A/B worktrees (`git worktree remove`).
Keep JSONL and stdout logs.

Rules:
- Delete only checkpoints you created for a test or that the user named.
  Ask before deleting one a run may resume from.
- Stopping the host-side `docker exec` client does not stop the process in
  the container; stop the process itself, as the script does.
- On a shared node, list processes before stopping any, and stop only your
  own. Write `pkill -f` patterns as `"[j]ax_titan.trainer.train"` so they do
  not match their own command line.
- A stopped process can stay in `rocm-smi --showpids` as a zombie (`Z`) until
  its parent reaps it; it no longer holds GPU memory.
- After a GPU memory fault (`Memory access fault by GPU node-N`), ROCm writes
  all GPU memory to `gpucore.<pid>.gpu` in the process's working directory:
  502 GB from one faulting kernel on 8x MI355X, enough to fill the shared
  disk. `scripts/env.sh` sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` to prevent
  it. If a dump appears anyway, delete it at once (`rm gpucore.<pid>.gpu`, or
  the cleanup script) and check `df -h /`; do not wait for the job to end.

## Rationalizations to Reject

| Excuse | Reality |
|--------|---------|
| "The node looked free a minute ago" | Check again right before the run; another job hangs both |
| "Let it run, step 0 is just slow" | Past compile plus 3 minutes, it is the RCCL hang |
| "Clean up later" | Leftover processes hold 75% of every GPU's memory |
| "That checkpoint is probably unused" | Ask, unless you created it for a test |
| "Keep the GPU core dump to debug the fault" | It holds all GPU memory, hundreds of GB on a shared disk; reproduce the fault on one GPU with small inputs |
| "Faster than last week's number" | Compare against a baseline from the same stack and day |

## Additional Resources

- [reference.md](reference.md): run naming, the per-run checklist and the
  notes format
- `docs/tools.md`: every script and command-line tool, by the stage of a
  training job
- `docs/pipelines.md`: schedules, layouts, checkpoints and measured results
- `docs/recipes/`: one page per model of JAX-Titan's own, with its commands
  and measured results
- `docs/planning.md`: training budgets (time, GPU-hours, energy, memory) per
  GPU type
- `docs/getting_started.md`: container, build and environment
- `docs/amd-jax-train-runbook/`: SPUR cluster access and node usage

## Pairing

Pair with `jax_titan_coding` when code changes are needed, and with
`jax_titan_debug` when the fault is in jaxlib, XLA, Shardy or ROCm.
