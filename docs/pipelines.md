# Pipelines

A JAX-Titan pipeline step is one Shardy MPMD program. Each stage is a named
computation on a device mesh, and each microbatch is an `mpmd.call` with its
own call counter. Shardy splits the step into fragments, one XLA program per
stage, microbatch and direction, and orders them with a pipeline schedule.
The whole step runs as one IFRT IR program; every stage keeps its own
optimizer state on its device mesh.

## Running a pipeline

Every strategy of parallelism has a degree, and the degrees multiply to the
devices of the run: `pipeline_parallel x data_parallel x fsdp_parallel x
tensor_parallel`. The degree of FSDP is what the other degrees leave, so a
run without a flag is FSDP over all devices on one device mesh, with no
pipeline.

- **`--pipeline_parallel=N`** runs the model as a pipeline on N device meshes
  of one shape, each over the next block of consecutive devices. Stage `i` of
  the model runs on device mesh `i % N`.
- **`--num_stages=M`** cuts the model into M stages, a multiple of N and by
  default N; more stages than device meshes are for the circular schedules.
  Without `--pipeline_parallel`, the stages run in one `jax.jit` program on
  one device mesh: the reference that a pipeline of the same stages is tested
  against.
- **Inside each device mesh** a run is what it is without a pipeline: FSDP
  by default, data parallelism with `--data_parallel`, and tensor parallelism
  with `--tensor_parallel` ([Inside a device mesh](#inside-a-device-mesh)).

On 8 GPUs:

| Flags | Device meshes |
|---|---|
| none | one of 8, with FSDP: no pipeline |
| `--pipeline_parallel=2` | two of 4, with FSDP inside each |
| `--pipeline_parallel=2 --data_parallel=4` | two of 4, with data parallelism inside each |
| `--pipeline_parallel=2 --tensor_parallel=4` | two of 4, with tensor parallelism inside each |
| `--pipeline_parallel=2 --num_stages=4 --data_parallel=4 --schedule=CIRCULAR` | two of 4, with two stages on each |
| `--num_stages=2` | one of 8, with FSDP and both stages on it: no pipeline |

A run prints its parallelism in one line, such as `PP 2 x FSDP 4 | 2 stages |
schedule=ZERO_BUBBLE_H1 | gradients reduced per step`, and names the
parameters that FSDP left unsharded. `--show_placement` prints the device
meshes and the tensor placement of every parameter, stage by stage, and stops
before the training state is made.

Llama takes all of these. Ideogram 4, `maxdiffusion:ideogram4` and Command
A+, the last with its embedding frozen (`--freeze=embed`), take a pipeline
with data parallelism inside each device mesh only, so their pipeline names
`--data_parallel` with the devices of a device mesh: `--pipeline_parallel=2
--data_parallel=4` on 8 GPUs. FLUX.1 and every other model of another
repository run on one device mesh, with FSDP or data parallelism. The trainer
refuses what a model does not take, with a message that names the model.

## Schedules

`--schedule` names an entry of Shardy's pipeline registry. Every schedule
below matches single-mesh `jax.jit` in the CPU parity tests (`tests/`).

| Schedule | Order | Notes |
|---|---|---|
| `ZERO_BUBBLE_H1` (default) | 1F1B, with each backward split into an input-gradient and a weight-gradient fragment; weight gradients fill the bubble | Fastest on MI355X in every layout tried |
| `ZERO_BUBBLE_H2_*` | Zero-bubble with more forward fragments in flight | Same speed as H1 on 2 stages |
| `ONE_FWD_ONE_BWD` | 1F1B | |
| `GPIPE` | All forward fragments, then all backward fragments | Same speed as 1F1B on 2 stages |
| `GPIPE_BUT_1F1B_FOR_LAST_MESH` | GPipe, 1F1B on the last mesh | |
| `CIRCULAR`, `CIRCULAR_WITH_REVERSED_BACKWARD` | Several stages per mesh, all forward then all backward | Needs `--num_stages` above `--pipeline_parallel` |

With a schedule, JAX-Titan sets the Shardy option
`mpmd_merge_inferred_after_scheduling`. Without it, Shardy merges the
optimizer update into microbatch 0's backward fragment before scheduling,
so that fragment runs after every other backward fragment on every mesh.
jaxlib passes this option on since
[openxla/shardy#1821](https://github.com/openxla/shardy/pull/1821); an older
one drops it silently.

Shardy logs each mesh's fragment order when it compiles a step, in lines
starting `Module jit_train_step on mesh`. With 2 stages and 4 microbatches,
1F1B now runs F0 F1 B0 F2 B1 F3 B2 B3 on the first mesh and F0 B0 F1 B1 F2
B2 F3 B3 on the second.

## Inside a device mesh

Each device mesh has a `data` and a `tensor` axis. A microbatch is sharded
along `data`, so in a pipeline `--microbatch_size` is a multiple of that
axis's size.

- **FSDP** (default): each stage's parameters and optimizer state are
  sharded across the data axis, whose size is the degree that the other
  degrees leave. With `--reduce_grads=step`, each device all-gathers its
  parameter copy once per step and gradients are reduce-scattered once per
  step, as with ZeRO-2. With `--reduce_grads=microbatch`, weights are
  all-gathered and gradients reduce-scattered in every microbatch, as with
  FSDP (ZeRO-3).
- **`--data_parallel=N`**: data parallelism; each stage's parameters and
  optimizer state are replicated on the N devices of the data axis.
  `--reduce_grads=step` gives each device its own parameter copy, so
  gradients are summed across devices once per step;
  `--reduce_grads=microbatch` all-reduces them in every microbatch's backward
  pass. N is the whole data axis: data parallelism together with FSDP over
  more than one device is hybrid sharding, which the trainer refuses.
- **`--reduce_grads`** is `step` by default for Llama and `microbatch` for the
  other models. It and `--per_device` are for a pipeline: without one, a step
  reduces its gradients once.
- **`--tensor_parallel=N`**: Megatron-style tensor parallelism over `N`
  consecutive devices of each device mesh. Attention heads, MLP columns and
  the output vocabulary are sharded; `jax_titan.parallel` derives the
  shardings from the logical axes `models/llama.py` gives each parameter, and
  the trainer refuses a degree that does not divide what it splits.
- **`--stage_layers=17,15`**: decoder layers per stage. The last stage also
  runs the output head and loss, so giving it fewer layers balances the
  stages.

## Checkpoints

`--checkpoint_dir=DIR` saves parameters and optimizer state, and the state of
`--quantization=fp8_delayed`, with Orbax after the last step, and every
`--checkpoint_every` steps; rerunning the same command resumes from the latest
checkpoint in `DIR`, including the data position. Each stage's state is saved
from, and restored onto, its own device mesh. Restoring places arrays on the
tensor placements of the current command.

A checkpoint records the model's configuration, and a run that resumes with
another one is refused, with the fields that differ. It also records the
number of parameters of each stage, and is tied to that cut of the model and
to nothing else of a run's parallelism: a run resumes with the same
`--num_stages` and `--stage_layers`, with other degrees, and with or without
a pipeline over the same stages. A checkpoint of `--pipeline_parallel=2
--data_parallel=4`, for example, resumes under `--pipeline_parallel=2`, with
FSDP inside the device meshes, or under `--num_stages=2`, with no pipeline.

A checkpoint that does not record its stages is refused, and is converted
once with `python -m jax_titan.trainer.convert_checkpoint DIR`. Where it
holds one tree per stage, the tool rewrites its record in place. Where it
holds one tree for the whole model, as a Llama checkpoint written without a
pipeline does, `--out NEW_DIR` writes it as a model of one stage into a
directory that does not exist yet. The tool refuses a checkpoint of a run
that drew its frozen parameters from a seed and not from `--init_from`: a
checkpoint does not hold frozen parameters, and a seed gives other weights
than it did. The tool runs on the CPU.

- On CPU, a run resumed from step 3 matches the uninterrupted run exactly.
- On 8x MI355X, Llama 3.1 8B resumed from step 10 matches the uninterrupted
  run to 1e-7 at step 10 and exactly at step 11.
- A Llama 3.1 8B checkpoint is 80 GB. Saving it blocked training for 31-39 s
  while the arrays were copied to host memory, and the step after one save
  took 41 s while Orbax wrote it out in the background. Restoring from
  `/dev/shm` took 60 s. Checkpoint less often than every few minutes until
  saving is faster.

## Commands of the earlier flags

An earlier version of the trainer took `--parallel` (`mpmd`, `dp` or `fsdp`),
`--stage_fsdp` and `--stages_per_mesh`, and ran a pipeline of two stages with
data parallelism inside when no flag said otherwise. Its commands translate
as below, with D the devices of the run. The flags of the tables of results
on this page are such translations of the commands that ran.

| Earlier command | Now |
|---|---|
| `--parallel=fsdp` | no flag |
| `--parallel=dp` | `--data_parallel=D` |
| no flag, or `--parallel=mpmd`: a pipeline of two stages with data parallelism inside | `--pipeline_parallel=2 --data_parallel=D/2` |
| `--num_stages=N`: a pipeline with data parallelism inside | `--pipeline_parallel=N --data_parallel=D/N` |
| `--num_stages=N --stage_fsdp` | `--pipeline_parallel=N` |
| `--stage_fsdp` alone | `--pipeline_parallel=2` |
| `--tensor_parallel=T` alone: a pipeline of two stages with data parallelism inside | `--pipeline_parallel=2 --data_parallel=D/(2T) --tensor_parallel=T` |
| `--num_stages=N --stages_per_mesh=K`, data parallelism inside | `--pipeline_parallel=N/K --num_stages=N --data_parallel=D*K/N` |
| `--parallel=dp --num_stages=N`, a model other than Llama | `--num_stages=N --data_parallel=D` |
| `--parallel=fsdp --num_stages=N`, a model other than Llama | `--num_stages=N` |
| `--tensor_parallel`, `--stage_layers`, `--schedule`, `--reduce_grads`, `--per_device`, `--mpmd_options` | the same |

Without a pipeline, that version did not hold every model in the stages its
flags named, and a checkpoint is tied to the stages it holds:

- **Llama** was one stage under `--parallel=dp` and `fsdp`, whatever
  `--num_stages` said: the flag chose only how the weights were drawn. Its
  translation has no `--num_stages`.
- **Ideogram 4 and Command A+** were two stages under `--parallel=dp` and
  `fsdp` where `--num_stages` was not given. Their translation adds
  `--num_stages=2`.

A checkpoint of that version is converted once with `convert_checkpoint`
([Checkpoints](#checkpoints)), which prints the stages of every step it
converts. A seed gives other initial weights than it did in that version, and
the same weights for every cut of a model into stages.

Quantized GEMMs were operator providers of `--ops` before `--quantization`
set the recipe apart from the backend
([design/quantization.md](design/quantization.md#34-the-earlier-provider-names)).
The earlier names are refused, with the new form in the message:

| Earlier command | Now |
|---|---|
| `--ops=linear=xla_fp8,swiglu=xla_fp8` | `--quantization=fp8` |
| `--ops=linear=xla_mxfp8,swiglu=xla_mxfp8` | `--quantization=mxfp8` |
| `--ops=linear=xla_mxfp4,swiglu=xla_mxfp4` | `--quantization=mxfp4` |
| `--ops=linear=te_fp8,swiglu=te_fp8` | `--quantization=fp8 --ops=linear=te,swiglu=te` |
| `--ops=linear=te_mxfp8,swiglu=te_mxfp8` | `--quantization=mxfp8 --ops=linear=te,swiglu=te` |

## Results (2026-11-05, 8x MI355X)

Llama 3.1 8B with 65,536 tokens per step (8 microbatches of 4 sequences of
2,048 tokens), full remat, XLA attention and AdamW on WikiText-103. Every run
starts from the same weights and trains on the same batches; all step-0
losses are 12.59. Step times are medians over steps 5-29. Per-step metrics
are in [results/2026-11-05](results/2026-11-05). The stack is jax
`6b39d495e5` and XLA `d23c30982a` with the jaxlib and Shardy patches of that
time.

Pipelines with 2 stages of 4 GPUs, `--pipeline_parallel=2` and the extra
flags:

| Schedule | Inside each stage | Extra flags | Step | Tokens/s | MFU | Peak HBM per GPU |
|---|---|---|---|---|---|---|
| Zero-bubble H1 | DP, 16 and 16 layers | `--data_parallel=4` | 1.454 s | 45.1k | 10.5% | 180-181 GiB |
| Zero-bubble H1 | DP, 17 and 15 layers | `--data_parallel=4 --stage_layers=17,15` | 1.426 s | 46.0k | 10.7% | 171-190 GiB |
| Zero-bubble H1 | FSDP, reduce per step | | 1.528 s | 42.9k | 10.0% | 141-143 GiB |
| Zero-bubble H1 | TP4 | `--tensor_parallel=4` | 1.788 s | 36.7k | 8.5% | 45-60 GiB |
| 1F1B | DP | `--data_parallel=4 --schedule=ONE_FWD_ONE_BWD` | 1.684 s | 38.9k | 9.1% | 181-182 GiB |
| 1F1B | FSDP, reduce per microbatch | `--schedule=ONE_FWD_ONE_BWD --reduce_grads=microbatch` | 2.550 s | 25.7k | 6.0% | 43-47 GiB |
| GPipe | DP | `--data_parallel=4 --schedule=GPIPE` | 1.692 s | 38.7k | 9.0% | 181-182 GiB |

Other pipeline shapes, and the same step without a pipeline:

| Layout | Flags | Step | Tokens/s | MFU | Peak HBM per GPU |
|---|---|---|---|---|---|
| Zero-bubble H1, 4 stages of 2 GPUs | `--pipeline_parallel=4 --data_parallel=2` | 1.610 s | 40.7k | 9.5% | 81-105 GiB |
| Circular, 4 stages on 2 meshes of 4 GPUs | `--pipeline_parallel=2 --num_stages=4 --data_parallel=4 --schedule=CIRCULAR` | 1.709 s | 38.3k | 8.9% | 164-171 GiB |
| No pipeline, data parallel over 8 GPUs | `--data_parallel=8` | 0.833 s | 78.7k | 18.4% | 127 GiB |
| No pipeline, FSDP over 8 GPUs | none | 0.795 s | 82.4k | 19.2% | 26 GiB |

Compiling a 2-stage pipeline step takes 66-116 s; MPMD programs do not use
JAX's persistent compilation cache yet. The no-pipeline programs compile in
37-129 s and come from the cache after the first run.

### What the numbers show

- **Zero-bubble H1 is the fastest schedule**, 1.16x faster than 1F1B at the
  same memory. Giving the last stage one layer fewer adds 2%: that stage also
  runs the 128k-vocabulary output head and the loss, about 11% more FLOPs.
- **The bubble, from step times.** With 4 and 8 microbatches, step time is
  a fixed cost plus 0.16 s per microbatch for both schedules. The fixed cost
  is 0.47 s for 1F1B and 0.24 s for zero-bubble H1, 27% and 16% of the step
  at 8 microbatches. 1F1B's theoretical bubble with 2 stages and 8
  microbatches is 1/9 of the step; the rest of the fixed cost is
  once-per-step work, such as the gradient all-reduce and the optimizer
  update. 16 microbatches ran out of memory on the last stage. These runs
  predate the switch back to casting before the scan, which made steps
  2-3% faster.
- **The bubble, from traces.** In a zero-bubble trace, the last stage's GPUs
  are idle 14% of the time and the first stage's 32%; the first stage waits
  on the heavier last stage. Collectives take 10% and cross-mesh copies 1%.
- **FSDP inside stages** saves 40 GiB per GPU for 5% more step time when
  gradients are reduced once per step. Reducing them in every microbatch, as
  FSDP usually does, cuts memory to 43-47 GiB, a quarter of the data-parallel
  layout, at 1.5x the step time. Larger models need one of these to fit.
- **TP4 inside stages** uses a quarter to a third of the memory at 1.23x the
  step time. Tensor-parallel all-reduces are 22% of a TP2 trace, not
  overlapped with compute.
- **Cross-mesh transfers are cheap here.** Each microbatch moves 16 MiB of
  activations per GPU in about 0.29 ms (58 GB/s, one xGMI link), 0.3% of a
  step. rocprofiler reports them as `MemcpyH2D` on the receiving GPU, with
  no copy on the sender.
- **The pipeline is still 1.8x slower than FSDP on one node.** Besides the
  fixed per-step cost, each GPU runs 14.2k kernels per step against 4.0k for
  FSDP, because it processes one sequence at a time; the same FLOPs take more,
  smaller kernels. Pipelines are for models and clusters that outgrow FSDP,
  such as multi-node runs.
- **Tried and dropped:** casting the weights to bf16 inside the
  rematerialized layer, because the backward pass then casts again: 2-3%
  slower with 2 stages, 19% slower with 4, and 5-10 GiB more per GPU. XLA
  command buffers were 2% slower.

Earlier measurements on 2026-11-04 with 1F1B: reducing gradients once per
step instead of in every microbatch made the step 1.3x faster (2.20 s to
1.70 s) for 10-15 GiB more memory per GPU. Their logs are in
[results](results).

## Global gradient clipping and MaxText's own trainer (2026-11-07, 8x MI355X)

Since 2026-11-07 every pipeline clips by one gradient norm over all stages
(the global norm of `optax.clip_by_global_norm`, which per-stage clipping
only approximated) and skips the update when the norm is not finite; every
result above used per-stage clipping. Medians over steps 5-29, Llama 3.1 8B
with 65,536 tokens per step, 2 stages of 4 GPUs, zero-bubble H1, gradients
reduced per step; per-step records are in
[results/2026-11-07](results/2026-11-07).

| Attention | Step | Against per-stage clipping |
|---|---|---|
| native | 1.502 s | 1.457 s (+3.1%) |
| TE fused attention | 1.310 s | 1.26 s (+4%) |

MaxText's own trainer (`maxtext.trainers.pre_train.train`, MaxText 0.2.5,
synthetic data, the same 65,536 tokens per step, full remat), with MaxText's
attention (`attention=dot_product`) unless the row says TE:

| MaxText trainer layout | Step | Tokens/s per GPU | JAX-Titan's Llama as a pipeline |
|---|---|---|---|
| FSDP over 8 GPUs | 0.723 s | 11.3k | |
| Its pipeline: 2 stages x 4 GPUs (FSDP inside), 8 microbatches, 16 layers per stage | 1.763 s | 4.6k | 1.502 s |
| Its pipeline, 2026-11-09 | 1.755 s | 4.7k | |
| Its pipeline with TE fused attention (`attention=cudnn_flash_te`), 2026-11-09 | 1.538 s | 5.3k | With TE, the same day: 1.278 s |

- **Global clipping costs 3-4%.** As first written it cost 16% with per-step
  reduction (1.70 s; an A/B at the previous two commits, 1.457 s at
  `d18cbca` and 1.452 s at `e9dc50f`, ruled out the operator work). Traces
  showed the same compute and exposed communication per step but 0.33 s more
  idle time on both meshes. The update needs every stage's gradient norm, and
  Shardy merged it, as an inferred op, into the first mesh's last backward
  fragment, so that fragment waited for the second mesh's whole gradient
  all-reduce, and the two all-reduces ran one after the other. Shardy never
  merges two user fragments, but merges user fragments with compatible stage
  ids: each stage's gradient reduction with its sum of squares, and its
  update, are now named computations with stage ids of their own, so only the
  small update waits for the other stages' sums (1.502 s). Named computations
  that share stage ids (1.701 s) and the Shardy options
  `mpmd_absorb_inferred_fragments_on_entry_point_function` (1.69-1.74 s) and
  `mpmd_merge_inferred_after_scheduling=false` (1.68-1.73 s) did not help.
  With per-microbatch reduction the same structure made TE attention's custom
  partitioning fail to compile, so that path keeps the inferred update.
- **MaxText's own pipeline is 1.17x slower than JAX-Titan's.** MaxText's
  pipeline is one SPMD program with a GPipe-like loop. It shards weights and
  optimizer state over each stage's 4 GPUs (FSDP, with `pipeline_fsdp_ag_once`
  off), so in every microbatch it all-gathers weights and reduce-scatters
  gradients, and each GPU updates a quarter of its stage (37 GB estimated per
  GPU). JAX-Titan's Llama reduces once per step under the zero-bubble
  schedule.
- **With TE attention in both trainers, JAX-Titan's Llama pipeline is still
  1.20x faster than MaxText's** (1.278 s against 1.538 s, both on 2026-11-09;
  per-step records in [results/2026-11-09](results/2026-11-09)). TE speeds up
  MaxText's pipeline 1.14x (1.755 s with its own attention the same day) and
  JAX-Titan's 1.15x (1.502 s to 1.310 s on 2026-11-07), so the gap is the
  pipeline, not the kernel. MaxText's TE path passes a dense padding mask
  (`padding_causal`), for which TE compiles CK's group-mode backward kernels;
  JAX-Titan's passes a causal mask. MaxText's config check requires
  `max_segments_per_seq` with TE attention and packing (on by default); with
  synthetic batches TE takes the dense layout with one segment per sequence,
  so `max_segments_per_seq=1` changes nothing.

## Operator providers (2026-11-06 and 2026-11-07, 8x MI355X)

`--ops` routes semantic ops to ROCm TE (the 2026-11-02 nightly wheel),
JAX-AITER (the `third_party/jax-aiter` submodule, built by
`scripts/build_jax_aiter.sh`), or through JAX-Triton 0.5.0 and Triton 3.9.0
to AITER's Triton kernels (`triton`) and the inter-wave Gluon BF16 GEMM of
gfx950-gluon-tutorials (`gluon`); everything else stays native JAX. Before
any training run, `python -m jax_titan.ops.conformance` checked every op
against native JAX in bf16 and float32 on Llama 3.1 8B and FLUX.1 shapes; its
rows are in [results/2026-11-06](results/2026-11-06) and
[results/2026-11-07](results/2026-11-07) (`ops-conformance_*.jsonl`).

| Op | Provider | One GPU | vmap | Sharded | shard_map | MPMD step | Forward plus backward |
|---|---|---|---|---|---|---|---|
| attention | `te` | pass | pass | pass | pass | pass | 3.7x (Llama), 3.3x (FLUX.1) |
| attention | `aiter` | pass | no batching rule | pass | pass | pass | 2.7x (Llama), 2.2x (FLUX.1) |
| rms_norm | `aiter` | pass | wrong forward | pass | pass | pass | 0.96x |
| rms_norm | TE (not offered) | pass | wrong forward and gradient | wrong weight gradient | pass | wrong weight gradient | 0.72x |
| swiglu | `aiter` (SiLU-and-mul) | pass | pass | pass | pass | pass | 0.94x |
| linear | `te`, `aiter` (BF16) | pass | no batching rule | pass | pass | pass | 0.93-1.05x |
| linear, swiglu | `te`, recipes `fp8`, `mxfp8` (its gradient then in E5M2) | pass (FP8 error) | broken batching rule | pass | pass | pass | 0.6-1.3x |
| linear, swiglu | `aiter`'s MXFP4 GEMMs at `c290cdd`, which no recipe took (2026-12-29, below) | wrong (uncorrelated output) | | wrong | wrong | wrong | |
| rms_norm | `triton` (AITER Triton) | pass | no batching rule | pass | pass | pass | 0.68x |
| rope | `triton` (AITER Triton) | pass | no batching rule | pass | pass | pass | 0.94x |
| swiglu | `triton` (AITER SiLU-and-mul) | pass | no batching rule | pass | pass | pass | 0.96x |
| linear | `gluon` (inter-wave BF16 GEMM) | pass | no batching rule | pass | pass | pass | 0.43-0.54x |
| swiglu | `gluon` (three Gluon GEMMs) | pass | no batching rule | pass | pass | pass | 0.50x |

Providers decline what failed (vmap cases, and JAX-AITER attention in a
process with TE), so those calls fall back to native; a GEMM that a recipe of
`--quantization` covers stops the run instead
([design/quantization.md](design/quantization.md#33-a-linear-layer-the-recipe-cannot-run-on)). The FP8 and MXFP8
GEMMs are within 3.7-3.8% of BF16 per GEMM and 6.7% for SwiGLU's three.

Training with the same layouts and batches as above:

| Model | Gradients reduced | `--ops` | Step | Throughput | MFU |
|---|---|---|---|---|---|
| Llama 3.1 8B, 2 stages | per step (vmap) | native | 1.457 s | 45.0k tokens/s | 10.5% |
| Llama 3.1 8B, 2 stages | per step (vmap) | `attention=te` | 1.260 s | 52.0k tokens/s | 12.1% |
| Llama 3.1 8B, 2 stages | per step (shard_map) | native | 1.688 s | 38.8k tokens/s | 9.1% |
| Llama 3.1 8B, 2 stages | per step (shard_map) | `attention=te` | 1.491 s | 44.0k tokens/s | 10.3% |
| Llama 3.1 8B, 2 stages | per step (shard_map) | `attention=aiter` | 1.529 s | 42.9k tokens/s | 10.0% |
| Llama 3.1 8B, 2 stages | per step (shard_map) | `attention=te` + TE's `fp8` GEMMs | 1.676 s | 39.1k tokens/s | 9.1% |
| Llama 3.1 8B, 2 stages | per step (shard_map) | `attention=te` + TE's MXFP8 GEMMs, gradient in E5M2 | 1.747 s | 37.5k tokens/s | 8.7% |
| Llama 3.1 8B, 2 stages | per step (shard_map) | native, 2026-11-07 | 1.689 s | 38.8k tokens/s | 9.0% |
| Llama 3.1 8B, 2 stages | per step (shard_map) | `rms_norm=triton,rope=triton,swiglu=triton` | 1.696 s | 38.6k tokens/s | 9.0% |
| Llama 3.1 8B, 2 stages | per step (shard_map) | `linear=gluon,swiglu=gluon` | 2.372 s | 27.6k tokens/s | 6.4% |

- **TE fused attention is the biggest win:** 1.16x on Llama 3.1 8B (12.1%
  MFU), at the same memory. JAX-AITER's flash attention gets 1.10x. Loss
  curves track native.
- **`--per_device=shard_map` costs 16%:** Shardy MPMD does not split a
  backward fragment that contains a manual computation into its activation
  and weight gradients, so zero-bubble runs like 1F1B (16 split stage-1
  backward fragments with vmap, 8 with shard_map). TE attention works under
  vmap and should use it; JAX-AITER needs shard_map until its kernels have
  batching rules or Shardy splits manual computations.
- **FP8 and MXFP8 GEMMs are slower end to end** (1.68 and 1.75 s against
  1.49 s in BF16): quantizing every GEMM's inputs in forward and backward
  costs more than the faster GEMMs save at Llama 3.1 8B's sizes.
- **AITER's Triton kernels match native JAX but do not speed up training:**
  forward plus backward, RMSNorm is 0.68x, RoPE 0.94x and SiLU-and-mul 0.96x,
  since XLA already fuses these ops, and the Llama step is unchanged (1.696 s
  against 1.689 s). The SiLU-and-mul kernel reads the gate and up projections
  side by side, so `swiglu` multiplies by the stacked gate and up weights.
- **The Gluon GEMM matches hipBLASLt only on large GEMMs:** alone, 547 against
  548 TFLOPS at 4096x4096x4096, but 0.43-0.66x at Llama's per-GPU shapes
  (2048 tokens), where its fixed 256x256 tiles make at most 128 workgroups for
  256 CUs. With the transposes it needs, the Llama step is 1.40x slower. A
  smaller-tile or stream-K variant comes next.
- **Two JAX-Triton 0.5.0 limits, worked around:** it passes a kernel its
  operand buffers and then its result buffers, whatever the order of its
  pointer parameters, so AITER's RMSNorm forward, which takes its output
  second, runs through a wrapper with its outputs last; and it passes scalar
  arguments without divisibility hints, so the Gluon GEMM's direct-to-LDS
  loads did not compile until a wrapper passed its sizes as constexprs.
  Before the first fix, the RMSNorm kernel wrote out of bounds, and ROCm
  dumped all GPU memory to a 502 GB `gpucore.<pid>.gpu`; `scripts/env.sh` now
  sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`.
- **Not usable yet:** JAX-AITER's MXFP4 GEMM returns output uncorrelated with
  the BF16 product (relative error 1.4) on this stack, though its own tests,
  which check finiteness, pass; 2026-12-29, below, has the causes and the
  correction. JAX-AITER exposes no MoE kernels at its pin,
  and `flash_attn_varlen` waits for a packed-sequence data path.

## Quantized GEMMs compiled by XLA (2026-11-11, 8x MI350X)

The backend `xla`, with `--quantization=fp8`, `mxfp8` or `mxfp4`, quantizes
`linear` and the three GEMMs of `swiglu` in JAX and leaves the kernels to XLA, which runs each GEMM on
hipBLASLt or on its Triton GEMMs: per-tensor current-scaling FP8 (E4M3
operands, E5M2 gradients), and MaxText's `jax_mxfp8` and `jax_mxfp4` recipes
through `jax.nn.scaled_dot_general` (E4M3 or E2M1 data in blocks of 32 with an
E8M0 scale per block, gradients in the same format). They need no kernel
library. These runs check that the recipes are correct. They ran on 8x
MI350X with the stack of the 2026-11-05 results, whose XLA has no swizzled MX
scale layout, one run per configuration, and they are not a performance
comparison with the MI355X tables above. Rows are in
[results/2026-11-11](results/2026-11-11). They ran with the provider names of
the time, `--ops=linear=xla_<recipe>,swiglu=xla_<recipe>`, which
`--quantization=<recipe>` replaced with the same training-step programs,
compared on CPU.

How to turn a recipe on, what it needs and what it runs with is in
[quantization.md](quantization.md). The comparison with MaxText's
recipes, in throughput and in loss, is in
[quantization_vs_maxtext.md](quantization_vs_maxtext.md).

| Op | Provider | One GPU | vmap | Sharded | shard_map | MPMD step | Forward plus backward |
|---|---|---|---|---|---|---|---|
| linear, swiglu | `xla`, recipe `fp8` | pass (FP8 error) | pass | pass | pass | pass | 1.11-1.30x |
| linear, swiglu | `xla`, recipe `mxfp8` | pass (MXFP8 error) | pass | pass | pass | pass | 0.62-0.85x |
| linear, swiglu | `xla`, recipe `mxfp4` | pass (MXFP4 error) | pass | pass | pass | pass | 0.17-0.96x |

One GPU and the timings are from an MI350X at the Llama 3.1 8B shapes; vmap,
Sharded, shard_map and the MPMD step ran on 8 CPU devices at the small shapes
(`ops-conformance_xla_cpu.jsonl`). Against float32, `linear` has 3.7-3.8%
error forward and 5.9% in its gradients with FP8, 3.8% and 3.8% with MXFP8,
and 16% and 16% with MXFP4; `swiglu`, with three GEMMs, 1.6 to 1.9 times that.

Llama 3.1 8B with FSDP over 8 GPUs, 8 sequences of 2,048 tokens per GPU and
step, WikiText-103, 40 steps:

| `--quantization` | Tokens/s per GPU | vs BF16 | First step | Peak HBM per GPU | Loss at step 39 |
|---|---|---|---|---|---|
| none (BF16) | 9,786 | | 14 s | 42.6 GiB | 7.427 |
| `fp8` | 11,208 | 1.15x | 12 s | 42.2 GiB | 7.407 |
| `mxfp8` | 9,581 | 0.98x | 479 s | 44.6 GiB | 7.440 |
| `mxfp4` | 10,132 | 1.04x | 2,170 s | 42.4 GiB | 7.398 |

- **Every projection GEMM runs on quantized data**, read from XLA's optimized
  HLO: with FP8 on hipBLASLt's and Triton's FP8 GEMMs, with MXFP8 on hipBLASLt
  MX GEMMs, Triton scaled dots and BF16 GEMMs over dequantized MX data, and
  with MXFP4 on hipBLASLt MX GEMMs and Triton scaled dots. No step is
  non-finite, step-0 losses are within 0.02% of BF16, and over the last 10
  steps the loss differs from BF16 by 0.2-0.6% on average.
- **The MX recipes are slow to start on this stack:** the first step takes
  479 s with MXFP8 and 2,170 s with MXFP4, and MXFP4 compiles for 21 minutes.
  MXFP4 outlasts XLA's 600 s wait at the first collective unless
  `--xla_gpu_first_collective_call_terminate_timeout_seconds` and
  `--xla_gpu_executable_terminate_timeout` are raised (to 3600 here) and the
  trainer runs with `--step_timeout=0`.
- **`mxfp8` cannot train on CPU:** `jax.nn.scaled_dot_general` gives an
  all-zero block the E8M0 scale 2^-127, a float32 subnormal that XLA:CPU
  flushes to zero, so the block divides 0 by 0. A train step has such blocks;
  in causal attention, for example, the query gradient of the first token is
  zero. GPUs keep subnormals, and MXFP4 hides the NaN because E2M1 has none.

## MXFP4 GEMMs of JAX-AITER (2026-12-29, 4x MI355X)

`--quantization=mxfp4 --ops=linear=aiter,swiglu=aiter` runs `linear` and the three GEMMs of
`swiglu` on JAX-AITER's MXFP4 GEMMs, AITER's ASM kernels, at JAX-AITER `725a9ba9` (2026-12-04),
on JAX 0.12.2. Three things made the output of the earlier version wrong (2026-11-06, above):

- **A weight shuffled twice.** By default JAX-AITER casts a weight to the kernel's shuffled
  layout, and shuffles it again before a GEMM that is not partitioned: on one GPU the output's
  relative error was 1.44, and 0.16 when sharded. The backend sets `JA_FP4_PACK_GATEUP_AG=0`,
  which shuffles it once.
- **A Hadamard transform of the gradient alone.** By default JAX-AITER multiplies each block of 16
  values of the gradient by a Hadamard matrix before it rounds them, but not the operand that the
  gradient multiplies, so the two transforms do not cancel: both gradients had relative errors of
  1.4. The backend sets `JA_FP4_HADAMARD_PASSES=none`, as the recipe has no such transform.
- **A race in the MXFP4 cast,** whose column-wise loads from shared memory were interleaved with
  the exchanges of its row-wise reduction, fixed in JAX-AITER on 2026-12-04. Before it, with both
  settings, the gradients had relative errors of 0.33 and 0.47, and differed from run to run.

`python -m jax_titan.ops.conformance --providers=aiter --recipe=mxfp4` at Llama 3.1 8B's sizes
(rows in [results/2026-12-29](results/2026-12-29)), with the relative error of the output and the
gradients against float32:

| Op | One GPU | vmap | Sharded | FSDP, the weight split in K or in N | shard_map | Forward plus backward on one GPU, against BF16 |
|---|---|---|---|---|---|---|
| linear, `attn.q` sizes | pass (0.16) | no batching rule | pass | pass | pass | 1.04-1.17x |
| linear, `attn.k` sizes | pass (0.16) | no batching rule | pass | pass | pass | 0.47-0.55x |
| swiglu | pass (0.29) | no batching rule | pass | pass | pass | 1.40-1.43x |

These are the errors of `xla`'s MXFP4 (0.16 and 0.30), whose GEMMs on the same GPU run at
0.68-0.76x, 0.07x and 0.78-0.79x the speed of BF16's.

Training Llama 3.1 8B on synthetic data, 16 sequences of 2,048 tokens per step on 4 GPUs:

| Layout | `--quantization` | Step | Throughput | Gradient norm at step 0 |
|---|---|---|---|---|
| `--data_parallel=4` | none (BF16) | 883 ms | 37.1k tokens/s | 24.24 |
| `--data_parallel=4` | `mxfp4` on `aiter` | 1,272 ms | 25.7k tokens/s | 23.97 |
| FSDP | none (BF16) | 889 ms | 36.9k tokens/s | 24.24 |

- **Slower than BF16 in training:** with data parallelism the step takes 1.44x as long, though the
  MLP's GEMMs alone are 1.4x faster. The time is not profiled yet; the casts of every operand in
  forward and backward, and the key and value projections, which take twice as long, are where to
  look first.
- **With FSDP the step did not compile** on that day, and the trainer refused the pair:
  [the next section](#mxfp4-gemms-of-jax-aiter-with-fsdp-2026-12-30-8x-mi350x) has the cause and
  the runs with FSDP.
- **Dimensions of multiples of 256.** The kernels return NaN or garbage where they sum over a
  dimension that is not one: the inputs in the forward GEMM, the outputs in the gradient of the
  input, and the tokens in that of the weight. The backend declines such a GEMM, so a run with one
  stops while its step is traced.
- **Not checked:** tensor and pipeline parallelism, and models other than Llama.

## MXFP4 GEMMs of JAX-AITER with FSDP (2026-12-30, 8x MI350X)

With FSDP the step of `--quantization=mxfp4 --ops=linear=aiter,swiglu=aiter` did not compile:
`DuplicateSpecError ... P('data', 'data')` from JAX-AITER's `_fp4_wgrad_partition`, in `swiglu`'s
third GEMM. It compiles now, and FSDP computes the step that data parallelism computes.

- **The cause.** JAX-AITER partitions the gradient of a weight for an input that is split along
  its tokens alone. A model keeps its activations in the batch's tensor placement at stage
  boundaries, and the input of `swiglu`'s third GEMM is inside the op: FSDP splits `w_down` along
  the MLP's hidden dimension, Shardy split that input along it too, and JAX-AITER then named the
  data axis for two dimensions of one array.
- **The fix is in JAX-Titan.** The `aiter` backend keeps the input of each MXFP4 GEMM in the
  batch's tensor placement, which a layout gives the ops while it traces a stage
  (`registry.in_batch_placement`). JAX-AITER is unchanged. Correcting its partitioning for the
  split input instead was tried on 2026-12-29: the step compiled, and its gradient norm at step 0
  was 8% above BF16's.
- **`ops.conformance` shows the failure now.** Its two FSDP modes returned each gradient where
  Shardy put it; a training step takes it in the tensor placement of its weight. The modes run so
  now, with the batch's tensor placement set: `swiglu` with its weights split in K fails there
  without the fix, with the trainer's error, and passes with it. On 4 MI350X every mode but `vmap`
  passes, with the errors of the table above (rows in [results/2026-12-30](results/2026-12-30)).

Llama 3.1 8B on WikiText-103, 32 sequences of 2,048 tokens a step on 8 GPUs, 300 steps of AdamW
at the trainer's defaults, validation every 50 steps on 4 batches. BF16 and `mxfp4` on `xla` ran
once in each layout, and `mxfp4` on `aiter` four times in each, since two of its runs are not the
same (below), and twice with the key and value projections left in BF16
(`--quantization_exclude=attn.k,attn.v`). Tokens/s per GPU is the median over steps 5 to 299, and
over the runs of a row:

| Layout | `--quantization` | Runs | Tokens/s per GPU | Against BF16 | Peak HBM per GPU | Validation loss after 300 steps |
|---|---|---|---|---|---|---|
| `--data_parallel=8` | none (BF16) | 1 | 8,444 |  | 127.6 GiB | 5.5761 |
| `--data_parallel=8` | `mxfp4` on `xla` | 1 | 6,340 | 0.75x | 141.4 GiB | 5.4981 |
| `--data_parallel=8` | `mxfp4` on `aiter` | 4 | 5,922 | 0.70x | 141.4 GiB | 5.6504 to 5.7977, mean 5.7116 |
| `--data_parallel=8` | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 2 | 5,964 | 0.71x | 142.7 GiB | 5.5934 to 5.5946, mean 5.5940 |
| FSDP | none (BF16) | 1 | 8,772 |  | 26.5 GiB | 5.5780 |
| FSDP | `mxfp4` on `xla` | 1 | 7,580 | 0.86x | 29.2 GiB | 5.5137 |
| FSDP | `mxfp4` on `aiter` | 4 | 6,326 | 0.72x | 29.3 GiB | 5.4814 to 5.6789, mean 5.5546 |
| FSDP | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 2 | 6,376 | 0.73x | 29.4 GiB | 5.6163 to 5.6180, mean 5.6171 |

Training loss, the mean over each 50 steps:

| Layout | `--quantization` | Run | 0-49 | 50-99 | 100-149 | 150-199 | 200-249 | 250-299 |
|---|---|---|---|---|---|---|---|---|
| `--data_parallel=8` | none (BF16) | 1 | 9.7358 | 7.0722 | 6.4479 | 6.0846 | 5.8154 | 5.6707 |
| `--data_parallel=8` | `mxfp4` on `xla` | 1 | 9.4371 | 6.9455 | 6.3328 | 5.9762 | 5.7285 | 5.5929 |
| `--data_parallel=8` | `mxfp4` on `aiter` | 1 | 9.5405 | 7.0825 | 6.5415 | 6.1214 | 5.8671 | 5.7400 |
| `--data_parallel=8` | `mxfp4` on `aiter` | 2 | 9.3447 | 7.0863 | 6.5126 | 6.1688 | 5.9419 | 5.8181 |
| `--data_parallel=8` | `mxfp4` on `aiter` | 3 | 9.4185 | 7.1520 | 6.5871 | 6.2517 | 6.0122 | 5.8843 |
| `--data_parallel=8` | `mxfp4` on `aiter` | 4 | 9.3014 | 7.1143 | 6.5022 | 6.1461 | 5.9016 | 5.7639 |
| `--data_parallel=8` | `mxfp4` on `aiter` | mean of 4 | 9.4013 | 7.1088 | 6.5358 | 6.1720 | 5.9307 | 5.8016 |
| `--data_parallel=8` | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 1 | 9.5485 | 7.0653 | 6.4362 | 6.0755 | 5.8256 | 5.6930 |
| `--data_parallel=8` | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 2 | 9.5485 | 7.0653 | 6.4369 | 6.0784 | 5.8280 | 5.6945 |
| `--data_parallel=8` | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | mean of 2 | 9.5485 | 7.0653 | 6.4366 | 6.0769 | 5.8268 | 5.6937 |
| FSDP | none (BF16) | 1 | 9.7435 | 7.0860 | 6.4652 | 6.0784 | 5.8117 | 5.6733 |
| FSDP | `mxfp4` on `xla` | 1 | 9.2180 | 6.9435 | 6.3687 | 6.0086 | 5.7518 | 5.6115 |
| FSDP | `mxfp4` on `aiter` | 1 | 10.3317 | 7.0862 | 6.3870 | 5.9946 | 5.7265 | 5.5782 |
| FSDP | `mxfp4` on `aiter` | 2 | 9.8676 | 7.0191 | 6.3691 | 6.0272 | 5.7903 | 5.6642 |
| FSDP | `mxfp4` on `aiter` | 3 | 10.0223 | 6.9033 | 6.3912 | 6.1011 | 5.8801 | 5.7638 |
| FSDP | `mxfp4` on `aiter` | 4 | 9.4765 | 6.9432 | 6.3334 | 5.9730 | 5.7261 | 5.5886 |
| FSDP | `mxfp4` on `aiter` | mean of 4 | 9.9245 | 6.9879 | 6.3702 | 6.0240 | 5.7807 | 5.6487 |
| FSDP | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 1 | 9.3945 | 7.0517 | 6.4533 | 6.0982 | 5.8504 | 5.7154 |
| FSDP | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 2 | 9.3942 | 7.0849 | 6.4763 | 6.1107 | 5.8557 | 5.7173 |
| FSDP | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | mean of 2 | 9.3943 | 7.0683 | 6.4648 | 6.1044 | 5.8531 | 5.7164 |

Validation loss after each 50 steps:

| Layout | `--quantization` | Run | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|---|
| `--data_parallel=8` | none (BF16) | 1 | 7.4517 | 6.6591 | 6.2156 | 5.9088 | 5.7063 | 5.5761 |
| `--data_parallel=8` | `mxfp4` on `xla` | 1 | 7.3611 | 6.5569 | 6.0905 | 5.8167 | 5.6123 | 5.4981 |
| `--data_parallel=8` | `mxfp4` on `aiter` | 1 | 7.3935 | 6.8044 | 6.2435 | 5.9576 | 5.7567 | 5.6504 |
| `--data_parallel=8` | `mxfp4` on `aiter` | 2 | 7.4555 | 6.6963 | 6.2767 | 6.0182 | 5.8411 | 5.7289 |
| `--data_parallel=8` | `mxfp4` on `aiter` | 3 | 7.5142 | 6.7468 | 6.3747 | 6.0994 | 5.9055 | 5.7977 |
| `--data_parallel=8` | `mxfp4` on `aiter` | 4 | 7.4475 | 6.6898 | 6.2530 | 5.9921 | 5.7908 | 5.6692 |
| `--data_parallel=8` | `mxfp4` on `aiter` | mean of 4 | 7.4527 | 6.7343 | 6.2870 | 6.0168 | 5.8235 | 5.7116 |
| `--data_parallel=8` | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 1 | 7.4847 | 6.6717 | 6.1829 | 5.9144 | 5.7115 | 5.5946 |
| `--data_parallel=8` | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 2 | 7.4847 | 6.6717 | 6.1826 | 5.9203 | 5.7142 | 5.5934 |
| `--data_parallel=8` | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | mean of 2 | 7.4847 | 6.6717 | 6.1828 | 5.9173 | 5.7128 | 5.5940 |
| FSDP | none (BF16) | 1 | 7.4366 | 6.7032 | 6.1999 | 5.9092 | 5.7019 | 5.5780 |
| FSDP | `mxfp4` on `xla` | 1 | 7.3498 | 6.6121 | 6.1238 | 5.8448 | 5.6319 | 5.5137 |
| FSDP | `mxfp4` on `aiter` | 1 | 7.4600 | 6.6980 | 6.1146 | 5.8309 | 5.6103 | 5.4814 |
| FSDP | `mxfp4` on `aiter` | 2 | 7.4557 | 6.5686 | 6.1365 | 5.8734 | 5.6855 | 5.5713 |
| FSDP | `mxfp4` on `aiter` | 3 | 7.2486 | 6.6024 | 6.2067 | 5.9615 | 5.7829 | 5.6789 |
| FSDP | `mxfp4` on `aiter` | 4 | 7.3560 | 6.5803 | 6.0678 | 5.8100 | 5.6107 | 5.4869 |
| FSDP | `mxfp4` on `aiter` | mean of 4 | 7.3801 | 6.6123 | 6.1314 | 5.8689 | 5.6724 | 5.5546 |
| FSDP | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 1 | 7.4474 | 6.6424 | 6.2035 | 5.9422 | 5.7325 | 5.6163 |
| FSDP | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | 2 | 7.4452 | 6.6788 | 6.2125 | 5.9491 | 5.7400 | 5.6180 |
| FSDP | `mxfp4` on `aiter`, `attn.k` and `attn.v` in BF16 | mean of 2 | 7.4463 | 6.6606 | 6.2080 | 5.9456 | 5.7363 | 5.6171 |

- **FSDP computes the step of data parallelism.** Steps 0 and 1, both at the initial weights, have
  the same loss and gradient norm in all eight runs of `mxfp4` on `aiter`, to every digit the
  trainer prints (12.5964 and 20.401, then 12.5854 and 20.554). At weights that training has
  moved, those of 8 layers of the model after 150 steps, restored into each layout, a step on two
  batches has losses of 5.936642 and 6.159062 in both layouts, and gradient norms of 0.791859 and
  0.992839 with data parallelism against 0.791860 and 0.992839 with FSDP.
- **Then every run takes its own course,** from step 2 on, and most of all in the loss spikes of
  the warm-up (steps 4 to 12), which BF16 has too. After 300 steps the validation loss is 5.65 to
  5.80 in the four runs with data parallelism and 5.48 to 5.68 in the four with FSDP: 0.16 lower
  on average, with one run of FSDP above two of data parallelism. BF16 ends at 5.58 in both
  layouts, and `mxfp4` on `xla` at 5.50 and 5.51.
- **The spread comes from one GEMM, and not from the layouts.** With the key and value
  projections left in BF16, two runs of one layout have the same losses for their first 12 steps
  with FSDP and their first 113 with data parallelism, and end within 0.002 of each other in
  validation loss; the two layouts end within 0.02, data parallelism lower. Since a step is also
  the same in the two layouts, the difference between their runs above lies in the spread of
  those runs, up to 0.20 within a layout, which the MXFP4 GEMM of these two projections brings.
- **Two runs are not the same bit for bit,** where two runs of BF16 are. JAX-AITER's GEMM at the
  sizes of the key and value projections (4096 to 1024) returns slightly different values in
  identical calls, and its GEMMs at the other sizes return the same bits. The gradient of its
  weight differs in a third of its elements, mostly by one or two BF16 spacings, with every input
  tried, of 1 to 8 sequences: by 0.3% of its root mean square between two calls, with no bias,
  and by no more in any of 1,000 calls. Its output differs as much with 1 or 2 sequences, and is
  the same with 4 or 8. The GEMM is as accurate as the others at each of these sizes, with the
  recipe's error of 16% against float32. So in the runs above, with 4 sequences on a device, a
  step's loss is the same in every run and two gradients of each layer are not, and the runs part
  once the weights move. Rounding to 4 bits makes such a difference another draw of the rounding
  noise within a few GEMMs: with 2 sequences on a device, on 2 layers of Llama 3.1 8B's widths on
  4 GPUs, the gradients of the quantized weights differ between two runs of one step by 42% to
  48% of their norm, weight by weight, with FSDP, with data parallelism, and between the two,
  while the norms agree to 3 digits or more. The rounding noise itself is the recipe's: against
  the BF16 gradient, that of `aiter` is 82% to 85% of its norm away, and that of `xla` 85% to 88%.
- **Slower than BF16 in both layouts:** 0.70x with data parallelism and 0.72x with FSDP. The four
  runs of a layout are within 0.1% of each other in speed.
- **`mxfp4` on `xla`, the same recipe on XLA's own GEMMs,** runs at 0.75x of BF16 with data
  parallelism and at 0.86x with FSDP, faster than `aiter` in both layouts once its first step is
  over: that step took 40 minutes in each layout, with the flags that
  [the section on `xla`](#quantized-gemms-compiled-by-xla-2026-11-11-8x-mi350x) names. Its
  validation loss after 300 steps is below that of every run of `aiter` with data parallelism,
  and at the lower end of `aiter`'s runs with FSDP.
- **FSDP holds a fifth of the memory:** 29.3 GiB per GPU against 141.4 GiB with data parallelism.
- **With FSDP, each device's share of a weight must be a multiple of 256** in the weight's first
  dimension, along which FSDP splits it: JAX-AITER casts each share for the GEMM of the input's
  gradient and pads its scales to 256 rows. The shares of Llama 3.1 8B are multiples on 4 GPUs
  and on 8 (512 and 1,792 there). A Llama of width 512 on 4 GPUs, with shares of 128, fails while
  its step compiles (`Mismatch in result shapes`), and so does one of width 1,536; one of width
  1,024 runs. JAX-AITER has another way to compute that gradient, `JA_FP4_DGRAD_PARTITION=gather`
  in the environment, which gathers the BF16 weight where the default gathers the packed one, and
  has no such requirement: with it the Llama of width 512 runs with FSDP and takes the first step
  of data parallelism (loss 7.0119 against 7.0101, gradient norm 3.028 against 3.026), and
  Llama 3.1 8B with FSDP on 8 GPUs runs at 6,354 tokens/s per GPU, in 29.3 GiB, to a validation
  loss of 5.6235. JAX-Titan leaves JAX-AITER's default.
- **Not checked:** tensor and pipeline parallelism, and models other than Llama.
