# Quantization

How to train with quantized GEMMs: turning a recipe on, which linear layers take it, what it runs
with, and what it needs. The design is in [design/quantization.md](design/quantization.md).

## Turning it on

`--quantization` names the recipe of the run, and `--ops` the backend that runs it, `xla` when it
names none. `fp8` casts the activations and the weights to E4M3 and the gradients to E5M2, with one
scale for a whole tensor, taken from the tensor itself; `fp8_delayed` takes each scale instead from
the tensor's largest values in the last 1,024 steps, which every GEMM keeps as its state, as
Transformer Engine's delayed scaling does; `mxfp8` and `mxfp4` cast all three to E4M3 or to E2M1, in
blocks of 32 values, each with a power-of-two scale.

```bash
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=llama3.1-8b --quantization=fp8
```

`--ops=linear=te,swiglu=te` runs the recipe on Transformer Engine instead; `fp8` there also
needs `--data_parallel`, since it is refused with FSDP, the layout of a run without a parallelism
flag. The trainer prints under `ops:` each linear layer by name, with the backend and the recipe
it ran on:

```
ops:
  rms_norm -> native (XLA)
  linear attn.q -> xla fp8 (XLA FP8 current-scaling GEMM (hipBLASLt or Triton))
  linear attn.k -> xla fp8 (XLA FP8 current-scaling GEMM (hipBLASLt or Triton))
  linear attn.v -> xla fp8 (XLA FP8 current-scaling GEMM (hipBLASLt or Triton))
  rope -> native (XLA)
  attention -> native (XLA)
  linear attn.o -> xla fp8 (XLA FP8 current-scaling GEMM (hipBLASLt or Triton))
  swiglu mlp -> xla fp8 (XLA FP8 current-scaling GEMM (hipBLASLt or Triton))
```

The recipe applies in the training step and in the evaluation step, not in generation.
Parameters, optimizer state and checkpoints are those of a run without a recipe, but for the state
of `fp8_delayed`, which its checkpoints hold too, and a run can resume with another recipe either
way. A run of `fp8_delayed` that resumes from a checkpoint without that state, or with other linear
layers in its region, starts the state new.

## What is quantized

The recipe applies to the linear layers of the region: the model's default region, plus what
`--quantization_include` names, minus what `--quantization_exclude` names. In each of them the
GEMM of the forward pass and the two of the backward pass are quantized. Everything else computes
in BF16.

| Model | Default region | Other linear layers, in BF16 unless included | No recipe reaches |
|---|---|---|---|
| Llama | `attn` (`attn.q`, `attn.k`, `attn.v`, `attn.o`), `mlp` | | the output head, an `einsum` |
| FLUX.1 | `attn`, `mlp`, `out` | `mod`, `embed`, `final` | |
| Ideogram 4 | `attn`, `mlp` | `mod`, `embed`, `final` | |
| Command A+ | `attn`, `mlp` (the shared expert) | `router`, `lm_head`, `vision`, `projector` | the routed experts, `einsum`s |

An entry of either flag is a name (`attn.o`), a prefix of names (`attn`, every name that begins
with `attn.`), a stage (`stage0`) or a name in one stage (`stage0.attn.o`); entries are separated
by commas. For Llama:

```
--quantization=mxfp8                                    the default region
--quantization=mxfp8 --quantization_exclude=attn.o      the output projection of attention stays BF16
--quantization=mxfp8 --quantization_exclude=mlp         the projections of attention alone
--quantization=mxfp4 --num_stages=3 --stage_layers=2,22,8 --quantization_exclude=stage0,stage2
                                                        the first 2 and the last 8 decoder layers stay BF16
```

Either flag without `--quantization` is refused, and so is an entry for a stage that the run does
not have. A name that no linear layer carries stops the run once the model is traced, with the
names the model has, and so does a region without a linear layer.

## Support matrix

### Models

| Model | Takes a recipe |
|---|---|
| Llama | yes |
| FLUX.1, Ideogram 4, Command A+ | not verified on GPUs: each names its linear layers and has a default region, but none has trained with a recipe on a GPU |
| An adapter model | no: its linear layers are in the code of its own repository, and `--quantization` with one is refused |

`fp8_delayed` takes Llama alone: with another model it is refused.

### Parallel strategies and backends

Each recipe on each backend, in the parallel strategies that Llama has trained with on GPUs:

| Strategy | `fp8` on `xla` | `fp8_delayed` on `xla` | `mxfp8` on `xla` | `mxfp4` on `xla` | `fp8` on `te` | `fp8_delayed` on `te` | `mxfp8` on `te` | `mxfp4` on `aiter` |
|---|---|---|---|---|---|---|---|---|
| DP (`--data_parallel`) | yes | yes | yes | yes | yes | yes | yes | yes |
| FSDP (no flag) | yes | yes | yes | yes | no | yes | yes | yes |
| TP + DP (`--tensor_parallel` with `--data_parallel`) | yes | yes | yes | yes | yes | yes | yes | not run |
| PP + DP (`--pipeline_parallel` with `--data_parallel`) | yes | no | yes | yes | yes, with `--per_device=shard_map` | no | yes, with `--per_device=shard_map` | not run |

`te` has no `mxfp4`: with it, the run stops while the step is traced. `aiter` (JAX-AITER) has
`mxfp4` alone. Its GEMMs need dimensions that are multiples of 256, and sequences of a multiple
of 256 tokens; with FSDP, each device's share of a weight must be a multiple of 256 as well
([below](#requirements-and-pitfalls)). On Llama 3.1 8B its training steps are slower than BF16's
([pipelines.md](pipelines.md#mxfp4-gemms-of-jax-aiter-2026-12-29-4x-mi355x)).

## Requirements and pitfalls

- **The MX recipes need gfx950,** the MI350 series, to run their GEMMs on MX data on `xla`: on
  older GPUs XLA offers no hipBLASLt MX GEMM.
- **XLA's Triton GEMMs must be on for the MX GEMMs.** With `--xla_gpu_enable_triton_gemm=false`
  XLA dequantizes each scaled dot and runs a BF16 GEMM before its autotuner sees it, so the run has
  the error of the recipe and none of its kernels. `$JAX_TITAN_ROCM_XLA_FLAGS` turns them on, and
  `pytest --gpus` turns them off unless `XLA_FLAGS` is set, so the GPU tests check the numbers of a
  recipe and not its kernels. `observability.gemms` lists which GEMMs of a compiled step ran on
  quantized data ([metrics.md](metrics.md#gemms-in-the-compiled-program)).
- **The first step of an MX recipe on `xla` is slow.** Run the trainer with `--step_timeout=0`,
  and set `--xla_gpu_executable_terminate_timeout` and
  `--xla_gpu_first_collective_call_terminate_timeout_seconds` in `XLA_FLAGS` above the first step's
  duration, for example to 7200. `te` needs none of this.
- **The MX recipes need sizes that are multiples of 32:** the rows of a linear layer's input and
  both dimensions of its weight, since each is the contracted dimension of one of the three GEMMs.
  A linear layer of other sizes stops the run while the step is traced, with an error that names
  it, and `--quantization_exclude` with that name leaves it in BF16.
- **`mxfp8` does not train on CPU:** an all-zero block gets the scale 2^-127, which XLA's CPU
  backend flushes to zero, so the block divides 0 by 0.
- **`te` in a pipeline of Llama needs `--per_device=shard_map`.** Llama reduces its gradients once
  per step, by default under `jax.vmap`, for which TE has no batching rule.
- **`fp8` on `te` is refused with FSDP,** since TE decodes the gathered shards of a weight with the
  scale of one device ([design/quantization.md](design/quantization.md#41-spmd-dp-fsdp-and-tp)).
  Use `--data_parallel`, or `xla`.
- **A recipe takes `--dtype=bfloat16`,** the default, and is refused with another.
- **`fp8_delayed` is refused with a pipeline,** since a stage of a pipeline runs once per
  microbatch and the state is written once per step.
- **The first step of `fp8_delayed` casts with scales of 1,** as in Transformer Engine and MaxText,
  and so does the first step after a resume that starts the state new: small values become zero in
  that step.
- **`mxfp4` on `aiter` with FSDP needs each device's share of a weight to be a multiple of 256**
  in the weight's first dimension, along which FSDP splits it. Llama 3.1 8B meets this on 4 and
  on 8 GPUs. A model that does not fails while its step compiles, with JAX-AITER's
  `Mismatch in result shapes`: use `--data_parallel` for it.
- **Two runs of `mxfp4` on `aiter` are not the same bit for bit.** One of JAX-AITER's GEMMs
  returns slightly different values in two identical calls, and rounding to 4 bits makes that
  another draw of the rounding noise within a few GEMMs. Two runs of one step agree in loss and in
  gradient norm, and not gradient by gradient; neither do FSDP and data parallelism. Compare such
  runs by their loss curves, over several runs of each. The GEMM is that of Llama's key and value
  projections: with `--quantization_exclude=attn.k,attn.v`, two runs of Llama 3.1 8B have the
  same validation loss after 300 steps, within 0.002
  ([pipelines.md](pipelines.md#mxfp4-gemms-of-jax-aiter-with-fsdp-2026-12-30-8x-mi350x)).
