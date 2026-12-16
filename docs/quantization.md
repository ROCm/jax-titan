# Quantization

How to train with quantized GEMMs: turning a recipe on, which linear layers take it, what it runs
with, and what it needs. The design is in [design/quantization.md](design/quantization.md).

## Turning it on

`--quantization` names the recipe of the run, and `--ops` the backend that runs it, `xla` when it
names none. `fp8` casts the activations and the weights to E4M3 and the gradients to E5M2, with one
scale for a whole tensor; `mxfp8` and `mxfp4` cast all three to E4M3 or to E2M1, in blocks of 32
values, each with a power-of-two scale.

```bash
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=llama3.1-8b --quantization=fp8
```

`--ops=linear=te,swiglu=te` runs the recipe on Transformer Engine instead. The trainer prints
under `ops:` each linear layer by name, with the backend and the recipe it ran on:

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

The recipe applies in the training step and in the evaluation step, not in generation. Nothing
quantized is kept: parameters, optimizer state and checkpoints are those of a run without a
recipe, so a run can resume with another recipe.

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

### Backends

| Backend | `--ops` | `fp8` | `mxfp8` | `mxfp4` |
|---|---|---|---|---|
| XLA, which runs each GEMM on hipBLASLt or on its own Triton GEMMs | `xla`, the default | yes | yes | yes |
| Transformer Engine | `linear=te,swiglu=te` | yes, but not with FSDP | yes | no |

`--quantization=mxfp4` with `te` stops the run while the step is traced. JAX-AITER's MXFP4 GEMM
gives wrong output, so no recipe takes it.

### Models

Llama is the one model that has trained with a recipe on GPUs, in the layouts below. FLUX.1,
Ideogram 4 and Command A+ name each linear layer and have a default region, but none has trained
with a recipe on a GPU. An adapter model takes no recipe, since its linear layers are in the code
of its own repository, and `--quantization` with one is refused.

### Llama 3.1 8B on 4 MI350X (2026-12-16)

Llama 3.1 8B in four layouts, in BF16 and with each recipe on each backend, on the stack of the
2026-11-11 runs in [pipelines.md](pipelines.md#quantized-gemms-compiled-by-xla-2026-11-11-8x-mi350x)
and with ROCm TE 2.21.0.dev0+b321f313e. The layouts are DP 4 (`--data_parallel=4`), FSDP 4 (no
flag), TP 2 + DP 2 (`--tensor_parallel=2 --data_parallel=2`) and PP 2 + DP 2
(`--pipeline_parallel=2 --data_parallel=2`, with `--per_device=shard_map` on `te`). Each run takes
40 steps of 32 sequences of 2,048 tokens, in 8 microbatches of 4. One run each.

Tokens/s per GPU, the median of steps 8 to 27, and against BF16 in the same layout:

| Layout | BF16 | `fp8` on `xla` | `mxfp8` on `xla` | `mxfp4` on `xla` | `fp8` on `te` | `mxfp8` on `te` |
|---|---|---|---|---|---|---|
| DP 4 | 9,022 | 10,260 (1.14x) | 8,579 (0.95x) | 8,376 (0.93x) | 10,358 (1.15x) | 10,084 (1.12x) |
| FSDP 4 | 9,021 | 10,613 (1.18x) | 9,164 (1.02x) | 9,647 (1.07x) | refused | not given (shared GPU) |
| TP 2 + DP 2 | 6,118 | 5,761 (0.94x) | 5,491 (0.90x) | 5,788 (0.95x) | 6,835 (1.12x) | 6,646 (1.09x) |
| PP 2 + DP 2 | 5,682 | 5,665 (1.00x) | 5,348 (0.94x) | 3,937 (0.69x) | 5,300 (0.93x) | 5,369 (0.94x) |

Loss at step 39:

| Layout | BF16 | `fp8` on `xla` | `mxfp8` on `xla` | `mxfp4` on `xla` | `fp8` on `te` | `mxfp8` on `te` |
|---|---|---|---|---|---|---|
| DP 4 | 7.479 | 7.479 | 7.510 | 7.491 | 7.484 | 7.466 |
| FSDP 4 | 7.464 | 7.486 | 7.501 | 7.466 | refused | 7.449 |
| TP 2 + DP 2 | 7.486 | 7.472 | 7.481 | 7.462 | 7.476 | 7.487 |
| PP 2 + DP 2 | 7.486 | 7.488 | 7.460 | 7.475 | 7.487 | 7.461 |

- **Every layout trains with every recipe on both backends, but `fp8` on `te` with FSDP,** which
  the trainer refuses at the start. No step is non-finite, and at step 39 every loss is within
  0.5% of BF16 in the same layout. The four BF16 runs compute the same steps and end within 0.3% of
  each other.
- **The throughput of `mxfp8` on `te` with FSDP 4 is not given,** since another job ran on one of
  its GPUs during the whole run.
- **Over 500 steps,** and against the same recipes in MaxText, the loss of each recipe is in
  [quantization_vs_maxtext.md](quantization_vs_maxtext.md).

## Requirements and pitfalls

- **The MX recipes need gfx950,** the MI350 series, to run their GEMMs on MX data on `xla`: on
  older GPUs XLA offers no hipBLASLt MX GEMM.
- **XLA's Triton GEMMs must be on for the MX GEMMs.** With `--xla_gpu_enable_triton_gemm=false`
  XLA dequantizes each scaled dot and runs a BF16 GEMM before its autotuner sees it, so the run has
  the error of the recipe and none of its kernels. `$JAX_TITAN_ROCM_XLA_FLAGS` turns them on, and
  `pytest --gpus` turns them off unless `XLA_FLAGS` is set, so the GPU tests check the numbers of a
  recipe and not its kernels. `observability.gemms` lists which GEMMs of a compiled step ran on
  quantized data ([metrics.md](metrics.md#gemms-in-the-compiled-program)).
- **The first step of an MX recipe on `xla` is slow.** On 4 GPUs `mxfp8` compiles for 5 to 6
  minutes and takes 3 to 6 more for its first step, `mxfp4` 19 to 23 and 17 to 20. Run the trainer
  with `--step_timeout=0`, and set `--xla_gpu_executable_terminate_timeout` and
  `--xla_gpu_first_collective_call_terminate_timeout_seconds` in `XLA_FLAGS` above the first step's
  duration; the runs above set 7200. On `te`, `mxfp8` starts as fast as BF16.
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
