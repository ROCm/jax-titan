# GEMM backends beyond hipBLASLt

XLA sends almost every GEMM of a JAX program on ROCm to hipBLASLt. This page
shows how to time the same GEMMs on other backends, what it takes to put a
faster one into a model, and what each choice commits you to. It is a
reference for teams that own their training code; tuning hipBLASLt's own
selection, which needs no code change, is in [gemm_tuning.md](gemm_tuning.md).

## Backends and what adopting each costs

| Tier | Backend | How a JAX program reaches it | What it costs to adopt |
|---|---|---|---|
| Configuration | hipBLASLt, tuned selection | `HIPBLASLT_TUNING_OVERRIDE_FILE` at autotune level 0 ([gemm_tuning.md](gemm_tuning.md)) | A file per hipBLASLt build; no code |
| Configuration | XLA's Triton GEMMs | `--xla_gpu_enable_triton_gemm=true` with autotuning | Compile time; picks can change between compiles |
| Vendor library | JAX-AITER BF16 ASM GEMM | `jax_aiter.gemm.gemm`, an FFI call with autodiff and sharding rules | A JAX-AITER build per ROCm and GPU; K a multiple of 64 |
| Vendor library | Transformer Engine GEMM | `ops` provider `te` (`linear`) | TE wheels per ROCm; hipBLASLt underneath |
| Own kernel | Triton (AITER's BF16 GEMM) | jax-triton `triton_call`, `ops` provider `triton` (`linear`) | Triton and jax-triton versions; sharding and autodiff rules you write |
| Own kernel | Gluon | jax-triton, `ops` provider `gluon` (gfx950 only) | As Triton, plus layouts written per architecture |
| Own kernel and collective | Gluon with MORI CCO | `ops` provider `mori_gluon`: the FSDP gate-weight gradient of Llama 3.1 8B, GEMM and reduce-scatter in one operator ([below](#mori_gluon-fsdp-weight-gradient)) | One node of 8 gfx950 GPUs; MORI and the gfx950 tutorial Triton built from pinned sources; a symmetric arena per GPU; one shape |
| Own kernel | FlyDSL | Exported ahead of time to a C object, called through XLA's FFI, `ops` provider `flydsl` | A build step per shape set; your FFI handler; sharding and autodiff rules |

Own kernels pay off only when they beat the library on the shapes that
dominate the step, by more than the layout copies they add, in the step and
not just alone.

## Comparing backends on your GEMMs

1. List the GEMMs of a step and rank them by time: `observability/gemms.py`
   on an HLO dump, with `--times` from a trace ([gemm_tuning.md](gemm_tuning.md)).
2. Capture them as hipBLASLt problems (`tuning/hipblaslt.py capture`) or write
   a spec list of row-major GEMMs.
3. Time them on every backend:

```bash
source scripts/env.sh
python -m jax_titan.ops.providers.flydsl build OUT/flydsl --shapes 14336x4096,4096x14336
OVERRIDE=tuning.txt JAX_TITAN_FLYDSL_LIB=OUT/flydsl/libjax_titan_flydsl.so \
  JAX_AITER_ROOT=third_party/jax-aiter \
  scripts/compare_gemm_backends.sh problems.json OUT/backends
```

`observability/gemm_bench.py` runs each backend in its own process, so XLA
flags apply per backend, times pipelined calls over inputs larger than the
caches, and checks every result against an f32 GEMM. A GEMM stored with an
operand transposed (an activation or weight gradient) runs in that layout:
backends that need another layout pay for the transposes in the timed program
and say how many (`nT` in the table). `flydsl_kernel` converts the inputs
before timing, for the kernel alone.

## Putting a kernel into a model

JAX-Titan's operator providers show the three integration patterns; each
backs `ops.linear`, which models call instead of `x @ w`:

- **jax-triton** ([ops/providers/triton.py](../jax_titan/ops/providers/triton.py)):
  `triton_call` passes scalars without divisibility hints, so a kernel that
  takes strides as arguments cannot prove its loads contiguous. A thin
  `@triton.jit` wrapper with constexpr sizes and strides calls the library
  kernel instead ([_triton_gemm.py](../jax_titan/ops/providers/_triton_gemm.py)),
  which also lets the backward GEMMs read the forward's operands in place.
- **XLA FFI with an ahead-of-time kernel**
  ([ops/providers/flydsl.py](../jax_titan/ops/providers/flydsl.py)):
  FlyDSL's `export_to_c` writes a C object and header per specialization;
  a generated handler binds XLA's buffers and stream to the exported call,
  and `jax.ffi.ffi_call` runs it. Nothing of FlyDSL or Python runs in the
  training process.
- **A vendor JAX extension** (JAX-AITER's `gemm`, used directly by
  `gemm_bench`): FFI calls with their own `custom_vjp` and
  `custom_partitioning`.

Each needs the same three things XLA gives its own GEMMs for free:

- **Autodiff.** A `custom_vjp` whose backward computes the activation
  gradient (`dy` times `w` transposed) and the weight gradient (`x`
  transposed times `dy`), in layouts the kernel takes or after copies.
- **Sharding.** `custom_partitioning` (`ops/partitioned.py`): name each
  dimension, and a dimension contracted over a sharded axis becomes a psum.
  Under FSDP the weight gradient then ends in an all-reduce where XLA's own
  GEMM feeds a reduce-scatter; keeping the weight gradient on XLA, as the
  `flydsl` provider does, avoids that.
- **Scans and rematerialization.** FFI calls and `triton_call`s are opaque to
  XLA's fusion and scheduling; layout copies around them cost HBM traffic
  that XLA would otherwise fuse away.

## `mori_gluon`: FSDP weight gradient

Under FSDP each GPU holds 8,192 of the step's 65,536 token rows, so the
gate-weight gradient of Llama 3.1 8B's SwiGLU, `x.T @ d_gate` with `x` of
`[65536, 4096]` and `d_gate` of `[65536, 14336]`, is a GEMM on each GPU over
its own rows and then a reduce-scatter over the weight's 4,096 rows: hipBLASLt
and RCCL, in XLA. The `mori_gluon` provider replaces both with two launches
([wgrad.py](../jax_titan/ops/kernels/gluon_mori/wgrad.py)) that move the
partial products with MORI CCO's SDMA engines instead of RCCL:

1. 256 persistent CTAs compute the 896 output tiles of 256x256 with a
   four-wave Gluon tile that loads `x` and `d_gate` in their stored layouts
   straight into LDS, without a transpose
   ([v9.py](../jax_titan/ops/kernels/gluon_mori/v9.py)). The CTA that
   stores the last tile of a 256-row chunk that another GPU owns copies the
   chunk, 7.3 MB, into that GPU's arena with one SDMA put, and goes on
   without waiting for it.
2. 128 CTAs wait until both chunks from each of the seven peers have
   arrived, then add the GPU's own band and the seven received ones in FP32
   and write its BF16 shard of the gradient.

Calls alternate between two slots of received bands in the arena. A GPU
writes a peer's slot again only two calls later, and before that its own
reduction of the call in between must have received the peer's chunks of
that call, which the peer sends only after its reduction of the earlier call
has read the slot. No chunk can therefore overwrite a band that is still
being read, with no acknowledgment and no added wait.

Both launches run in one `compute_on("gpu_stream:1")` region, so XLA overlaps
them with the rest of the backward pass, and `custom_partitioning` gives the
result the row sharding that XLA's reduce-scatter gives. The gradients of the
up and down projections and every other GEMM stay on XLA.

Train with `--ops=swiglu=mori_gluon` on `llama3.1-8b` at 65,536 tokens per
step, with FSDP over the 8 GPUs of one node with 256 CUs each, which a run on
8 GPUs gets without flags of parallelism, after `scripts/build_triton.sh` and
`scripts/build_mori.sh` ([getting_started.md](getting_started.md#4-python-environment)).
The trainer then creates one CCO communicator, SDMA queue and 256 MiB
symmetric arena per GPU (`jax_titan.ops.providers.mori.Runtime`), passes
their device packet to each step, and turns off JAX's persistent compilation
cache, whose key does not cover the kernels that `custom_partitioning`
compiles. Any other run, and any other call of `swiglu`, stays native.

The operator covers one node and one shape. Another shape needs its own tile
grid and arena layout (`wgrad.Problem`), and more nodes need CCO's network
transport.

## Results

On 8 MI300X, the GEMMs of Llama 3.1 8B under FSDP at 8,192 tokens per GPU:
to be filled in from `compare_gemm_backends.sh`.

On 8 MI355X, `mori_gluon` against native XLA for Llama 3.1 8B with FSDP at
65,536 tokens per step: three interleaved 10-step runs of each, each reported
over its last five steps (per-step records in
[results/2026-12-10](results/2026-12-10)), and the operator alone with
`scripts/mori_wgrad_bench.py --iters=40 --correctness_repeats=5`, the median
of three runs. The stack is jax 0.12.1 built from the pinned sources, the
unpatched gfx950 tutorial Triton `3b0c7f081`, JAX-Triton 0.5.0 with its Gluon
stages patch and MORI `994a8c882` with its two patches.

| | Native (hipBLASLt and RCCL) | `mori_gluon` |
|---|---|---|
| Training step, median of the three p50s | 0.7939 s | 0.8076 s (0.983x) |
| Tokens per second | 82,549 | 81,146 |
| GPU energy per token | 0.1135 J | 0.1145 J |
| Gate-weight gradient alone, p50 | 1.394 ms | 1.336 ms (1.04x) |
| Its relative L2 error against FP32 | 4.0e-3 | 2.3e-3 |

The operator alone is 1.04x faster than hipBLASLt with RCCL, and closer to
the FP32 result, since it adds the eight partial products in FP32 where RCCL
adds them in BF16. In training it is 1.7% slower than native, with 0.9% more
energy per token. The second receive slot costs nothing measurable: the
single-slot protocol it replaced ran at 0.8081 s in the same interleaved
session. An earlier session measured the single-slot protocol, with machine
code identical to the development branch's, at 0.8061 s against 0.7975 s
native (0.989x) and at 1.330 against 1.377 ms for the operator alone
([results/2026-12-09](results/2026-12-09)). Gate 0 passes against the native
run of each pair, with largest relative loss differences of 5.6e-5, 1.7e-4
and 4.4e-5, while two native runs differ by up to 1.8e-4. The first launch
uses 504 of the 512 VGPRs, 256 of them accumulation registers, 94 SGPRs and
135,040 bytes of LDS, without spills or scratch.

```bash
XLA_FLAGS="$JAX_TITAN_ROCM_XLA_FLAGS" python -m jax_titan.trainer.train \
  --model=llama3.1-8b --microbatches=8 --microbatch_size=4 --seq_len=2048 \
  --steps=10 --data=synthetic --ops=swiglu=mori_gluon --run_dir=RUN
```
