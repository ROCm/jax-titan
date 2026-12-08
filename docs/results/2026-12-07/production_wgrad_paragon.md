# Production BF16 KM,KN wgrad paragon

Hardware: one node with 8x MI355X. Base branch:
`jian/gluon-mori-fsdp`. The exact category is the Llama 3.1 8B gate weight
gradient:

```text
physical A [K,M] = [65536,4096], sharded to [8192,4096]
physical B [K,N] = [65536,14336], sharded to [8192,14336]
logical GEMM      = A.T @ B, M=4096, N=14336, K_local=8192
dtype             = BF16 inputs/output, FP32 accumulation
collective        = eight-rank reduce-scatter over M
local output      = [512,14336]
```

## Production boundary

The production implementation is owned by JAX-Titan under
`jax_titan/ops/kernels/gluon_mori`. It does not import kernels from
`gfx950-gluon-tutorials`:

- `a16w16_km_kn.py`: explicit-tile eight-wave gfx950 microkernel.
- `cco.py`: MORI packet, bitcode and acquired-signal helpers.
- `wgrad.py`: immutable problem/plan descriptors, B2 compute+SDMA, wait,
  reducer and custom partitioning.

The B2 plan launches 248 persistent compute CTAs and eight SDMA movers. A
one-block kernel waits for all seven remote signals, then a separate 256-block
kernel reduces the local and remote BF16 partials in FP32. Gate dW uses this
path; up and down dW remain native.

Optimized training HLO has three side-effecting Triton calls for the selected
dW and 25 reduce-scatters versus native's 26.

## Correctness

- One-GPU randomized GEMM relative L2 is below `5e-4`.
- Two rank-distinct eight-GPU payloads pass reused epochs with distributed
  relative L2 below `5e-3` and max absolute error at most `4.883e-4`.
- A full two-step FSDP smoke has finite, tracking loss and gradient norm.
- The production import path is independent of tutorial modules.

## Isolated performance and ATT

Cache-isolated paired one-GPU timing:

- hipBLASLt: 0.643 ms.
- Production Gluon: 1.101 ms.
- Speedup: `0.584x`; the `1.01x` GEMM gate fails.

Paired eight-GPU dW plus reduce-scatter:

- Native hipBLASLt+RCCL: 1.357 ms.
- Production B2 Gluon+MORI: 1.551 ms.
- Speedup: `0.875x`; the `1.01x` operator gate fails.

The production compute kernel uses 244 VGPR, 33 SGPR, 64 KiB LDS, zero
scratch and zero spills. ATT reports 28.31% per-wave hot-loop MFMA
efficiency, or about 56.62% per SIMD because two inter-wave waves share each
matrix pipe. MFMA dependency, barriers, LDS reads/writes and waitcnt dominate
stalls.

Paired counters explain why the lower-traffic Gluon kernel still loses:

- MFMA instructions are effectively equal: 1.835M Gluon versus 1.827M
  hipBLASLt.
- Gluon issues fewer LDS instructions (1.606M versus 2.427M) but incurs more
  bank conflicts (4.588M versus 3.322M) and 1.72x as many LDS-wait events
  (7.768M versus 4.511M).
- Gluon generates much less cache traffic (58.7M TCP reads and 12.4M DRAM
  requests versus hipBLASLt's 118.3M and 32.4M). The gap is therefore LDS
  scheduling/conflict latency, not HBM or L2 traffic.

Negative paired experiments retained the same result within noise:

- Workers: 192, 224, 240 and 248; 248 is best.
- `GROUP_SIZE_M`: 1, 2, 4, 7, 8, 14 and 16.
- MFMA scheduler enabled and disabled.
- VGPR-only versus allocator-selected AGPR policy.
- amdgcnas enabled.
- Initial eight-wave direct-to-LDS layouts failed legalization. The working
  reconstruction assigns K1/K2 to lanes, K4 to registers and K8/K16/K32 to
  warps, so every warp writes contiguous 16-byte LDS transactions. Relaxed
  shared reads and staggered two-copy commit groups compile exactly.
- The flat async kernel is 234 VGPR with no spill. Disabling LICM on its
  248-worker persistent loop reduces 256 to 252 VGPR and removes nine spills
  and 40 bytes of scratch. Constant-input paired p50 improves from 1.097 to
  1.085 ms (`1.012x` versus the register pipeline); random-input p50 is
  1.098 versus 1.104 ms, so most of the larger constant-input gain is
  cache-sensitive.
- Async ATT reaches 30.14% per wave, about 60.29% per SIMD. Staggering reduces
  global-load stalls from 4.50M to 1.17M, but MFMA dependency (7.18M), LDS
  reads (3.90M), two buffer-reuse barriers (3.86M), and waitcnt (2.66M)
  remain. Enabling `mfma-schedule` on this inter-wave kernel is neutral:
  paired random-input p50 is 1.0932 ms scheduled versus 1.0926 ms without it.

Preferred-layout pretranspose paths cost 1.35-1.62 ms including their copies.
Earlier K32/K128, tile, swizzle, ping-pong, direct-register and intra-wave
native-layout reconstructions also failed to beat the retained kernel. The
direct-to-LDS reconstruction is retained as an experimental candidate but
is still only about `0.77x` hipBLASLt on random inputs. It is not used by the
production B2 dispatch.

### Intra-wave v9 reconstruction

A separate JAX-Titan-owned four-wave candidate reconstructs v9 directly for
physical `KM,KN`: explicit tile IDs, double-buffered direct-to-LDS half tiles,
AGPR-pinned accumulators, and `mfma-schedule`. The compiler collapses authored
`wait_group(6/5/...)` depths to zero, so the experimental kernel emits the
equivalent direct-LDS waits explicitly (`vmcnt(24/20/.../0)`) and uses relaxed
LDS reads. This preserves v9's eight-commit prologue, six-group rolling window,
four uniform regions, and `5..0` epilogue drain.

- MFMA efficiency rises from 33.66% to 79.67%.
- Wait stalls fall from 11.70M to 0.10M cycles.
- Flat metadata: 256 AGPR, 444 VGPR, 60 SGPR, 135,040-byte LDS, zero
  spills/scratch.
- A no-LICM 248-worker wrapper is also spill-free at 488 VGPR.
- Random correctness is exact.

The retained kernel is 0.84-0.85 ms on random inputs, at parity with paired
hipBLASLt rather than the required `1.01x`. GM8-14, amdgcnas, and 192-248
workers do not produce a repeatable lead. Remaining hot-loop stalls are MFMA
dependency (2.33M) and transposed LDS reads (2.17M); waits and barriers are no
longer primary.

Manual local prefetch lowers LDS stalls but raises VGPRs to 480 and regresses
iteration efficiency. Two lower-pressure variants are also exact and
spill-free but slower: 128x256 is 1.348 ms and 256x128 is 1.345 ms. The
intra-wave candidate therefore remains experimental and is not integrated
into B2.

A final layout experiment replaced all 128 `ds_read_b64_tr_b16` instructions
with 128 `ds_read_b128` loads followed by register-layout conversion. It was
exact and spill-free, but generated 1,792 `v_perm_b32` plus 695 DPP moves and
regressed to about 2.85 ms. Preferred v9's 98% efficiency therefore cannot be
recovered by moving the native-layout transpose from LDS into registers; it
requires producing the preferred MK/NK operand layouts before the GEMM or a
new hardware/codegen path for wide transposed LDS reads.

#### Frozen 79.67% baseline

The source baseline for the next reconstruction is commit `c4a9f6a`; commit
`f411d75` records the negative generic register-conversion experiment. The
kernel and production dispatch must remain unchanged while a new candidate is
evaluated.

The exact ATT captures are:

- Gluon:
  `${JAX_TITAN_ROOT}/profiles/intra-v9-inline-waits-gm8-att/ui_output_agent_57812_dispatch_3004`.
- hipBLASLt:
  `${JAX_TITAN_ROOT}/profiles/production-wgrad-hip-att/ui_output_agent_43131_dispatch_18`.

The Gluon loop has 256 BF16 MFMAs and takes 5,142.61 cycles, or 79.65% in
that capture (`79.67%` across the retained measurements). hipBLASLt's two
Stream-K paths each have 128 BF16 MFMAs. Weighting 3,520 captured iterations
by their segment lengths gives 2,250.86 cycles per iteration and 90.99% MFMA
efficiency; the median steady-state iteration is 92.9%.

Normalized to 128 MFMAs:

- Gluon takes 2,571.31 cycles and issues 64 `ds_read_b64_tr_b16`, 16
  direct-to-LDS buffer loads, eight waits, four barriers and 50 `s_nop 0`
  instructions.
- hipBLASLt takes 2,250.86 cycles and issues 32 `ds_read_b128`, 128
  `v_perm_b32`, 16 direct-to-LDS buffer loads, six waits, four barriers and
  no NOPs.

The comparison isolates operand preparation and accumulator scheduling:
Gluon's normalized MFMA-dependency and LDS-read stalls are 1.166M and 1.083M
ATT clocks, versus hipBLASLt's 0.521M MFMA, 0.072M LDS-read and 0.361M
permutation stalls. The stall classes overlap and are not additive. Gluon's
paired random-input median remains 0.84-0.85 ms, at hipBLASLt parity; the best
observed `1.003x` result was not repeatable enough to pass the `1.01x` gate.

#### Row-major LDS lane reconstruction

The next experimental kernel keeps both physical `K x output` panels
row-major in LDS and computes `(B.T @ A).T`, matching hipBLASLt's column-major
formulation. An opt-in gfx950 MFMA layout assigns each lane an 8x8 non-K/K
fragment. Register-only BF16 conversion packs it with lane-local
`v_perm_b32`; no DPP or permlane operation is generated. JAX-Triton must also
compile Gluon IR through Triton's Gluon-specific stages.

The reconstruction proves the requested data path:

- The full static kernel has 64 `ds_read_b128`, 256 `v_perm_b32`, zero
  `ds_read_b64_tr_b16`, and zero DPP/permlane instructions.
- The hot loop normalized to 128 MFMAs has 32 `ds_read_b128` and 128
  lane-local permutations, the same instruction categories as hipBLASLt.
- Random BF16 output is exact against `A.T @ B`.
- Metadata is 256 AGPR, 512 VGPR, 31 SGPR, 131,136-byte LDS, and zero
  scratch/spills.

The data-layout goal alone is insufficient. Three paired scheduled repeats
measure 1.121, 1.306 and 1.169 ms versus 0.841, 0.843 and 0.843 ms
hipBLASLt. The median is 1.169 versus 0.843 ms (`0.722x`). Unscheduled timing
is about 1.347 ms and its ATT reaches 52.89% MFMA efficiency. Scheduling
raises efficiency to 63.71%; the loop is 69.91% and the epilogue is 27.70% of
traced wave time. Dominant scheduled-loop stalls remain MFMA dependencies
(2.56M ATT clocks), scalar scheduling gaps (2.28M), LDS reads (0.44M), waits
(0.39M), global-to-LDS loads (0.36M), VALU/permutation work (0.24M), and
barriers (0.21M).

The candidate therefore stays experimental. It validates that native
`KM,KN` operands can use hipBLASLt-style wide lane-local reads, but a
Tensile-like MFMA instruction order and interleaved accumulator epilogue are
still required before another `1.01x` gate.

ATT artifact:
`${JAX_TITAN_ROOT}/profiles/intra-wide-v5-scheduled-final-att2/ui_output_agent_64889_dispatch_3017`.

A split-quadrant rewrite centralizes its layouts in one constexpr factory and
labels the prologue, loop, drain and epilogue explicitly. Two corrections are
required for correctness and legalization: include K bit 0 in each register
read layout, and retain the validated `[512,16]` LDS padding because
`[128,8]` makes direct-to-LDS vectorization narrower than the shared write.
The corrected source is exact and easier to follow, but paired timing is
2.103 ms versus 1.345 ms for the full-panel candidate (`0.639x`). Its full
assembly has 384 `ds_read_b128`, 1,784 `v_perm_b32`, 512 VGPR and 52 bytes of
private memory with 24 scratch instructions. It is retained only as a
readability/reference variant; it is not a performance replacement.

#### Structured full-panel reconstruction

`a16w16_km_kn_intra_full.py` refactors the fast full-panel algorithm around a
single constexpr layout factory and explicit load, copy, rolling-loop, drain
and sliced-store helpers. It uses `async_copy.wait_group`; there is no source
inline assembly. The tile accepts an explicit tile ID so the same device body
can run on a flat grid or under a persistent wrapper.

The refactor preserves the validated row-major data path:

- The steady hot loop normalized to 128 MFMAs retains 32 `ds_read_b128` and
  128 lane-local `v_perm_b32`, matching the hipBLASLt instruction categories.
- Zero transposed LDS reads, DPP/permlane operations, scratch instructions or
  private bytes.
- 256 AGPR, 416 total VGPR, 34 SGPR and 131,136 bytes of LDS.
- Random BF16 output is exact against `A.T @ B`.
- Paired p50 is 1.0910 ms structured versus 1.0908 ms for the original
  full-panel source (`0.9998x`), so readability is performance-neutral.

The row-major conversion exposes `llvm.amdgcn.perm` instructions after each LDS
read. The stock MFMA scheduler treats those as an opaque burst. The retained
Triton patch recognizes them as scheduling anchors and apportions MFMAs over
global loads, LDS reads and permutations. Bounded policies that greedily
favored every permutation, every second permutation, or every fourth
permutation merely moved stalls between global loads and MFMA dependencies.
The balanced proportional policy improves hot-loop MFMA efficiency from
63.71% to 77.93% and reduces average iteration time from 3,214.71 to 2,627.90
ATT cycles (`18.3%`). Removing the masked final rolling iteration and draining
the last two panels explicitly raises efficiency once more to 78.15% and
reduces the iteration to 2,620.58 cycles. A six-group rolling window then
retires only the B/A pair needed by each K32 step; generated wait depths are
`6,6,6,4,2,0`. It reaches 78.38% and 2,612.77 cycles. Earlier global issue
raises buffer-load and barrier stalls, so wall time remains neutral.

A true v8-style M/N-sliced reconstruction was also evaluated. Version 5 must
change from eight to four non-K values per lane and use the second warp for
the next 64 values; each 128x128 accumulator then needs a corresponding
5-to-2-bit scattered store. The corrected kernel is randomly exact, has four
independent accumulator chains, no cross-wave LDS writes and no spills.
However, a row-major direct-to-LDS panel can provide only four contiguous
BF16 values to each half operand, so the consumer lowers to `ds_read_b64` and
`ds_read2_b64`. The extra waits reduce MFMA efficiency to 71.72%; aggressive
LDS scheduling reaches only 72.30%. Preloading all four fragments falls to
68.88%, and overfetching with `ds_read_b128` doubles permutations and regresses
to 3.18 ms. Interleaving K1 in LDS would permit a 128-bit read but requires a
64-bit direct-to-LDS global transaction, which gfx950 does not support. The
best exact sliced kernel is 1.0951 ms versus 1.0924 ms full-panel (`0.9976x`),
so it is rejected.

That instruction-level gain does not close the end-to-end gap. The sliced
epilogue is 32.92% of final traced wave time. Converting the full accumulator
in one operation made all warps store together but exceeded the register
budget under the improved schedule and emitted 24 scratch instructions. A 2x
source unroll similarly doubled the static body, spilled, and regressed to
2.107 ms. Persistent worker counts 224, 240 and 248 match the flat grid within
noise; 192 workers require an extra tile round and regress to 1.352 ms.

Final cache-isolated paired p50s over three 100-iteration repeats are:

- Structured Gluon: 1.0955, 1.0951 and 1.0936 ms; median 1.0951 ms.
- hipBLASLt: 0.8424, 0.8429 and 0.8412 ms; median 0.8424 ms.
- Final speedup: `0.7692x`; the required `1.01x` gate still fails.

Telemetry rules out power capping as the cause. Under sustained dispatches,
Gluon holds about 2.399 GHz at 886-896 W with no power-limit activity.
hipBLASLt holds 2.387-2.391 GHz at 1,215-1,238 W while reporting 15-21%
power-limit activity, and is still faster. Gluon has power headroom because
its matrix and operand pipelines are not saturated; reducing power further is
not an optimization target yet.

Final ATT artifact:
`${JAX_TITAN_ROOT}/profiles/intra-full-wait6-att/ui_output_agent_17936_dispatch_3017`.
The production B2 dispatch remains unchanged.

## Three-repeat FSDP gate

Workload:

```text
--model=llama3.1-8b --parallel=fsdp
--microbatches=8 --microbatch_size=4 --seq_len=2048 --steps=10
```

Median of three run-level p50s:

- Native: 0.808 s, 0.114 J/token, 26.29 GiB/device.
- Production B2: 0.831 s, 0.115 J/token, 26.41 GiB/device.
- Training speedup: `0.972x`.

Loss differs by at most `2e-4` over the repeats. Peak HBM increases by about
0.5%, but energy/token increases by about 1.1%. The performance and energy
gates fail, so the provider remains explicit opt-in and is not expanded to up
or down dW.

Artifacts:

- HLO: `${JAX_TITAN_ROOT}/dumps/production-wgrad-hlo-v2`.
- Gluon ATT: `${JAX_TITAN_ROOT}/profiles/production-wgrad-att`.
- hipBLASLt ATT: `${JAX_TITAN_ROOT}/profiles/production-wgrad-hip-att`.
- Isolated JSON: `${JAX_TITAN_ROOT}/profiles/production-wgrad-*.json`.
- Runs: `${JAX_TITAN_ROOT}/runs/production-wgrad-{native,b2}-{1,2,3}-20261207`.
