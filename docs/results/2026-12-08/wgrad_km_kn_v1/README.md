# Native KM,KN wgrad v1

This directory records the isolated source-only reconstruction of the gfx950
BF16 gate/up weight-gradient GEMM:

```text
A physical = [K,M] = [8192,4096]
B physical = [K,N] = [8192,14336]
C logical  = A.T @ B = [4096,14336]
```

The production B2 route and `llama.py` remain unchanged. The experiment uses
the unmodified `gfx950-tutorial-v3.0` Triton tag at `3b0c7f081`; JAX-Titan's
row-major-LDS and scheduler patches are not available to candidate kernels.

Acceptance targets:

- Approximately 98.4% hot-loop MFMA efficiency under the tutorial method.
- Repeatable `1.00x` hipBLASLt milestone and final `1.01x` gate.
- Exact BF16 output against native `A.T @ B`.
- Zero private memory, scratch, spills, DPP or permlane operations.

Clean-compiler native-layout v9 baseline, over 100 alternating iterations and
four random input sets:

- Gluon v9: 0.8406 ms.
- hipBLASLt: 0.8411 ms.
- Speedup: `1.0006x`.
- ATT MFMA efficiency: 73.08%, 5,604.93 cycles per 256-MFMA iteration.

The existing source-only version-4 “wide” variant still emits transposed LDS
reads in its hot loop; its b128 reads belong to epilogue layout conversion.
It measures 1.0610 ms versus 0.8305 ms hipBLASLt (`0.7828x`) and is not a
wide-consumer solution.

The executable bit-basis proof in `layout_contract.py` explains the result.
Native global b128 vectors span output bits X0-X2, while the clean
version-4 MFMA consumer’s b128 packet spans K0-K2. Those six independent bits
cannot all occupy the three low LDS-address bits. A strict source layout must
therefore use a transposed/narrow read; a relayout can produce b128 only by
adding shared-memory conversion traffic.

## Experimental B2 high-level-v9 gate

The isolated B2 candidate keeps 248 persistent compute CTAs, eight SDMA
movers, and the existing wait/reducer, but replaces its GEMM tile with the
four-wave high-level native-v9 kernel.

- Candidate p50: 1.4785 ms.
- Native hipBLASLt+RCCL p50: 1.3806 ms.
- Speedup: `0.9338x`; the `1.01x` gate fails.
- Relative L2: `4.013e-3`; max absolute error: `4.883e-4`.
- HLO custom calls: three.
- Persistent kernel: 256 AGPR, 492 total VGPR, 79 SGPR, zero private bytes.

The result is strongly order-sensitive: candidate-first p50 is 1.4847 ms,
while candidate-second after native is 1.2606 ms. Kernel tracing puts the
persistent compute+SDMA launch near 1.044 ms. A mover-first one-CTA-per-tile
grid is worse at `0.8621x`.

Isolated GEMM geometry disproves persistent-loop overhead as the cause:

- Flat 896-workgroup high-level v9: 0.8426 ms.
- Flat 896-workgroup production inter-wave: 1.0949 ms (`1.2994x` v9 lead).
- Persistent 248-workgroup high-level v9: 0.8403 ms.
- Persistent 248-workgroup production inter-wave: 1.0930 ms (`1.3008x` lead).

The v9 GEMM therefore keeps its throughput under B2's 248-worker geometry.

A direct same-process comparison was repeated in three fresh processes:

- Intra-v9 speedups over production B2: `1.0699x`, `1.0183x`, `1.0397x`.
- Median speedup: `1.0397x`; every repeat exceeds `1.01x`.
- Both variants retain three custom calls and identical correctness.

The slowest-rank kernel trace shows where the gain comes from:
the persistent compute+SDMA span falls from about 1.2664 to 1.0612 ms, wait
falls from 0.0565 to 0.0402 ms, and reduce remains 0.0664-0.0667 ms.
Production inter-wave ATT is 26.56% efficient per wave, about 53.13% per SIMD
for two inter-wave waves; intra-v9 reaches 73.20%. Production stalls are led
by barriers, MFMA dependencies and LDS traffic, while intra-v9 largely removes
barrier/global/wait stalls. The device-side gain is real but smaller than the
isolated `1.30x` GEMM gain because SDMA, wait and reduction are unchanged.

This is a pass against production B2, not against native hipBLASLt+RCCL:
intra-v9 remains `0.9338x` native, so production promotion still fails.

## Four-call high-level-v9 oracle

Replacing the oracle's GEMM with high-level native v9 gives the sequence:

```text
v9 GEMM → dedicated MORI SDMA scatter → signal wait → FP32 reduce
```

Three paired 20-iteration repeats against hipBLASLt+RCCL measure:

- `0.9411x`
- `0.9237x`
- `0.9358x`
- Median: `0.9358x`

Median candidate p50 is 1.4747 ms versus 1.3800 ms native. Relative L2 is
`4.013e-3`, max absolute error is `4.883e-4`, and HLO contains four custom
calls. Separating communication from the parity GEMM therefore does not close
the native gap; the extra scatter/wait launches and unchanged reduction cost
roughly the same as the three-call B2 path.

## One-launch v9 compute, SDMA and reduction

The `v9_fused` plan keeps the full FSDP gate-weight gradient in one Gluon
launch:

```text
248 v9 builders → 8 resident per-band SDMA movers → 56 queued FP32 reducers
```

The receive slots and local GEMM staging use disjoint halves of a 256 MiB
symmetric arena. Each mover sends one contiguous `256x14336` BF16 row chunk
after its 56 GEMM tiles publish completion. Group-size-one XCD mapping finishes
the first row chunk on every XCD early; queued reducers become resident as the
shorter compute CTAs retire. Remote signals are acquired and all eight BF16
partials are accumulated in FP32 inside the same kernel. There is no external
scatter, wait or reduction launch.

The first correct fixed-residency version measured about 2.03 ms. Changing
only tile completion order reduced it to about 1.75 ms, which is the controlled
evidence that chunk-zero SDMA/reduction overlaps the remaining GEMM. rocprofv3
does not expose MORI's device-created CCO SDMA packets in its memory-copy
trace; it records only host setup copies, so there is no direct SDMA timeline.

Three final 20-iteration process repeats measure:

- Candidate: 1.4772, 1.5008 and 1.5092 ms.
- Native hipBLASLt+RCCL: 1.3450, 1.3857 and 1.3849 ms.
- Speedup: `0.9105x`, `0.9233x` and `0.9177x`; median `0.9177x`.
- Relative L2: `4.013e-3`; max absolute error: `4.883e-4`.
- HLO custom calls: one.

ATT reports 72.40-73.35% MFMA efficiency, with seven captures at or above
73.26%; the compute loop therefore retains isolated-v9 efficiency. Kernel
metadata is 384 AGPR, 128 VGPR, 96 SGPR and 20 bytes of scratch per thread.
A two-step real FSDP smoke reaches step 1 in 0.835 s with tracking
loss/gradient norm and 26.4 GiB per device.

This establishes the requested one-launch architecture but fails the native
performance gate. It remains opt-in as `--mori_plan=v9_fused`; `auto` still
selects production B2.

## Tile-major streamed one-launch experiment

A second one-launch candidate tests finer compute/communication overlap:

```text
240 v9 builders + 8 movers + 8 resident reducers + 48 queued reducers
```

The GEMM epilogue writes `256x256` tiles contiguously. Four adjacent tiles form
one 512 KiB SDMA group, so a mover can submit a group after four builders
publish instead of waiting for all 56 N tiles in a row. Each reducer waits for
one source signal and immediately accumulates its first 32 rows before waiting
for the next source. Publication is part of the v9 epilogue.

The controlled sweeps do not improve latency:

- 512 KiB, 1 MiB and 1.75 MiB groups all measure about 1.50-1.51 ms.
- 0, 4, 8, 12, 16 and 24 resident reducers converge to the same range.
- Tile-major addressing reduces scratch from 20 to 12 bytes/thread, but the
  512-register v9 allocation leaves no spill-free publication state.

Three final 20-iteration process repeats measure:

- Candidate: 1.5042, 1.5098 and 1.5074 ms.
- Native hipBLASLt+RCCL: 1.3761, 1.3834 and 1.3892 ms.
- Speedup: `0.9149x`, `0.9163x` and `0.9215x`; median `0.9163x`.
- Relative L2: `4.013e-3`; max absolute error: `4.883e-4`.
- HLO custom calls: one.

ATT retains 73.28% median MFMA efficiency. Finer SDMA publication and early
reduction therefore do not remove the approximately 120 us native gap and are
slightly slower than the retained one-launch baseline. The experiment remains
source-only and is not exposed as a trainer plan.

## Three-repeat FSDP training comparison

The publishable comparison uses 8x MI355X, 65,536 tokens/step and three
10-step repeats per variant. Each run reports the last five steps; the order is
interleaved across native, legacy B4 eco and current v9 one-launch. The async
variant is measured in three additional repeats on the same stack.

- Native: 0.8065, 0.8082 and 0.8093 s p50; median 0.8082 s,
  81,086 tokens/s, 0.11367 J/token and 9.20 kW.
- B4 eco: 0.8563, 0.8561 and 0.8576 s p50; median 0.8563 s,
  `0.9439x` native, 76,534 tokens/s, 0.11624 J/token and 8.84 kW.
- v9 one-launch: 0.8377, 0.8379 and 0.8318 s p50; median 0.8377 s,
  `0.9649x` native, 78,237 tokens/s, 0.11628 J/token and 9.08 kW.
- v9 async: 0.8275, 0.8312 and 0.8294 s p50; median 0.8294 s,
  `0.9744x` native, 79,012 tokens/s, 0.11686 J/token and 9.22 kW.
- v9 async two-call, two SDMA row chunks: 0.8190, 0.8198 and 0.8253 s p50;
  median 0.8198 s, `0.9859x` native, 79,942 tokens/s, 0.11509 J/token and
  9.17 kW.
- v9 split-stream, 112 communication reducers: 0.8214, 0.8240 and 0.8197 s
  p50; median 0.8214 s, `0.9840x` native, 79,790 tokens/s, 0.11531 J/token
  and 9.20 kW.
- v9 last-tile epilogue SDMA: 0.8189, 0.8189 and 0.8204 s p50; median
  0.8189 s, `0.9869x` native, 79,879 tokens/s, 0.11531 J/token and 9.20 kW.
- v9 epilogue with 128 wait/reduce CTAs: 0.8188, 0.8172 and 0.8155 s p50;
  median 0.8172 s, `0.9890x` native, 80,194 tokens/s, 0.11533 J/token and
  9.25 kW.

The async plan exposes the same physical one-launch kernel through XLA
`call-start`/`call-done` on stream 1. It is `1.0099x` faster than synchronous
v9 and `1.0324x` faster than B4 eco, but remains 2.62% slower than native and
consumes 2.81% more energy per token. Gate 0 passes with maximum relative loss
differences of `5.63e-5`, `5.70e-5` and `1.79e-4` for eco, synchronous v9 and
async v9 respectively, with no non-finite steps. All MORI plans remain opt-in.

The two-call path separates spill-free v9 compute+SDMA from a spill-free
combined wait+FP32-reduce kernel, then wraps both launches in one XLA async
region. Sending each 256-row panel independently lowers compute+SDMA from
about 1.05 to 0.94 ms. The final plan is `1.0118x` faster than one-launch
async and `1.0445x` faster than B4 eco. The remaining native gap is 1.43%,
and energy/token is 1.25% higher.

The split-stream control instead runs a pure spill-free v9 partial GEMM on
XLA's main stream and wraps only one MORI scatter/wait/reduce launch on stream
1. HLO confirms that only the 120-CTA communication call is enclosed by
`call-start`/`call-done`. It recovers most of the expected overlap but remains
0.19% slower than the row-chunked two-call plan and consumes 1.45% more
energy/token than native, so it is retained only as an opt-in scheduling
experiment.

The epilogue path follows MORI's fused-SDMA completion protocol. All 256 v9
CTAs compute; after a tile's stores retire, its CTA releases a monotonic row
counter. The CTA completing the last N tile of either 256-row chunk submits a
7.34 MB SDMA PUT and returns without `quiet`. This removes eight mover CTAs and
lets the combined wait/reduce launch drain the two remote signals. Agent-scope
publication is sufficient because SDMA reads local HBM; system scope measured
1.8% slower in the isolated gate.

The trace changes compute+submission from 941.5 to 813.7 us and moves the SDMA
tail into wait+reduce, which grows from 67.9 to 186.0 us. Isolated p50 improves
from 1.3120 to 1.2979 ms. A three-launch control used one 10-VGPR CTA to drain
for 131.6 us before a 50.8 us reduction, leaving 255 CUs free during transfer,
but training regressed to 0.8237 s because the additional launch was not
recovered. Direct LSA was not copied from MORI's reference experiment: its
scattered MFMA-fragment stores were measured slower than fused SDMA on this
architecture.

A hybrid scheduling control kept epilogue GEMM/SDMA on XLA's main stream and
wrapped only wait/reduce on stream 1. HLO has two custom calls and encloses
only the second in `call-start`/`call-done`; 20 correctness repeats pass and
isolated p50 improves from 1.2979 to 1.2637 ms. Full training regresses to
0.8316 s, however: serializing the v9 launch behind neighboring backward
compute loses more overlap than it recovers from avoiding cross-stream MFMA
contention. Replacing its 256 waiting CTAs with a one-CTA drain improves a
two-step smoke from 0.8332 to 0.8252 s, but a full gate is unstable and stalls
at 23.5 s p50. Neither hybrid is exposed as a trainer plan.

Reducing the combined wait/reduce grid from 256 to 128 CTAs leaves half the CUs
available while SDMA drains. It lengthens isolated p50 from 1.2979 to
1.3159 ms and traced wait/reduce from 186.0 to 212.3 us, but improves the
training median from 0.8189 to 0.8172 s. The gain is `1.0021x`, with effectively
unchanged energy, and Gate 0 passes at `1.13e-4` maximum relative loss
difference. Grids of 64 and 32 CTAs measure 1.4976 and 1.5768 ms in isolation
and are rejected without training. The 128-CTA plan is the fastest measured
MORI path, with 1.11% remaining to native.

### MegaMoE-inspired one-launch control

A source-only Gluon control applies AITER MegaMoE's persistent role model to
this FSDP wgrad: compute CTAs write a symmetric source region and submit SDMA,
resident reducer CTAs wait on monotonic epochs and write the final shard, and
the complete operation is one custom call with no intermediate JAX partial.
The 256 MiB arena holds separate 112 MiB source and receive regions.

Inlining intra-wave v9 with the communication roles compiles at 61 spills and
200 bytes scratch/thread. No-inline phase boundaries remove explicit spill
counts but create a 1.6 KiB call frame. The retained prototype therefore uses
the lower-pressure eight-wave inter-wave tile: 224 compute CTAs, 224 reducer
CTAs, 254 VGPR, 63 SGPR and zero scratch. It is correct and deadlock-free, but
isolated p50 is 1.8484 ms versus 1.3941 ms native. Controls with 112 and 32
reducers measure 1.9036 and 1.9913 ms. The architecture is retained for
reference without a training gate; `v9_epilogue_r128` remains the production
baseline.

### Half-N v9 register-pressure control

A standalone `256x128x64` intra-wave variant tests whether a smaller v9 tile
can make the mega-kernel spill-free at a small compute cost. A `4x1` MFMA
topology and two `256x64` accumulator chains reduce the kernel to 128 AGPR,
348 VGPR, 60 SGPR and zero scratch. It is bit-identical to full v9.

The direct full-A LDS layout cannot satisfy CDNA4's coalesced direct-copy rule,
even at the legal 32-bit vector width. The compiler-clean fallback keeps the
proven top/bottom copies and joins them before each MFMA step. That conversion
raises whole-workload `v_perm` instructions from 229,376 to 795,648. Measured
p50 is 1.6013 ms versus 0.8453 ms for full v9, an 89% regression. The variant
is retained as a source-only register/layout result and is not embedded into
the mega-kernel.

### Eight-wave full-panel v9 control

An eight-wave specialization keeps the full `256x256x64` tile, K pipeline and
physical KM/KN panels while changing global-load ownership and MFMA topology
from `2x2` to `2x4`. Reusing a dead 32 KiB A-panel allocation as a quadrant
epilogue buffer recovers vectorized b128 stores. The flat kernel is bit-exact,
spill-free and uses 128 AGPR, 256 VGPR and 44 SGPR.

It does not preserve throughput. P50 is 1.0954 ms versus 0.8443 ms for
four-wave v9, a 29.7% regression. Dynamic MFMA work and vectorized global
stores are equal, but the eight-wave layout executes 1.5x as many transposed
LDS reads, and two waves share each SIMD's MFMA issue slots. It clears the
register gate but fails the 5% compute gate, so it remains source-only and is
not embedded into the mega-kernel.

Historical numbers from patched Triton are not accepted as candidate
evidence.

Replacing the control's explicit wait assembly with the tutorial's
high-level `async_copy.wait_group` sequence preserves the generated
`6,5,...,0` depths and measures 73.12% MFMA efficiency. The wait API is
therefore not the clean-compiler bottleneck.
