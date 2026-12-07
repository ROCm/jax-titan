# Gluon + MORI single-node FSDP Path B

Commit base: `c25cd20`. Hardware: one node with 8x MI355X. Multi-node GDA is
deferred. The gated workload is:

```bash
python -m jax_titan.trainer.train \
  --model=llama3.1-8b --parallel=fsdp \
  --microbatches=8 --microbatch_size=4 --seq_len=2048 \
  --steps=10 --data=synthetic
```

The candidate replaces one of the two repeated local
`[8192,4096].T @ [8192,14336]` gate/up weight gradients and its
reduce-scatter. It leaves `models/llama.py`, parameter/checkpoint layouts, all
other GEMMs, and all other collectives unchanged.

## Implementation

- B0 adds the complete 80-symbol `mori.ir.gluon.cco` frontend. Thread, wave,
  and block signal scopes produce 64, 2, and 1 signals, respectively, and
  reused epochs preserve payload visibility.
- B1 wraps the native-layout Gluon dW GEMM in a persistent grid-stride loop.
  The retained standalone compute plan uses 248 workers.
- B2 reserves eight mover CTAs. Compute CTAs publish completed 512-row bands;
  movers issue MORI SDMA puts from the same Gluon launch.
- B3 places the partial dW in a 256 MiB symmetric arena and performs compute,
  SDMA, waiting, and FP32 reduction in one `_dw_persistent_full_kernel`
  launch.
- B4 uses one-way mover-to-builder switching. Compute CTAs exit after
  publishing; movers and pre-reserved standby CTAs become reducers. Letting
  all 256 CTAs switch to polling reducers is invalid under RCCL overlap: it
  measured 272 ms per dW kernel because queued movers and RCCL could not make
  forward progress.

The fixed plans are:

- `aggressive`: 248 compute + 8 mover/builders.
- `balanced`: 224 compute + 8 mover/builders + 24 standby builders.
- `eco`: 192 compute + 8 mover/builders + 56 standby builders.
- `fixed`: 192 compute + 8 movers + 56 fixed reducers.

`auto` selects `eco` at a power-cap ratio of at least 0.80 (or when telemetry
is unavailable) and the forward-progress-safe `fixed` plan below 0.80.
`aggressive` and `balanced` remain explicit diagnostics. The one-launch plan
disables JAX's persistent compilation cache: the static custom-partitioning
plan is not represented in its cache key, so a different plan can otherwise
reuse the wrong executable.

## Correctness and lowering

- The CPU suite passes: 313 passed, 49 optional-dependency skips, and 48 GPU
  tests deselected. The one-GPU dW test and all eight 8-GPU MORI tests pass.
- Repeated exact-shape calls differ from native by at most `4.883e-4` in BF16.
  All paired runs have finite, tracking loss and gradient norm.
- Optimized training HLO has 25 reduce-scatters versus 26 natively. The
  scan-body contains exactly one side-effecting `triton_kernel_call_ffi` and
  no separate dW scatter, wait, or reduce call.
- Peak HBM is 26.35 GiB/device for MORI versus 26.29 GiB/device natively.

## Isolated and ATT results

Median exact-operator times are:

- Four-call correctness oracle: 1.516 ms.
- B2 persistent compute + in-kernel SDMA, separate wait/reduce: 1.486 ms.
- One-launch fixed roles: 2.262 ms.
- Correct mover-to-builder plans: 3.333 ms aggressive, 2.250 ms balanced,
  and 2.253 ms eco.

Eight-GPU ATT of the final eco kernel reports a median 28.23% hot-loop MFMA
efficiency (25.99-28.41% across seven compute-role captures; one target CU
captured no compute role). It also confirms scratch traffic from the 256-VGPR,
60-byte-scratch combined kernel. MFMA dependency, barriers, and transposed LDS
reads dominate hot-loop stall cycles. The persistent communication
architecture therefore does not remove the known native-layout `A.T @ B`
compute bottleneck.

## Three-repeat training and power gate

The median of three run-level p50s is:

- Native: 0.808 s, 0.114 J/token.
- Four-call oracle: 0.820 s, 0.115 J/token.
- Final eco one-launch: 0.858 s, 0.117 J/token.

The final speedup is `0.941x` versus native and `0.956x` versus the oracle.
Eco lowers mean GPU power from about 9.20 kW to 8.88 kW across the node and
reduces the observed PPT-throttle duty, with no thermal or PROCHOT throttle.
Its longer step nevertheless consumes about 2.5% more energy/token than
native. The performance and energy acceptance gates fail, so `mori_gluon`
remains explicit opt-in.

Artifacts:

- HLO: `${JAX_TITAN_ROOT}/dumps/pathb-final-v3-hlo`.
- ATT: `${JAX_TITAN_ROOT}/profiles/pathb-final-att-eco`.
- Paired runs:
  `${JAX_TITAN_ROOT}/runs/pathb-final-{native,oracle}-{1,2,3}-20261202`
  and `${JAX_TITAN_ROOT}/runs/pathb-final-eco-{2,3}-20261202`, with
  `pathb-final-eco-eval-20261202` as eco repeat 1.

The JAX-Titan-owned B2 production-category follow-up is recorded in
[`../2026-12-07/production_wgrad_paragon.md`](../2026-12-07/production_wgrad_paragon.md).
