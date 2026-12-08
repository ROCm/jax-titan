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
persistent compute+SDMA launch near 1.044 ms, so the flat 0.84 ms GEMM saving
does not survive the 248-worker persistent schedule on cold operands. A
mover-first one-CTA-per-tile grid is worse at `0.8621x`.

Isolated GEMM geometry disproves persistent-loop overhead as the cause:

- Flat 896-workgroup high-level v9: 0.8426 ms.
- Flat 896-workgroup production inter-wave: 1.0949 ms (`1.2994x` v9 lead).
- Persistent 248-workgroup high-level v9: 0.8403 ms.
- Persistent 248-workgroup production inter-wave: 1.0930 ms (`1.3008x` lead).

The v9 GEMM keeps its throughput under B2's 248-worker geometry. The lost
operator gain occurs only when compute and SDMA movers share one kernel, where
kernel completion includes mover waits and communication.

A direct same-process comparison of the two complete B2 variants measures:

- Intra-v9 B2: 1.4992 ms.
- Production inter-wave B2: 1.5066 ms.
- Intra-v9 speedup: `1.0049x`, below the `1.01x` gate.

The slowest-rank kernel trace does show the expected device-side improvement:
the persistent compute+SDMA span falls from about 1.2664 to 1.0612 ms, wait
falls from 0.0565 to 0.0402 ms, and reduce remains 0.0664-0.0667 ms. The
roughly 0.22 ms device-kernel saving is mostly replaced by launch/runtime gaps
outside the traced kernels in this standalone three-custom-call executable.

Historical numbers from patched Triton are not accepted as candidate
evidence.

Replacing the control's explicit wait assembly with the tutorial's
high-level `async_copy.wait_group` sequence preserves the generated
`6,5,...,0` depths and measures 73.12% MFMA efficiency. The wait API is
therefore not the clean-compiler bottleneck.
