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

Historical numbers from patched Triton are not accepted as candidate
evidence.
