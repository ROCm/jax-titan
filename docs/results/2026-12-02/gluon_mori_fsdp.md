# Gluon + MORI FSDP gate-gradient experiment

Commit base: `c25cd20`. Hardware: one node with 8x MI355X. Workload:

```bash
python -m jax_titan.trainer.train \
  --model=llama3.1-8b --parallel=fsdp \
  --microbatches=8 --microbatch_size=4 --seq_len=2048 \
  --steps=10 --data=synthetic
```

The candidate replaces one of the two repeated
`[8192,4096].T @ [8192,14336]` gate/up weight gradients. It uses a
native-layout Gluon BF16 GEMM, MORI CCO SDMA to push each K-row band, and a
256-block FP32 local reducer. All other GEMMs and collectives remain native.

## Correctness and lowering

- Two consecutive exact-shape calls passed on eight GPUs. Maximum absolute
  BF16 difference from native was `4.883e-4`.
- Loss and gradient norms track native over every paired training run.
- The optimized HLO contains 25 reduce-scatter instructions, versus 26 for
  native. The removed instruction is the scan-body gate-gradient
  reduce-scatter, so it accounts for 32 launches per step.
- The replacement lowers to four side-effect-ordered custom calls in the scan
  body: Gluon GEMM, SDMA push, arrival wait, and local reduction.
- Peak HBM remained 26.3 GiB/device except one fused repeat at 26.4 GiB; the
  fixed CCO arena is 128 MiB/device.

## Performance gate

Native steady p50 repeats were 0.799, 0.807 and 0.806 seconds. Fused repeats
were 0.820, 0.818 and 0.821 seconds. The medians are therefore:

- Native: 0.806 seconds.
- Gluon + MORI: 0.820 seconds.
- Speedup: 0.983x (1.7% regression).

Median GPU energy was 0.114 J/token native and 0.115 J/token fused. The
performance and power gates did not pass, so `mori_gluon` remains explicit
opt-in and is not a default policy.

## ATT finding

The best native-layout dW reconstruction uses a 256x256x64 register-pipelined
Gluon variant and takes about 1.08 ms locally. ATT attributes the remaining
gap to LDS synchronization for the two transposed operands:

- Four-wave v9 reconstruction: 33.7% hot-loop MFMA efficiency.
- Register-pipelined reconstruction: 20.7% hot-loop MFMA efficiency.

Pretranspose, 128-wide tiles, K32/K128, Split-K, direct-register, L2 grouping,
LDS swizzles and one-/two-buffer variants did not beat the retained kernel.
The operator is correct and removes RCCL, but it cannot pass the end-to-end
gate until the Gluon `A.T @ B` kernel closes this compute gap.

Raw run directories are under `${JAX_TITAN_ROOT}/runs/`:
`gluon-mori-fsdp-baseline-20261202`, `mori-gluon-10step-20261202`,
`mori-gate-{native,fused}-{2,3}-20261202`. ATT captures are
`att-mori-dw-atb` and `att-mori-dw-register` in the investigation archive.
