#!/usr/bin/env python3
"""Times the mori_gluon gate-weight gradient against hipBLASLt and RCCL.

On one node of 8 gfx950 GPUs, runs the Gluon GEMM with MORI SDMA
reduce-scatter and XLA's GEMM with RCCL reduce-scatter on the same random BF16
operands, reports each one's error against an FP32 reference, then times both,
alternating their order, and prints the result as JSON.
"""

import argparse
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan import parallel
from jax_titan.ops.kernels.gluon_mori import wgrad
from jax_titan.ops.providers import mori


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--iters", type=int, default=20)
  parser.add_argument("--correctness_repeats", type=int, default=3)
  parser.add_argument("--seed", type=int, default=11)
  parser.add_argument("--json", default="", help="Also write the result here.")
  parser.add_argument("--hlo", default="", help="Write the compiled mori_gluon HLO here.")
  args = parser.parse_args()
  if args.iters <= 0 or args.correctness_repeats <= 0:
    parser.error("--iters and --correctness_repeats must be positive")

  # custom_partitioning compiles the kernels inside XLA's partitioner, so
  # JAX's persistent-cache key does not cover them.
  jax.config.update("jax_enable_compilation_cache", False)
  devices = jax.devices()[:8]
  if len(devices) != 8:
    raise RuntimeError(f"mori_gluon needs 8 devices, got {len(devices)}")
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(8, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  rows = jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
  sharding = jax.sharding.NamedSharding(mesh, rows)
  problem = wgrad.GATE_UP
  runtime = mori.Runtime.create(devices, mesh)
  try:
    key_a, key_b = jax.random.split(jax.random.key(args.seed))

    def operand(key, columns):
      return jax.jit(
          lambda: jax.random.uniform(
              key, (problem.global_k, columns), jnp.bfloat16,
              minval=-0.01, maxval=0.01),
          out_shardings=sharding,
      )()

    a = operand(key_a, problem.m)
    b = operand(key_b, problem.n)

    def reduce_scatter(dtype):
      return jax.jit(
          jax.shard_map(
              lambda local_a, local_b: jax.lax.psum_scatter(
                  local_a.astype(dtype).T @ local_b.astype(dtype),
                  parallel.DATA_AXIS,
                  scatter_dimension=0,
                  tiled=True,
              ),
              mesh=mesh,
              in_specs=(rows, rows),
              out_specs=rows,
              check_vma=False,
          ),
          out_shardings=sharding,
      ).lower(a, b).compile()

    candidate = jax.jit(
        wgrad.reduce_scatter, out_shardings=sharding
    ).lower(a, b, runtime.packet).compile()
    native = reduce_scatter(jnp.bfloat16)
    if args.hlo:
      pathlib.Path(args.hlo).write_text(candidate.as_text())

    expected = jax.block_until_ready(reduce_scatter(jnp.float32)(a, b))

    def error(actual):
      actual = actual.astype(jnp.float32)
      return (
          float(jnp.linalg.norm(actual - expected) / jnp.linalg.norm(expected)),
          float(jnp.max(jnp.abs(actual - expected))),
      )

    repeats = [
        error(candidate(a, b, runtime.packet))
        for _ in range(args.correctness_repeats)
    ]
    errors = {
        "mori_gluon": tuple(max(values) for values in zip(*repeats)),
        "native": error(native(a, b)),
    }

    functions = {
        "mori_gluon": lambda: candidate(a, b, runtime.packet),
        "native": lambda: native(a, b),
    }
    times = {name: [] for name in functions}
    for iteration in range(args.iters):
      order = list(functions) if iteration % 2 == 0 else list(reversed(functions))
      for name in order:
        start = time.perf_counter()
        jax.block_until_ready(functions[name]())
        times[name].append(time.perf_counter() - start)

    report = {
        name: {
            "p50_ms": float(np.median(values) * 1e3),
            "p95_ms": float(np.quantile(values, 0.95) * 1e3),
        }
        for name, values in times.items()
    }
    report["speedup"] = report["native"]["p50_ms"] / report["mori_gluon"]["p50_ms"]
    report["errors_vs_fp32"] = {
        name: {"rel_l2": rel_l2, "max_abs": max_abs}
        for name, (rel_l2, max_abs) in errors.items()
    }
    report["correctness_repeats"] = args.correctness_repeats
    report["custom_calls"] = candidate.as_text().count(
        'custom_call_target="triton_kernel_call_ffi"')
    print(json.dumps(report, indent=2), flush=True)
    if args.json:
      pathlib.Path(args.json).write_text(json.dumps(report, indent=1) + "\n")
  finally:
    runtime.close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
