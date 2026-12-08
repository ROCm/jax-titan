#!/usr/bin/env python3
"""Benchmarks experimental high-level-v9 B2 against hipBLASLt+RCCL."""

import argparse
import json
import os
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan import parallel
from jax_titan.ops.kernels.gluon_mori.experimental import b2_intra_v9
from jax_titan.ops.kernels.gluon_mori.experimental import km_kn_v1
from jax_titan.ops.providers import mori


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--iters", type=int, default=20)
  parser.add_argument("--seed", type=int, default=11)
  parser.add_argument(
      "--compute", choices=("persistent", "flat"), default="persistent"
  )
  parser.add_argument("--json", default="")
  args = parser.parse_args()
  if args.iters <= 0:
    parser.error("--iters must be positive")

  km_kn_v1.require_clean_triton()
  os.environ.setdefault("MORI_ENABLE_SDMA", "1")
  devices = jax.devices()[:8]
  if len(devices) != 8:
    raise RuntimeError(f"B2 gate requires 8 devices, got {len(devices)}")
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(8, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
  )
  runtime = mori.Runtime.create(
      devices,
      mesh,
      arena_bytes=b2_intra_v9.PROBLEM.arena_bytes,
  )
  try:
    key_a, key_b = jax.random.split(jax.random.key(args.seed))
    a = jax.jit(
        lambda: jax.random.uniform(
            key_a,
            (b2_intra_v9.PROBLEM.global_k, b2_intra_v9.PROBLEM.m),
            jnp.bfloat16,
            minval=-0.01,
            maxval=0.01,
        ),
        out_shardings=sharding,
    )()
    b = jax.jit(
        lambda: jax.random.uniform(
            key_b,
            (b2_intra_v9.PROBLEM.global_k, b2_intra_v9.PROBLEM.n),
            jnp.bfloat16,
            minval=-0.01,
            maxval=0.01,
        ),
        out_shardings=sharding,
    )()
    candidate_function = (
        b2_intra_v9.reduce_scatter_flat
        if args.compute == "flat"
        else b2_intra_v9.reduce_scatter
    )
    candidate = jax.jit(
        candidate_function,
        out_shardings=sharding,
    ).lower(a, b, runtime.packet).compile()
    native = jax.jit(
        jax.shard_map(
            lambda local_a, local_b: jax.lax.psum_scatter(
                local_a.T @ local_b,
                parallel.DATA_AXIS,
                scatter_dimension=0,
                tiled=True,
            ),
            mesh=mesh,
            in_specs=(
                jax.sharding.PartitionSpec(parallel.DATA_AXIS, None),
                jax.sharding.PartitionSpec(parallel.DATA_AXIS, None),
            ),
            out_specs=jax.sharding.PartitionSpec(
                parallel.DATA_AXIS, None
            ),
            check_vma=False,
        ),
        out_shardings=sharding,
    ).lower(a, b).compile()
    actual = jax.block_until_ready(candidate(a, b, runtime.packet))
    expected = jax.block_until_ready(native(a, b))
    actual_f32 = actual.astype(jnp.float32)
    expected_f32 = expected.astype(jnp.float32)
    rel_l2 = float(
        jnp.linalg.norm(actual_f32 - expected_f32)
        / jnp.linalg.norm(expected_f32)
    )
    max_abs = float(jnp.max(jnp.abs(actual_f32 - expected_f32)))

    functions = {"candidate": candidate, "native": native}
    times = {name: [] for name in functions}
    positions = {
        name: {"first": [], "second": []} for name in functions
    }
    for iteration in range(args.iters):
      order = (
          ("candidate", "native")
          if iteration % 2 == 0
          else ("native", "candidate")
      )
      for position, name in enumerate(order):
        start = time.perf_counter()
        if name == "candidate":
          jax.block_until_ready(functions[name](a, b, runtime.packet))
        else:
          jax.block_until_ready(functions[name](a, b))
        elapsed = time.perf_counter() - start
        times[name].append(elapsed)
        positions[name][
            "first" if position == 0 else "second"
        ].append(elapsed)

    report = {
        name: {
            "p50_ms": float(np.median(values) * 1e3),
            "p95_ms": float(np.quantile(values, 0.95) * 1e3),
            "first_p50_ms": float(
                np.median(positions[name]["first"]) * 1e3
            ),
            "second_p50_ms": float(
                np.median(positions[name]["second"]) * 1e3
            ),
        }
        for name, values in times.items()
    }
    report["speedup"] = (
        report["native"]["p50_ms"] / report["candidate"]["p50_ms"]
    )
    report["rel_l2"] = rel_l2
    report["max_abs"] = max_abs
    report["fingerprint"] = (
        f"{b2_intra_v9.FINGERPRINT}:compute_grid={args.compute}"
    )
    report["candidate_custom_calls"] = candidate.as_text().count(
        'custom_call_target="triton_kernel_call_ffi"'
    )
    print(json.dumps(report, indent=2), flush=True)
    if args.json:
      pathlib.Path(args.json).write_text(
          json.dumps(report, indent=1) + "\n"
      )
  finally:
    runtime.close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
