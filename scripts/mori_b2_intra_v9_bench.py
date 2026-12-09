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
from jax_titan.ops.kernels.gluon_mori import wgrad
from jax_titan.ops.kernels.gluon_mori.experimental import b2_intra_v9
from jax_titan.ops.kernels.gluon_mori.experimental import km_kn_v1
from jax_titan.ops.providers import mori


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--iters", type=int, default=20)
  parser.add_argument("--correctness_repeats", type=int, default=1)
  parser.add_argument("--seed", type=int, default=11)
  parser.add_argument(
      "--compute", choices=("persistent", "flat"), default="persistent"
  )
  parser.add_argument(
      "--candidate",
      choices=(
          "intra-v9",
          "two-launch-v9",
          "epilogue-sdma-v9",
          "epilogue-drain-v9",
          "epilogue-hybrid-v9",
          "epilogue-hybrid-drain-v9",
          "split-stream-v9",
          "one-launch-v9",
          "tile-stream-v9",
          "oracle-v9",
          "production",
          "compare",
      ),
      default="intra-v9",
  )
  parser.add_argument("--json", default="")
  parser.add_argument("--hlo", default="")
  args = parser.parse_args()
  if args.iters <= 0:
    parser.error("--iters must be positive")
  if args.correctness_repeats <= 0:
    parser.error("--correctness_repeats must be positive")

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
      arena_bytes=(
          b2_intra_v9.ONE_ARENA_BYTES
          if args.candidate in ("one-launch-v9", "tile-stream-v9")
          else b2_intra_v9.PROBLEM.arena_bytes
      ),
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
    if args.candidate in (
        "one-launch-v9",
        "two-launch-v9",
        "epilogue-sdma-v9",
        "epilogue-drain-v9",
        "epilogue-hybrid-v9",
        "epilogue-hybrid-drain-v9",
        "split-stream-v9",
        "tile-stream-v9",
        "oracle-v9",
        "production",
        "compare",
    ):
      if args.compute != "persistent":
        parser.error(
            "one-launch/tile-stream/oracle/production support only "
            "persistent compute"
        )
    intra_function = (
        b2_intra_v9.reduce_scatter_flat
        if args.compute == "flat"
        else b2_intra_v9.reduce_scatter
    )
    if args.candidate == "compare":
      candidate_functions = {
          "intra-v9": intra_function,
          "production": wgrad.reduce_scatter,
      }
    else:
      if args.candidate == "production":
        candidate_function = wgrad.reduce_scatter
      elif args.candidate == "oracle-v9":
        candidate_function = b2_intra_v9.reduce_scatter_oracle
      elif args.candidate == "one-launch-v9":
        candidate_function = b2_intra_v9.reduce_scatter_one_launch
      elif args.candidate == "two-launch-v9":
        candidate_function = b2_intra_v9.reduce_scatter_two_launch
      elif args.candidate == "epilogue-sdma-v9":
        candidate_function = b2_intra_v9.reduce_scatter_epilogue_sdma
      elif args.candidate == "epilogue-drain-v9":
        candidate_function = b2_intra_v9.reduce_scatter_epilogue_drain
      elif args.candidate == "epilogue-hybrid-v9":
        candidate_function = b2_intra_v9.reduce_scatter_epilogue_hybrid
      elif args.candidate == "epilogue-hybrid-drain-v9":
        candidate_function = (
            b2_intra_v9.reduce_scatter_epilogue_hybrid_drain
        )
      elif args.candidate == "split-stream-v9":
        candidate_function = b2_intra_v9.reduce_scatter_split_stream
      elif args.candidate == "tile-stream-v9":
        candidate_function = b2_intra_v9.reduce_scatter_tile_stream
      else:
        candidate_function = intra_function
      if (
          args.candidate
          in (
              "one-launch-v9",
              "two-launch-v9",
              "epilogue-sdma-v9",
              "epilogue-drain-v9",
          )
          and (stream := os.environ.get("JAX_TITAN_MORI_STREAM"))
      ):
        from jax.experimental.compute_on import compute_on  # pylint: disable=g-import-not-at-top

        candidate_function = compute_on(
            candidate_function,
            compute_type=f"gpu_stream:{stream}",
            out_memory_spaces=jax.memory.Space.Device,
        )
      candidate_functions = {"candidate": candidate_function}
    candidates = {
        name: jax.jit(
            function,
            out_shardings=sharding,
        ).lower(a, b, runtime.packet).compile()
        for name, function in candidate_functions.items()
    }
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
    if args.hlo:
      hlo = "\n\n".join(
          f"===== {name} =====\n{candidate.as_text()}"
          for name, candidate in candidates.items()
      )
      pathlib.Path(args.hlo).write_text(hlo)
    expected = jax.block_until_ready(native(a, b))
    expected_f32 = expected.astype(jnp.float32)
    errors = {}
    for name, candidate in candidates.items():
      rel_l2 = []
      max_abs = []
      for _ in range(args.correctness_repeats):
        actual = jax.block_until_ready(candidate(a, b, runtime.packet))
        actual_f32 = actual.astype(jnp.float32)
        rel_l2.append(
            float(
                jnp.linalg.norm(actual_f32 - expected_f32)
                / jnp.linalg.norm(expected_f32)
            )
        )
        max_abs.append(
            float(jnp.max(jnp.abs(actual_f32 - expected_f32)))
        )
      errors[name] = {
          "rel_l2": max(rel_l2),
          "max_abs": max(max_abs),
          "repeats": args.correctness_repeats,
      }

    functions = (
        candidates
        if args.candidate == "compare"
        else {"candidate": candidates["candidate"], "native": native}
    )
    times = {name: [] for name in functions}
    positions = {
        name: {"first": [], "second": []} for name in functions
    }
    for iteration in range(args.iters):
      base_order = tuple(functions)
      order = (
          base_order if iteration % 2 == 0 else tuple(reversed(base_order))
      )
      for position, name in enumerate(order):
        start = time.perf_counter()
        if name == "native":
          jax.block_until_ready(functions[name](a, b))
        else:
          jax.block_until_ready(functions[name](a, b, runtime.packet))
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
    if args.candidate == "compare":
      report["speedup"] = (
          report["production"]["p50_ms"]
          / report["intra-v9"]["p50_ms"]
      )
      report["fingerprint"] = (
          f"{b2_intra_v9.FINGERPRINT}:candidate=compare:"
          f"compute_grid={args.compute}"
      )
    else:
      report["speedup"] = (
          report["native"]["p50_ms"] / report["candidate"]["p50_ms"]
      )
      base_fingerprint = (
          wgrad.GATE_UP_B2.fingerprint
          if args.candidate == "production"
          else (
              f"{b2_intra_v9.FINGERPRINT}:oracle4"
              if args.candidate == "oracle-v9"
              else (
                  (
                      b2_intra_v9.ONE_FINGERPRINT
                      if args.candidate == "one-launch-v9"
                      else (
                          b2_intra_v9.TWO_LAUNCH_FINGERPRINT
                          if args.candidate == "two-launch-v9"
                          else (
                              b2_intra_v9.EPILOGUE_FINGERPRINT
                              if args.candidate == "epilogue-sdma-v9"
                              else (
                                  b2_intra_v9.EPILOGUE_DRAIN_FINGERPRINT
                                  if args.candidate == "epilogue-drain-v9"
                                  else (
                                      b2_intra_v9.EPILOGUE_HYBRID_FINGERPRINT
                                      if args.candidate == "epilogue-hybrid-v9"
                                      else (
                                          b2_intra_v9.EPILOGUE_HYBRID_DRAIN_FINGERPRINT
                                          if args.candidate
                                          == "epilogue-hybrid-drain-v9"
                                          else (
                                              b2_intra_v9.SPLIT_FINGERPRINT
                                              if args.candidate
                                              == "split-stream-v9"
                                              else b2_intra_v9.STREAM_FINGERPRINT
                                          )
                                      )
                                  )
                              )
                          )
                      )
                  )
                  if args.candidate
                  in (
                      "one-launch-v9",
                      "two-launch-v9",
                      "epilogue-sdma-v9",
                      "epilogue-drain-v9",
                      "epilogue-hybrid-v9",
                      "epilogue-hybrid-drain-v9",
                      "split-stream-v9",
                      "tile-stream-v9",
                  )
                  else b2_intra_v9.FINGERPRINT
              )
          )
      )
      report["fingerprint"] = (
          f"{base_fingerprint}:candidate={args.candidate}:"
          f"compute_grid={args.compute}"
      )
    report["errors"] = errors
    report["custom_calls"] = {
        name: candidate.as_text().count(
            'custom_call_target="triton_kernel_call_ffi"'
        )
        for name, candidate in candidates.items()
    }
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
