#!/usr/bin/env python3
"""Benchmarks isolated native ``KM,KN`` Gluon weight-gradient candidates."""

import argparse
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan.ops.kernels.gluon_mori.experimental import km_kn_v1


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--backend",
      choices=(
          "v9",
          "highlevel-v9",
          "highlevel-v9-persistent",
          "b2-inter-flat",
          "b2-inter-persistent",
          "wide-v4",
          "native",
          "compare-flat",
          "compare-persistent",
      ),
      default="wide-v4",
  )
  parser.add_argument("--layout_variant", type=int, default=0)
  parser.add_argument("--iters", type=int, default=100)
  parser.add_argument("--sets", type=int, default=4)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--json", default="")
  args = parser.parse_args()
  if args.iters <= 0 or args.sets <= 0:
    parser.error("--iters and --sets must be positive")

  compiler = km_kn_v1.require_clean_triton()
  jax.config.update("jax_enable_compilation_cache", False)
  keys = jax.random.split(jax.random.key(args.seed), 2 * args.sets)
  operands = tuple(
      (
          jax.random.uniform(
              keys[2 * index],
              (km_kn_v1.K, km_kn_v1.M),
              jnp.bfloat16,
              minval=-0.25,
              maxval=0.25,
          ),
          jax.random.uniform(
              keys[2 * index + 1],
              (km_kn_v1.K, km_kn_v1.N),
              jnp.bfloat16,
              minval=-0.25,
              maxval=0.25,
          ),
      )
      for index in range(args.sets)
  )
  functions = {
      "v9": km_kn_v1.native_v9_local,
      "highlevel-v9": km_kn_v1.highlevel_v9_local,
      "highlevel-v9-persistent": km_kn_v1.highlevel_v9_persistent_local,
      "b2-inter-flat": km_kn_v1.b2_inter_wave_flat_local,
      "b2-inter-persistent": km_kn_v1.b2_inter_wave_persistent_local,
      "wide-v4": lambda a, b: km_kn_v1.wide_v4_local(
          a, b, args.layout_variant
      ),
      "native": lambda a, b: a.T @ b,
  }
  if args.backend == "compare-flat":
    names = ("highlevel-v9", "b2-inter-flat")
  elif args.backend == "compare-persistent":
    names = ("highlevel-v9-persistent", "b2-inter-persistent")
  elif args.backend == "native":
    names = ("native",)
  else:
    names = (args.backend, "native")

  compiled = {name: jax.jit(functions[name]) for name in names}
  outputs = {}
  for name, function in compiled.items():
    for index, (a, b) in enumerate(operands):
      output = jax.block_until_ready(function(a, b))
      if index == 0:
        outputs[name] = output

  times = {name: [] for name in names}
  positions = {
      name: {"first": [], "second": []} for name in names
  }
  for iteration in range(args.iters):
    order = names if iteration % 2 == 0 else tuple(reversed(names))
    a, b = operands[iteration % args.sets]
    for position, name in enumerate(order):
      start = time.perf_counter()
      jax.block_until_ready(compiled[name](a, b))
      elapsed = time.perf_counter() - start
      times[name].append(elapsed)
      positions[name]["first" if position == 0 else "second"].append(
          elapsed
      )

  report = {}
  for name in names:
    report[name] = {
        "p50_ms": float(np.median(times[name]) * 1e3),
        "p95_ms": float(np.quantile(times[name], 0.95) * 1e3),
        "first_p50_ms": (
            float(np.median(positions[name]["first"]) * 1e3)
            if positions[name]["first"]
            else None
        ),
        "second_p50_ms": (
            float(np.median(positions[name]["second"]) * 1e3)
            if positions[name]["second"]
            else None
        ),
    }

  reference = outputs.get("native")
  if reference is None:
    a, b = operands[0]
    reference = jax.block_until_ready(jax.jit(functions["native"])(a, b))
  reference = reference.astype(jnp.float32)
  for name in names:
    if name == "native":
      continue
    actual = outputs[name].astype(jnp.float32)
    report[name]["rel_l2"] = float(
        jnp.linalg.norm(actual - reference) / jnp.linalg.norm(reference)
    )
    report[name]["max_abs"] = float(
        jnp.max(jnp.abs(actual - reference))
    )

  for name in names:
    position_parts = []
    for position in ("first", "second"):
      value = report[name][f"{position}_p50_ms"]
      if value is not None:
        position_parts.append(f"{position} {value:.4f} ms")
    position_text = f", {', '.join(position_parts)}" if position_parts else ""
    print(
        f"{name}: median {report[name]['p50_ms']:.4f} ms, "
        f"p95 {report[name]['p95_ms']:.4f} ms"
        f"{position_text}",
        flush=True,
    )
  compared, control = names[0], names[-1]
  if compared != control:
    speedup = report[control]["p50_ms"] / report[compared]["p50_ms"]
    report["speedup"] = speedup
    print(f"{compared} vs {control}: {speedup:.4f}x", flush=True)
  print(f"fingerprint: {km_kn_v1.FINGERPRINT}", flush=True)
  print(f"triton: {compiler}", flush=True)
  report["fingerprint"] = km_kn_v1.FINGERPRINT
  report["triton"] = {
      "revision": km_kn_v1.PURE_TRITON_REV,
      "path": compiler,
  }

  if args.json:
    pathlib.Path(args.json).write_text(
        json.dumps(report, indent=1) + "\n"
    )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
