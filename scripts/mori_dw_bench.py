#!/usr/bin/env python3
"""Benchmarks the local Gluon gate-weight gradient used by mori_gluon."""

import argparse
import functools
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan.ops.providers import _mori_gluon
from jax_titan.ops.kernels.gluon_mori import wgrad
from jax_titan.ops.kernels.gluon_mori.experimental import km_kn_v1
from jax_titan.ops.kernels.gluon_mori.experimental import native_v9_n128
from jax_titan.ops.kernels.gluon_mori.experimental import native_v9_w8


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--backend",
      choices=(
          "both",
          "production",
          "async",
          "async-flat",
          "intra",
          "intra-full",
          "intra-full-persistent",
          "intra-readable",
          "intra-wide",
          "intra-persistent",
          "intra-n128",
          "intra-highlevel",
          "intra-w8",
          "intra-w8-flat",
          "compare-async",
          "compare-persistent",
          "compare-intra-async",
          "compare-intra-production",
          "compare-readable-wide",
          "compare-full-wide",
          "compare-full-persistent",
          "compare-n128-full",
          "compare-n128-highlevel",
          "compare-w8-highlevel",
          "gluon",
          "persistent",
          "native",
      ),
      default="production",
  )
  parser.add_argument("--workers", type=int, default=248)
  parser.add_argument("--group_size_m", type=int, default=4)
  parser.add_argument("--wide_variant", type=int, default=0)
  parser.add_argument("--mfma_schedule", action="store_true")
  parser.add_argument("--allow_agpr", action="store_true")
  parser.add_argument("--iters", type=int, default=20)
  parser.add_argument("--random", action="store_true")
  parser.add_argument("--json", default="")
  args = parser.parse_args()
  if args.backend in (
      "both",
      "async",
      "async-flat",
      "intra",
      "intra-full",
      "intra-full-persistent",
      "intra-readable",
      "intra-wide",
      "intra-persistent",
      "intra-n128",
      "intra-highlevel",
      "intra-w8",
      "intra-w8-flat",
      "compare-async",
      "compare-persistent",
      "compare-intra-async",
      "compare-intra-production",
      "compare-readable-wide",
      "compare-full-wide",
      "compare-full-persistent",
      "compare-n128-full",
      "compare-n128-highlevel",
      "compare-w8-highlevel",
  ):
    jax.config.update("jax_enable_compilation_cache", False)
  if args.random:
    key_x, key_dy = jax.random.split(jax.random.key(0))
    x = jax.random.uniform(
        key_x, (8192, 4096), jnp.bfloat16, minval=-0.25, maxval=0.25
    )
    dy = jax.random.uniform(
        key_dy, (8192, 14336), jnp.bfloat16, minval=-0.25, maxval=0.25
    )
  else:
    x = jnp.full((8192, 4096), 0.001, jnp.bfloat16)
    dy = jnp.full((8192, 14336), 0.001, jnp.bfloat16)
  production = wgrad.Category(
      problem=wgrad.GATE_UP,
      plan=wgrad.Plan(
          name="tune",
          workers=args.workers,
          group_size_m=args.group_size_m,
          mfma_schedule=args.mfma_schedule,
          forbid_agpr=not args.allow_agpr,
      ),
  )
  functions = {
      "production": functools.partial(
          wgrad.partial_local, category=production
      ),
      "async": functools.partial(
          wgrad.partial_async_local, category=production
      ),
      "async-flat": functools.partial(
          wgrad.partial_async_flat_local, category=production
      ),
      "intra": functools.partial(
          wgrad.partial_intra_flat_local, category=production
      ),
      "intra-full": functools.partial(
          wgrad.partial_intra_full_local, category=production
      ),
      "intra-full-persistent": functools.partial(
          wgrad.partial_intra_full_persistent_local, category=production
      ),
      "intra-readable": functools.partial(
          wgrad.partial_intra_readable_local, category=production
      ),
      "intra-wide": functools.partial(
          wgrad.partial_intra_wide_local,
          category=production,
          layout_variant=args.wide_variant,
      ),
      "intra-persistent": functools.partial(
          wgrad.partial_intra_local, category=production
      ),
      "intra-n128": native_v9_n128.local,
      "intra-highlevel": km_kn_v1.highlevel_v9_persistent_local,
      "intra-w8": native_v9_w8.local,
      "intra-w8-flat": native_v9_w8.local_flat,
      "gluon": _mori_gluon._dw_partial,
      "persistent": functools.partial(
          _mori_gluon._dw_partial_persistent, workers=args.workers
      ),
      "native": lambda a, b: a.T @ b,
  }
  if args.backend == "compare-async":
    candidates = ("async-flat", "production")
  elif args.backend == "compare-persistent":
    candidates = ("async", "production")
  elif args.backend == "compare-intra-async":
    candidates = ("intra", "async-flat")
  elif args.backend == "compare-intra-production":
    candidates = ("intra", "production")
  elif args.backend == "compare-readable-wide":
    candidates = ("intra-readable", "intra-wide")
  elif args.backend == "compare-full-wide":
    candidates = ("intra-full", "intra-wide")
  elif args.backend == "compare-full-persistent":
    candidates = ("intra-full-persistent", "intra-full")
  elif args.backend == "compare-n128-full":
    candidates = ("intra-n128", "intra-full-persistent")
  elif args.backend == "compare-n128-highlevel":
    candidates = ("intra-n128", "intra-highlevel")
  elif args.backend == "compare-w8-highlevel":
    candidates = ("intra-w8-flat", "intra-highlevel")
  elif args.backend == "both":
    candidates = ("production",)
  elif args.backend in (
      "async",
      "async-flat",
      "intra",
      "intra-full",
      "intra-full-persistent",
      "intra-readable",
      "intra-wide",
      "intra-persistent",
      "intra-n128",
      "intra-highlevel",
      "intra-w8",
      "intra-w8-flat",
  ):
    candidates = (args.backend,)
  else:
    candidates = ()
  paired_control = args.backend.startswith("compare-")
  names = (
      candidates if paired_control
      else candidates + ("native",) if candidates
      else (args.backend,)
  )
  compile_names = names + (("native",) if paired_control else ())
  compiled = {name: jax.jit(functions[name]) for name in compile_names}
  outputs = {
      name: jax.block_until_ready(fn(x, dy))
      for name, fn in compiled.items()
  }
  times = {name: [] for name in names}
  position_times = {
      name: {"first": [], "second": []} for name in names
  }
  for iteration in range(args.iters):
    order = names if iteration % 2 == 0 else tuple(reversed(names))
    for position, name in enumerate(order):
      start = time.perf_counter()
      jax.block_until_ready(compiled[name](x, dy))
      elapsed = time.perf_counter() - start
      times[name].append(elapsed)
      position_name = "first" if position == 0 else "second"
      position_times[name][position_name].append(elapsed)
  report = {
      name: {
          "p50_ms": float(np.median(times[name]) * 1e3),
          "p95_ms": float(np.quantile(times[name], 0.95) * 1e3),
          "first_p50_ms": (
              float(np.median(position_times[name]["first"]) * 1e3)
              if position_times[name]["first"]
              else None
          ),
          "second_p50_ms": (
              float(np.median(position_times[name]["second"]) * 1e3)
              if position_times[name]["second"]
              else None
          ),
      }
      for name in names
  }
  if candidates:
    reference = outputs["native"].astype(jnp.float32)
    for candidate in candidates:
      actual = outputs[candidate].astype(jnp.float32)
      report[candidate]["rel_l2"] = float(
          jnp.linalg.norm(actual - reference) / jnp.linalg.norm(reference)
      )
      report[candidate]["max_abs"] = float(
          jnp.max(jnp.abs(actual - reference))
      )
      if "native" in report:
        report[candidate]["speedup_vs_native"] = (
            report["native"]["p50_ms"] / report[candidate]["p50_ms"]
        )
    if len(candidates) == 1 and "native" in report:
      report["speedup"] = report[candidates[0]]["speedup_vs_native"]
  for name in names:
    positions = []
    if report[name]["first_p50_ms"] is not None:
      positions.append(f"first {report[name]['first_p50_ms']:.4f} ms")
    if report[name]["second_p50_ms"] is not None:
      positions.append(f"second {report[name]['second_p50_ms']:.4f} ms")
    position_report = f", {', '.join(positions)}" if positions else ""
    print(
        f"{name}: median {report[name]['p50_ms']:.4f} ms, "
        f"p95 {report[name]['p95_ms']:.4f} ms"
        f"{position_report}",
        flush=True,
    )
  for candidate in candidates:
    speedup = (
        f"speedup {report[candidate]['speedup_vs_native']:.4f}x, "
        if "speedup_vs_native" in report[candidate]
        else ""
    )
    print(
        f"{candidate}: {speedup}"
        f"rel_l2={report[candidate]['rel_l2']:.3e}, "
        f"max_abs={report[candidate]['max_abs']:.3e}",
        flush=True,
    )
  if paired_control:
    compared, control = candidates
    print(
        f"{compared} vs {control}: speedup "
        f"{report[control]['p50_ms'] / report[compared]['p50_ms']:.4f}x",
        flush=True,
    )
  if args.json:
    pathlib.Path(args.json).write_text(json.dumps(report, indent=1) + "\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
