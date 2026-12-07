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


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--backend",
      choices=(
          "both",
          "production",
          "gluon",
          "persistent",
          "native",
      ),
      default="production",
  )
  parser.add_argument("--workers", type=int, default=248)
  parser.add_argument("--group_size_m", type=int, default=4)
  parser.add_argument("--mfma_schedule", action="store_true")
  parser.add_argument("--allow_agpr", action="store_true")
  parser.add_argument("--iters", type=int, default=20)
  parser.add_argument("--json", default="")
  args = parser.parse_args()
  if args.backend == "both":
    jax.config.update("jax_enable_compilation_cache", False)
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
      "gluon": _mori_gluon._dw_partial,
      "persistent": functools.partial(
          _mori_gluon._dw_partial_persistent, workers=args.workers
      ),
      "native": lambda a, b: a.T @ b,
  }
  names = ("production", "native") if args.backend == "both" else (args.backend,)
  compiled = {name: jax.jit(functions[name]) for name in names}
  outputs = {
      name: jax.block_until_ready(fn(x, dy))
      for name, fn in compiled.items()
  }
  times = {name: [] for name in names}
  for iteration in range(args.iters):
    order = names if iteration % 2 == 0 else tuple(reversed(names))
    for name in order:
      start = time.perf_counter()
      jax.block_until_ready(compiled[name](x, dy))
      times[name].append(time.perf_counter() - start)
  report = {
      name: {
          "p50_ms": float(np.median(times[name]) * 1e3),
          "p95_ms": float(np.quantile(times[name], 0.95) * 1e3),
      }
      for name in names
  }
  if args.backend == "both":
    reference = outputs["native"].astype(jnp.float32)
    actual = outputs["production"].astype(jnp.float32)
    report["production"]["rel_l2"] = float(
        jnp.linalg.norm(actual - reference) / jnp.linalg.norm(reference)
    )
    report["production"]["max_abs"] = float(
        jnp.max(jnp.abs(actual - reference))
    )
    report["speedup"] = (
        report["native"]["p50_ms"] / report["production"]["p50_ms"]
    )
  for name in names:
    print(
        f"{name}: median {report[name]['p50_ms']:.4f} ms, "
        f"p95 {report[name]['p95_ms']:.4f} ms",
        flush=True,
    )
  if args.backend == "both":
    print(
        f"speedup {report['speedup']:.4f}x, "
        f"rel_l2={report['production']['rel_l2']:.3e}, "
        f"max_abs={report['production']['max_abs']:.3e}",
        flush=True,
    )
  if args.json:
    pathlib.Path(args.json).write_text(json.dumps(report, indent=1) + "\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
