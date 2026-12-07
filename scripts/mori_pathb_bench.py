#!/usr/bin/env python3
"""Benchmarks sharded Gluon+MORI dW plans on one eight-GPU node."""

import argparse
import functools
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan import parallel
from jax_titan.ops.kernels.gluon_mori import wgrad
from jax_titan.ops.providers import _mori_gluon
from jax_titan.ops.providers import mori


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--backend",
      choices=(
          "both",
          "production",
          "oracle",
          "one_launch",
          "role_switch",
          "native",
      ),
      default="production",
  )
  parser.add_argument("--workers", type=int, default=224)
  parser.add_argument("--reducers", type=int, default=24)
  parser.add_argument("--reduce_block", type=int, default=1024)
  parser.add_argument("--iters", type=int, default=8)
  parser.add_argument("--json", default="")
  args = parser.parse_args()

  devices = jax.devices()
  if len(devices) != 8:
    raise RuntimeError(f"this benchmark needs 8 GPUs, got {len(devices)}")
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(8, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
  )
  arena_bytes = (
      _mori_gluon._PATHB_ARENA_BYTES
      if args.backend in ("one_launch", "role_switch")
      else wgrad.GATE_UP_B2.problem.arena_bytes
  )
  runtime = mori.Runtime.create(devices, mesh, arena_bytes=arena_bytes)
  try:
    x = jax.jit(
        lambda: (
            1.0
            + (
                jnp.arange(65536, dtype=jnp.float32)[:, None] % 17
            )
            * 0.01
            + (
                jnp.arange(4096, dtype=jnp.float32)[None, :] % 13
            )
            * 0.005
        ).astype(jnp.bfloat16)
        * jnp.asarray(0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    dy = jax.jit(
        lambda: (
            1.0
            + (
                jnp.arange(65536, dtype=jnp.float32)[:, None] % 19
            )
            * 0.01
            + (
                jnp.arange(14336, dtype=jnp.float32)[None, :] % 11
            )
            * 0.005
        ).astype(jnp.bfloat16)
        * jnp.asarray(0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    if args.backend == "both":
      functions = {
          "production": wgrad.reduce_scatter,
          "native": lambda a, b, _: a.T @ b,
      }
      compiled = {
          name: jax.jit(fn, out_shardings=sharding)
          for name, fn in functions.items()
      }
      outputs = {
          name: jax.block_until_ready(fn(x, dy, runtime.packet))
          for name, fn in compiled.items()
      }
      times = {name: [] for name in functions}
      names = tuple(functions)
      for iteration in range(args.iters):
        order = names if iteration % 2 == 0 else tuple(reversed(names))
        for name in order:
          start = time.perf_counter()
          jax.block_until_ready(compiled[name](x, dy, runtime.packet))
          times[name].append(time.perf_counter() - start)
      actual = outputs["production"].astype(jnp.float32)
      expected = outputs["native"].astype(jnp.float32)
      report = {
          name: {
              "p50_ms": float(np.median(times[name]) * 1e3),
              "p95_ms": float(np.quantile(times[name], 0.95) * 1e3),
          }
          for name in names
      }
      report["production"]["rel_l2"] = float(
          jnp.linalg.norm(actual - expected) / jnp.linalg.norm(expected)
      )
      report["production"]["max_abs"] = float(
          jnp.max(jnp.abs(actual - expected))
      )
      report["speedup"] = (
          report["native"]["p50_ms"]
          / report["production"]["p50_ms"]
      )
      for name in names:
        print(
            f"{name}: median {report[name]['p50_ms']:.4f} ms, "
            f"p95 {report[name]['p95_ms']:.4f} ms",
            flush=True,
        )
      print(f"speedup {report['speedup']:.4f}x", flush=True)
      if args.json:
        pathlib.Path(args.json).write_text(
            json.dumps(report, indent=1) + "\n"
        )
      return 0
    if args.backend == "production":
      fn = wgrad.reduce_scatter
    elif args.backend == "oracle":
      fn = _mori_gluon.dw_reduce_scatter
    elif args.backend == "one_launch":
      fn = functools.partial(
          _mori_gluon.dw_reduce_scatter_one_launch,
          workers=args.workers,
          reducers=args.reducers,
          reduce_block=args.reduce_block,
      )
    elif args.backend == "role_switch":
      fn = functools.partial(
          _mori_gluon.dw_reduce_scatter_role_switch,
          workers=args.workers,
          reduce_block=args.reduce_block,
      )
    else:
      fn = lambda a, b, _: a.T @ b
    compiled = jax.jit(fn, out_shardings=sharding)
    output = compiled(x, dy, runtime.packet)
    jax.block_until_ready(output)
    expected = jax.jit(
        jax.shard_map(
            lambda local_x, local_dy: jax.lax.psum_scatter(
                local_x.T @ local_dy,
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
            axis_names={parallel.DATA_AXIS},
        )
    )(x, dy)
    rel_l2, max_abs = jax.jit(
        lambda got, want: (
            jnp.linalg.norm(
                got.astype(jnp.float32) - want.astype(jnp.float32)
            )
            / jnp.linalg.norm(want.astype(jnp.float32)),
            jnp.max(
                jnp.abs(
                    got.astype(jnp.float32) - want.astype(jnp.float32)
                )
            ),
        )
    )(output, expected)
    times = []
    for _ in range(args.iters):
      start = time.perf_counter()
      jax.block_until_ready(compiled(x, dy, runtime.packet))
      times.append(time.perf_counter() - start)
    reducers = (
        248 - args.workers
        if args.backend == "role_switch"
        else args.reducers
    )
    report = {
        "backend": args.backend,
        "problem": wgrad.GATE_UP_B2.problem.fingerprint,
        "plan": (
            wgrad.GATE_UP_B2.plan.fingerprint
            if args.backend == "production"
            else None
        ),
        "p50_ms": float(np.median(times) * 1e3),
        "p95_ms": float(np.quantile(times, 0.95) * 1e3),
        "rel_l2": float(rel_l2),
        "max_abs": float(max_abs),
        "workers": (
            wgrad.GATE_UP_B2.plan.workers
            if args.backend == "production"
            else args.workers
        ),
        "reducers": None if args.backend == "production" else reducers,
        "reduce_block": (
            wgrad.GATE_UP_B2.plan.reduce_block
            if args.backend == "production"
            else args.reduce_block
        ),
    }
    print(
        f"{args.backend}: median {report['p50_ms']:.4f} ms, "
        f"p95 {report['p95_ms']:.4f} ms, "
        f"rel_l2={report['rel_l2']:.3e}, "
        f"max_abs={report['max_abs']:.3e}",
        flush=True,
    )
    if args.json:
      pathlib.Path(args.json).write_text(
          json.dumps(report, indent=1) + "\n"
      )
  finally:
    runtime.close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
