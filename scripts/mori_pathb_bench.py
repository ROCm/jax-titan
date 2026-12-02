#!/usr/bin/env python3
"""Benchmarks sharded Gluon+MORI dW plans on one eight-GPU node."""

import argparse
import functools
import time

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan import parallel
from jax_titan.ops.providers import _mori_gluon
from jax_titan.ops.providers import mori


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--backend",
      choices=("oracle", "pathb", "one_launch", "role_switch", "native"),
      default="one_launch",
  )
  parser.add_argument("--workers", type=int, default=224)
  parser.add_argument("--reducers", type=int, default=24)
  parser.add_argument("--reduce_block", type=int, default=1024)
  parser.add_argument("--iters", type=int, default=8)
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
      else 128 * 1024 * 1024
  )
  runtime = mori.Runtime.create(devices, mesh, arena_bytes=arena_bytes)
  try:
    x = jax.jit(
        lambda: jnp.full((65536, 4096), 0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    dy = jax.jit(
        lambda: jnp.full((65536, 14336), 0.001, jnp.bfloat16),
        out_shardings=sharding,
    )()
    if args.backend == "oracle":
      fn = _mori_gluon.dw_reduce_scatter
    elif args.backend == "pathb":
      fn = _mori_gluon.dw_reduce_scatter_pathb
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
    print(
        f"{args.backend}: median {np.median(times) * 1e3:.4f} ms, "
        f"sample {float(output[0, 0]):.7f}, "
        f"workers={args.workers}, reducers={reducers}, "
        f"reduce_block={args.reduce_block}",
        flush=True,
    )
  finally:
    runtime.close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
