#!/usr/bin/env python3
"""Benchmarks the local Gluon gate-weight gradient used by mori_gluon."""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from jax_titan.ops.providers import _mori_gluon


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--backend", choices=("gluon", "native"), default="gluon")
  parser.add_argument("--iters", type=int, default=20)
  args = parser.parse_args()
  x = jnp.full((8192, 4096), 0.001, jnp.bfloat16)
  dy = jnp.full((8192, 14336), 0.001, jnp.bfloat16)
  fn = _mori_gluon._dw_partial if args.backend == "gluon" else lambda a, b: a.T @ b
  compiled = jax.jit(fn)
  output = compiled(x, dy)
  jax.block_until_ready(output)
  times = []
  for _ in range(args.iters):
    start = time.perf_counter()
    jax.block_until_ready(compiled(x, dy))
    times.append(time.perf_counter() - start)
  print(
      f"{args.backend}: median {np.median(times) * 1e3:.4f} ms, "
      f"sample {float(output[0, 0]):.7f}",
      flush=True,
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
