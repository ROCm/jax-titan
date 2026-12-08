#!/usr/bin/env python3
"""Compiles isolated KM/KN controls and reports their gfx950 ISA contract."""

import argparse
import json
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon

from jax_titan.ops.kernels.gluon_mori.experimental import km_kn_v1


SIGNATURE = {
    "a_ptr": "*bf16",
    "b_ptr": "*bf16",
    "output_ptr": "*bf16",
    "m": "constexpr",
    "n": "constexpr",
    "k": "constexpr",
    "block_m": "constexpr",
    "block_n": "constexpr",
    "block_k": "constexpr",
    "grid_mn": "constexpr",
    "num_xcds": "constexpr",
    "group_size_m": "constexpr",
}
CONSTANTS = {
    "m": km_kn_v1.M,
    "n": km_kn_v1.N,
    "k": km_kn_v1.K,
    "block_m": km_kn_v1.BLOCK_M,
    "block_n": km_kn_v1.BLOCK_N,
    "block_k": km_kn_v1.BLOCK_K,
    "grid_mn": km_kn_v1.GRID_MN,
    "num_xcds": km_kn_v1.NUM_XCDS,
    "group_size_m": km_kn_v1.GROUP_SIZE_M,
}
ATTRS = {
    (index,): [["tt.divisibility", 16]]
    for index in range(3)
}


def compile_kernel(name: str):
  function = {
      "v9": km_kn_v1._flat_native_v9_kernel,
  }[name]
  return triton.compile(
      gluon.GluonASTSource(
          function, SIGNATURE, CONSTANTS, attrs=ATTRS
      ),
      target=TARGET,
      options={
          "num_warps": 4,
          "num_stages": 3,
          "schedule_hint": "mfma-schedule",
      },
  )


TARGET = GPUTarget("hip", "gfx950", 64)


def report(compiled) -> dict:
  assembly = compiled.asm["amdgcn"]
  ttgir = compiled.asm["ttgir"]
  llir = compiled.asm["llir"]
  operations = (
      "v_mfma_f32_16x16x32_bf16",
      "ds_read_b128",
      "ds_read_b64_tr_b16",
      "ds_read2_b64",
      "ds_read_b64",
      "v_perm_b32",
      "v_mov_b32_dpp",
      "v_permlane",
      "buffer_load_dwordx4",
      "s_nop",
      "scratch_",
      "v_accvgpr",
  )
  return {
      "instructions": {
          operation: assembly.count(operation) for operation in operations
      },
      "wait_groups": [
          int(value)
          for value in re.findall(r"async_wait \{num = (\d+)", ttgir)
      ],
      "schedule_barriers": llir.count("llvm.amdgcn.sched.barrier"),
      "shared_bytes": compiled.metadata.shared,
      "num_warps": compiled.metadata.num_warps,
      "hash": compiled.metadata.hash,
  }


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--kernel", choices=("v9",), default="v9"
  )
  parser.add_argument("--json", default="")
  args = parser.parse_args()
  names = (args.kernel,)
  result = {name: report(compile_kernel(name)) for name in names}
  print(json.dumps(result, indent=2))
  if args.json:
    with open(args.json, "w", encoding="utf-8") as output:
      json.dump(result, output, indent=2)
      output.write("\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
