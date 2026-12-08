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
      "highlevel-v9": km_kn_v1._flat_highlevel_v9_kernel,
      "wide-v4": km_kn_v1._flat_wide_v4_kernel,
      "wide-v4-relayout": km_kn_v1._flat_wide_v4_kernel,
  }[name]
  signature = dict(SIGNATURE)
  constants = dict(CONSTANTS)
  if name in ("wide-v4", "wide-v4-relayout"):
    signature["layout_variant"] = "constexpr"
    constants["layout_variant"] = int(name == "wide-v4-relayout")
  return triton.compile(
      gluon.GluonASTSource(
          function, signature, constants, attrs=ATTRS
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
      "ds_write_b128",
      "ds_write_b64",
      "ds_write_b32",
      "ds_bpermute_b32",
      "ds_permute_b32",
      "v_perm_b32",
      "v_mov_b32_dpp",
      "v_permlane",
      "v_readlane_b32",
      "v_writelane_b32",
      "buffer_load_dwordx4",
      "s_barrier",
      "s_nop",
      "scratch_",
      "v_accvgpr",
  )
  instruction_counts = {}
  for operation in operations:
    prefix_operations = ("scratch_", "v_accvgpr", "v_permlane")
    suffix = "" if operation in prefix_operations else r"(?:\s|$)"
    instruction_counts[operation] = len(
        re.findall(
            rf"^\s*{re.escape(operation)}{suffix}",
            assembly,
            flags=re.MULTILINE,
        )
    )
  resource_patterns = {
      "vector_gprs": r"; NumVgprs: (\d+)",
      "accumulator_gprs": r"; NumAgprs: (\d+)",
      "total_vector_gprs": r"; TotalNumVgprs: (\d+)",
      "scalar_gprs": r"; TotalNumSgprs: (\d+)",
  }
  resources = {}
  for name, pattern in resource_patterns.items():
    match = re.search(pattern, assembly)
    resources[name] = int(match.group(1)) if match else None
  private_sizes = [
      int(value)
      for value in re.findall(
          r"private_segment_fixed_size:\s*(\d+)", assembly
      )
  ]
  resources["private_bytes"] = max(private_sizes, default=0)
  resources["shared_bytes"] = compiled.metadata.shared

  direct_to_lds = len(
      re.findall(
          r"^\s*buffer_load_dwordx4\b[^\n]*\blds\b",
          assembly,
          flags=re.MULTILINE,
      )
  )
  dpp_operations = len(
      re.findall(
          r"^\s*[a-z0-9_]+\b[^\n]*\bdpp(?:8|16)?\b",
          assembly,
          flags=re.MULTILINE,
      )
  )
  spill_stores = len(
      re.findall(
          r"^\s*scratch_store[^\n]*Folded Spill",
          assembly,
          flags=re.MULTILINE,
      )
  )
  spill_loads = len(
      re.findall(
          r"^\s*scratch_load[^\n]*Folded Reload",
          assembly,
          flags=re.MULTILINE,
      )
  )
  return {
      "instructions": instruction_counts,
      "resources": resources,
      "contracts": {
          "direct_to_lds_dwordx4": direct_to_lds,
          "ttgir_layout_conversions": ttgir.count("ttg.convert_layout"),
          "cross_lane_dpp": dpp_operations,
          "shared_relayout_writes": (
              instruction_counts["ds_write_b128"]
              + instruction_counts["ds_write_b64"]
              + instruction_counts["ds_write_b32"]
          ),
          "spill_stores": spill_stores,
          "spill_loads": spill_loads,
      },
      "wait_groups": [
          int(value)
          for value in re.findall(r"async_wait \{num = (\d+)", ttgir)
      ],
      "schedule_barriers": llir.count("llvm.amdgcn.sched.barrier"),
      "num_warps": compiled.metadata.num_warps,
      "hash": compiled.metadata.hash,
  }


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--kernel",
      choices=(
          "v9",
          "highlevel-v9",
          "wide-v4",
          "wide-v4-relayout",
          "both",
          "all",
      ),
      default="both",
  )
  parser.add_argument("--json", default="")
  args = parser.parse_args()
  compiler = km_kn_v1.require_clean_triton()
  if args.kernel == "both":
    names = ("v9", "wide-v4")
  elif args.kernel == "all":
    names = (
        "v9",
        "highlevel-v9",
        "wide-v4",
        "wide-v4-relayout",
    )
  else:
    names = (args.kernel,)
  result = {
      "triton": {
          "revision": km_kn_v1.PURE_TRITON_REV,
          "path": compiler,
      },
      "kernels": {
          name: report(compile_kernel(name)) for name in names
      },
  }
  print(json.dumps(result, indent=2))
  if args.json:
    with open(args.json, "w", encoding="utf-8") as output:
      json.dump(result, output, indent=2)
      output.write("\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
