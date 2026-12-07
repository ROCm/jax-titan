#!/usr/bin/env python3
"""Summarizes the GEMM hot loop in a Path B rocprofv3 ATT capture."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def _kind(instruction: str) -> str:
  opcode = instruction.split(maxsplit=1)[0]
  if opcode.startswith("v_mfma"):
    return "mfma"
  if opcode.startswith("ds_read"):
    return "lds_read"
  if opcode.startswith("ds_write"):
    return "lds_write"
  if opcode.startswith("buffer_load"):
    return "global_load"
  if opcode.startswith("scratch_"):
    return "scratch"
  if opcode.startswith("s_waitcnt"):
    return "waitcnt"
  if "barrier" in opcode:
    return "barrier"
  return "other"


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("ui_output", type=Path)
  args = parser.parse_args()

  code = json.loads((args.ui_output / "code.json").read_text())["code"]
  branches = [
      (index, row)
      for index, row in enumerate(code)
      if row[0].startswith("s_cbranch_")
      and (
          "matmul_kernel.py:" in row[3]
          or "a16w16_km_kn.py:" in row[3]
          or "a16w16_km_kn_async.py:" in row[3]
      )
      and row[6] > 0
      and int(row[0].split()[1]) > 32767
  ]
  if not branches:
    candidates = [
        (index, row)
        for index, row in enumerate(code)
        if row[0].startswith("s_cbranch_")
        and row[6] > 0
        and int(row[0].split()[1]) > 32767
    ]
    for index, row in candidates:
      first = next(
          (
              position
              for position, candidate in enumerate(code[:index + 1])
              if candidate[6] == row[6]
              and "v_mfma_f32" in candidate[0]
          ),
          None,
      )
      if first is not None:
        branches.append((index, row))
  if not branches:
    print(json.dumps({"skipped": "captured CU did not execute the GEMM role"}))
    return 0
  branch_index, branch = max(branches, key=lambda item: item[1][6])
  loop_hits = branch[6]
  loop_index = next(
      index
      for index, row in enumerate(code[:branch_index + 1])
      if row[6] == loop_hits
      and (
          "matmul_kernel.py" in row[3]
          or "a16w16_km_kn.py" in row[3]
          or "a16w16_km_kn_async.py" in row[3]
          or "v_mfma_f32" in row[0]
      )
  )
  epilogue_index = next(
      index
      for index, row in enumerate(code[branch_index + 1:], branch_index + 1)
      if 0 < row[6] < loop_hits
  )
  iterations = loop_hits / code[epilogue_index][6]

  loop = code[loop_index:branch_index + 1]
  mfma_cycles = sum(16 for row in loop if row[0].startswith("v_mfma"))
  stalls = defaultdict(int)
  for row in loop:
    stalls[_kind(row[0])] += row[8]

  durations = []
  for path in sorted(args.ui_output.glob("se*_sm0_sl0_wv*.json")):
    instructions = json.loads(path.read_text())["wave"]["instructions"]
    start = next(
        (clock for clock, _, _, _, index in instructions if index == loop_index),
        None,
    )
    end = next(
        (
            clock
            for clock, _, _, _, index in instructions
            if index == epilogue_index
        ),
        None,
    )
    if start is not None and end is not None:
      durations.append(end - start)
  if not durations:
    print(json.dumps({"skipped": "captured waves did not execute the GEMM loop"}))
    return 0

  iteration_cycles = sum(durations) / len(durations) / iterations
  scratch_hits = sum(row[6] for row in code if row[0].startswith("scratch_"))
  result = {
      "waves": len(durations),
      "iterations": iterations,
      "mfma_instructions_per_iteration": mfma_cycles // 16,
      "average_iteration_cycles": iteration_cycles,
      "mfma_efficiency_percent": 100 * mfma_cycles / iteration_cycles,
      "scratch_dynamic_hits": scratch_hits,
      "hot_loop_stall_cycles": dict(
          sorted(stalls.items(), key=lambda item: item[1], reverse=True)
      ),
  }
  print(json.dumps(result, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
