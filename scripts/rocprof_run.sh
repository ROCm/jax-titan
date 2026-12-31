#!/usr/bin/env bash
# Runs one process of a run under rocprofv3, with GPU kernels, memory copies,
# RCCL calls and ROCTx markers traced into OUT (docs/multi_process.md). Make it
# a run of its own, apart from the runs whose step times you compare: tracing
# changes them. In a run of several processes, start each process this way;
# rocprofv3 names each process's files by host and PID inside OUT.
#
#   scripts/rocprof_run.sh OUT -- COMMAND [ARGS...]
#
# For example, process 1 of a two-process run:
#   scripts/rocprof_run.sh $RUN/rocprof -- python -m jax_titan.trainer.train ... --process_id=1
set -euo pipefail

usage() { sed -n '2,12p' "$0" >&2; exit 2; }
[[ $# -ge 3 && $2 == -- ]] || usage
OUT=$1
shift 2
command -v rocprofv3 >/dev/null || { echo "rocprofv3 is not installed (ROCm's rocprofiler-sdk)" >&2; exit 1; }
mkdir -p "$OUT"
exec rocprofv3 --kernel-trace --memory-copy-trace --rccl-trace --marker-trace \
  --output-directory "$OUT" -- "$@"
