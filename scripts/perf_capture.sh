#!/usr/bin/env bash
# Captures a bounded window of Linux perf on one live process of a run
# (docs/multi_process.md): software and user-space hardware counters, cycle
# samples with frame-pointer call stacks and their report, and with --sched the
# scheduler's view of the process. Run it on the host with the host PID of a
# process in a container: the containers run without the capabilities that
# perf needs, and the trainer's processes are visible from the host.
#
#   scripts/perf_capture.sh PID OUT [--seconds S] [--sched]
#
# OUT must not exist. It receives perf-version.txt, executable-notes.txt (the
# build ID of the process's executable), host.stat, host.data and host.report,
# and with --sched sched/timehist.txt. The scheduler recording holds every task
# of the host, not only PID's: capture it on a test host and keep or delete it
# as that host's policy says. Compare the profiled steps with a run without
# perf, which changes step times.
set -euo pipefail

usage() { sed -n '2,19p' "$0" >&2; exit 2; }
[[ $# -ge 2 ]] || usage
PID=$1 OUT=$2
shift 2
SECONDS_=15
SCHED=0
while (( $# )); do
  case $1 in
    --seconds) SECONDS_=$2; shift ;;
    --sched) SCHED=1 ;;
    *) usage ;;
  esac
  shift
done

[[ -d /proc/$PID ]] || { echo "no process $PID on this host" >&2; exit 1; }
[[ ! -e $OUT ]] || { echo "$OUT exists: give a new directory" >&2; exit 1; }
command -v perf >/dev/null || { echo "perf is not installed" >&2; exit 1; }
paranoid=$(cat /proc/sys/kernel/perf_event_paranoid)
if (( paranoid > 2 )) && [[ $(id -u) != 0 ]]; then
  echo "kernel.perf_event_paranoid is $paranoid, which allows no unprivileged perf: run as root" \
    "or with CAP_PERFMON on a host where that is permitted" >&2
  exit 1
fi

mkdir -p "$OUT"
perf version > "$OUT/perf-version.txt"
readelf -n "/proc/$PID/exe" > "$OUT/executable-notes.txt" 2>&1 || true
perf stat -p "$PID" -o "$OUT/host.stat" \
  -e task-clock,context-switches,cpu-migrations,page-faults \
  -e cycles:u,instructions:u -- sleep "$SECONDS_"
perf record -p "$PID" -F 99 -e cycles:u --call-graph fp \
  -o "$OUT/host.data" -- sleep "$SECONDS_"
perf report --stdio -i "$OUT/host.data" --sort comm,dso,symbol > "$OUT/host.report"
if (( SCHED )); then
  mkdir "$OUT/sched"
  (
    cd "$OUT/sched"
    perf sched record -- sleep "$SECONDS_"
    perf sched timehist -p "$PID" > timehist.txt
  )
fi
echo "perf of process $PID: $OUT"
