#!/usr/bin/env bash
# Builds SeleneRT's agent (csrc/selene_rt) with one pinned host Clang in each
# build profile of the RFC's section 7, runs its tests in each, and shows that
# each sanitizer build reports what it must (docs/selene_rt.md).
#
#   scripts/selene_rt_check.sh [PROFILE...]     (default: plain asan tsan fuzz profile)
#
#   plain    -O2, every warning an error, Clang's thread-safety analysis: the
#            unit tests, and tests/test_agent.py against this build of the agent.
#   asan     ASan, UBSan and LeakSanitizer: the same tests, and the canaries
#            heap_overflow, use_after_free, signed_overflow and leak.
#   tsan     ThreadSanitizer: the same tests, and the canary data_race.
#   fuzz     the stream reader under libFuzzer with ASan and UBSan, from
#            csrc/selene_rt/fuzz_corpus with seed 1 for FUZZ_SECONDS (60) seconds.
#   profile  -O3 -g -DNDEBUG -fno-omit-frame-pointer with a build ID, for perf.
#
# A canary passes when its process fails with the sanitizer's report of its
# fault and a symbolized frame of canary.cpp; a clean exit, a missing runtime
# or another report fails it. CLANG (clang++) is the compiler, whose
# compiler-rt gives the sanitizer runtimes; LLVM_SYMBOLIZER (the one beside it)
# symbolizes. OUT (JAX_TITAN_ROOT/selene_rt) receives each profile's binaries
# and logs, a fuzz crash's reproducer, and toolchain.txt: the compiler, the
# runtimes each link took and the binaries' dynamic dependencies. PYTHON
# (python) runs tests/test_agent.py, which needs pytest and no JAX;
# SKIP_PYTHON=1 skips it.
set -euo pipefail

usage() { sed -n '2,25p' "$0" >&2; exit 2; }
REPO=$(cd "$(dirname "$0")/.." && pwd)
JAX_TITAN_ROOT=${JAX_TITAN_ROOT:-$(dirname "${REPO}")/.jax_titan}
OUT=${OUT:-${JAX_TITAN_ROOT}/selene_rt}
CLANG=${CLANG:-clang++}
PYTHON=${PYTHON:-python}
FUZZ_SECONDS=${FUZZ_SECONDS:-60}
PROFILES=("$@")
(( ${#PROFILES[@]} )) || PROFILES=(plain asan tsan fuzz profile)
for p in "${PROFILES[@]}"; do
  [[ $p =~ ^(plain|asan|tsan|fuzz|profile)$ ]] || usage
done

# Reports are symbolized from the binaries' own debug information. With
# DEBUGINFOD_URLS, llvm-symbolizer fetches over the network, and crashed doing so
# under ThreadSanitizer, which then printed no report.
unset DEBUGINFOD_URLS
if ! CLANG=$(command -v "${CLANG}"); then
  echo "no ${CLANG:-clang++}: set CLANG to a pinned clang++" >&2
  exit 1
fi
clang_bin=$(dirname "$(readlink -f "${CLANG}")")
if [[ -z ${LLVM_SYMBOLIZER:-} ]]; then
  LLVM_SYMBOLIZER=${clang_bin}/llvm-symbolizer
  [[ -x ${LLVM_SYMBOLIZER} ]] || LLVM_SYMBOLIZER=$(command -v llvm-symbolizer || true)
fi
[[ -x ${LLVM_SYMBOLIZER} ]] || { echo "no llvm-symbolizer: set LLVM_SYMBOLIZER" >&2; exit 1; }

SRC=${REPO}/csrc/selene_rt
LIB=(json frame record supervisor agent)
TESTS=(json frame record supervisor)
SYMBOLIZE=external_symbolizer_path=${LLVM_SYMBOLIZER}
ASAN_ENV=(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:${SYMBOLIZE}"
          UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1:${SYMBOLIZE}")
TSAN_ENV=(TSAN_OPTIONS="halt_on_error=1:${SYMBOLIZE}")

mkdir -p "${OUT}"
{
  echo "date: $(date -u +%FT%TZ)"
  echo "compiler: ${CLANG} ($("${CLANG}" --version | head -1))"
  echo "resource dir: $("${CLANG}" -print-resource-dir)"
  echo "symbolizer: ${LLVM_SYMBOLIZER} ($("${LLVM_SYMBOLIZER}" --version | grep -m1 -i version))"
} > "${OUT}/toolchain.txt"

declare -A RESULT
fail() { echo "FAIL $1: $2" >&2; RESULT[$1]="FAIL: $2"; }

# The flags of a profile: compile, link, and the environment of its runs.
flags() {
  case $1 in
    plain) CFLAGS=(-O2 -g -Wall -Wextra -Werror -Wthread-safety); LDFLAGS=(); ENV=() ;;
    asan) CFLAGS=(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined
                  -fno-sanitize-recover=undefined)
          LDFLAGS=(-fsanitize=address,undefined); ENV=("${ASAN_ENV[@]}") ;;
    tsan) CFLAGS=(-O1 -g -fno-omit-frame-pointer -fsanitize=thread)
          LDFLAGS=(-fsanitize=thread); ENV=("${TSAN_ENV[@]}") ;;
    fuzz) CFLAGS=(-O1 -g -fno-omit-frame-pointer -fsanitize=fuzzer-no-link,address,undefined
                  -fno-sanitize-recover=undefined)
          LDFLAGS=(-fsanitize=fuzzer,address,undefined); ENV=("${ASAN_ENV[@]}") ;;
    profile) CFLAGS=(-O3 -g -DNDEBUG -fno-omit-frame-pointer); LDFLAGS=(-Wl,--build-id); ENV=() ;;
  esac
}

compile() {  # DIR NAME...: objects of csrc/selene_rt/NAME.cpp in DIR
  local dir=$1; shift
  for name in "$@"; do
    "${CLANG}" -std=c++20 -pthread -I"${REPO}" "${CFLAGS[@]}" -c "${SRC}/${name}.cpp" \
      -o "${dir}/${name}.o"
  done
}

link() {  # OUT OBJECT...
  local out=$1; shift
  "${CLANG}" -pthread "${LDFLAGS[@]}" "$@" -o "${out}"
}

# What the link of a profile took and the binary needs, for toolchain.txt.
evidence() {  # PROFILE BINARY
  local runtimes
  runtimes=$("${CLANG}" -pthread "${LDFLAGS[@]}" -### -x c++ /dev/null -o /dev/null 2>&1 |
             grep -oE '/[^" ]*libclang_rt[^" ]*\.(a|so)"' | tr -d '"' | sort -u | tr '\n' ' ' ||
             true)
  {
    echo "[$1] $(basename "$2")"
    echo "  compile: ${CFLAGS[*]}"
    echo "  link: ${LDFLAGS[*]:-}"
    echo "  runtimes: ${runtimes:-none}"
    echo "  needed: $(readelf -d "$2" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p' | tr '\n' ' ')"
    local init symbols
    symbols=$(nm "$2" 2>/dev/null || true)
    for init in __asan_init __ubsan_handle_add_overflow_abort __tsan_init \
                __sanitizer_cov_8bit_counters_init; do
      if grep -q " ${init}$" <<< "${symbols}"; then echo "  has ${init}"; fi
    done
    readelf -n "$2" | sed -n 's/.*Build ID: \(.*\)/  build id: \1/p'
  } >> "${OUT}/toolchain.txt"
}

canary() {  # PROFILE DIR FAULT PATTERN
  local log=$2/canary_$3.log
  if env "${ENV[@]}" "$2/selene_rt_canary" "$3" > "${log}" 2>&1; then
    fail "$1" "the canary $3 exited cleanly: nothing caught it"
  elif ! grep -q "$4" "${log}"; then
    fail "$1" "the canary $3 failed without the report '$4' (${log})"
  elif ! grep -q "canary.cpp:[0-9]" "${log}"; then
    fail "$1" "the report of the canary $3 has no symbolized frame of canary.cpp (${log})"
  else
    echo "  canary $3: reported"
  fi
}

check() {
  local profile=$1 dir=${OUT}/$1
  echo "== ${profile}"
  RESULT[${profile}]=ok
  flags "${profile}"
  rm -rf "${dir}"
  mkdir -p "${dir}"
  compile "${dir}" "${LIB[@]}"
  local objects=()
  for name in "${LIB[@]}"; do objects+=("${dir}/${name}.o"); done
  if [[ ${profile} == fuzz ]]; then
    compile "${dir}" frame_fuzz
    link "${dir}/frame_fuzz" "${dir}/frame_fuzz.o" "${objects[@]}"
    evidence fuzz "${dir}/frame_fuzz"
    mkdir -p "${dir}/corpus" "${dir}/artifacts"
    cp "${SRC}"/fuzz_corpus/* "${dir}/corpus/"
    if ! env "${ENV[@]}" "${dir}/frame_fuzz" -seed=1 -max_total_time="${FUZZ_SECONDS}" \
         -artifact_prefix="${dir}/artifacts/" -print_final_stats=1 "${dir}/corpus" \
         > "${dir}/fuzz.log" 2>&1; then
      local crash
      crash=$(ls "${dir}"/artifacts/* 2>/dev/null | head -1)
      fail fuzz "a crash; reproducer: ${crash:-none} (${dir}/fuzz.log)"
    else
      local runs
      runs=$(grep -m1 -o 'stat::number_of_executed_units: [0-9]*' "${dir}/fuzz.log" || true)
      echo "  fuzzed for ${FUZZ_SECONDS} s: ${runs}"
    fi
    return
  fi
  compile "${dir}" agent_main test_main "${TESTS[@]/%/_test}"
  link "${dir}/selene_rt_agent" "${dir}/agent_main.o" "${objects[@]}"
  evidence "${profile}" "${dir}/selene_rt_agent"
  [[ ${profile} == profile ]] && return
  for t in "${TESTS[@]}"; do
    link "${dir}/${t}_test" "${dir}/${t}_test.o" "${dir}/test_main.o" "${objects[@]}"
    if env "${ENV[@]}" "${dir}/${t}_test" > "${dir}/${t}_test.log" 2>&1; then
      echo "  ${t}_test: $(tail -1 "${dir}/${t}_test.log")"
    else
      fail "${profile}" "${t}_test (${dir}/${t}_test.log)"
    fi
  done
  if [[ ${SKIP_PYTHON:-0} != 1 ]]; then
    if (cd "${REPO}" && env "${ENV[@]}" SELENE_RT_AGENT="${dir}/selene_rt_agent" \
          PYTHONPATH="${REPO}" "${PYTHON}" -m pytest tests/test_agent.py -q -p no:cacheprovider \
          --noconftest > "${dir}/test_agent.log" 2>&1); then
      echo "  tests/test_agent.py: $(tail -1 "${dir}/test_agent.log")"
    else
      fail "${profile}" "tests/test_agent.py (${dir}/test_agent.log)"
    fi
  fi
  if [[ ${profile} == asan || ${profile} == tsan ]]; then
    compile "${dir}" canary canary_main
    link "${dir}/selene_rt_canary" "${dir}/canary.o" "${dir}/canary_main.o"
    if [[ ${profile} == asan ]]; then
      canary asan "${dir}" heap_overflow "AddressSanitizer: heap-buffer-overflow"
      canary asan "${dir}" use_after_free "AddressSanitizer: heap-use-after-free"
      canary asan "${dir}" signed_overflow "runtime error: signed integer overflow"
      canary asan "${dir}" leak "LeakSanitizer: detected memory leaks"
    else
      canary tsan "${dir}" data_race "ThreadSanitizer: data race"
    fi
  fi
}

for p in "${PROFILES[@]}"; do check "${p}"; done
echo "== results (toolchain: ${OUT}/toolchain.txt)"
status=0
for p in "${PROFILES[@]}"; do
  echo "${p}: ${RESULT[${p}]}"
  [[ ${RESULT[${p}]} == ok ]] || status=1
done
exit "${status}"
