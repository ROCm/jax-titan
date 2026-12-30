"""Runs pytest on the test files that a Bazel test target names.

Arguments are pytest's. With --rocm=<a file at .info/version of a ROCm tree>,
the tests run against that ROCm. Sharding, --test_filter and the XML report
follow Bazel's test protocol.
"""

import os
import pathlib
import random
import sys
import threading
import time


def _use_rocm(marker: str) -> None:
  """Restarts Python with the ROCm tree that holds `marker` on the library path."""
  if os.environ.get("JAX_TITAN_ROCM_SET"):
    return
  root = pathlib.Path(marker).absolute().parents[1]
  env = dict(os.environ)
  env["JAX_TITAN_ROCM_SET"] = "1"
  env["ROCM_PATH"] = str(root)
  env["LD_LIBRARY_PATH"] = f"{root}/lib:{root}/lib/rocm_sysdeps/lib"
  env["PATH"] = f"{root}/bin:{env.get('PATH', '/usr/bin:/bin')}"
  os.execve(sys.executable, [sys.executable, *sys.argv], env)


# The workers show all their host's CPUs but give a test 8 GiB of memory, which
# thread pools sized for every CPU help to exceed.
_CPUS = 8


def _watch_memory(peak: list) -> None:
  """Keeps in peak[0] the most memory this process and its children have held."""
  import psutil  # pylint: disable=g-import-not-at-top

  me = psutil.Process()
  while True:
    total = 0
    for process in [me, *me.children(recursive=True)]:
      try:
        total += process.memory_info().rss
      except psutil.Error:
        pass
    peak[0] = max(peak[0], total)
    time.sleep(0.5)


def main() -> int:
  args = sys.argv[1:]
  for arg in args:
    if arg.startswith("--rocm="):
      _use_rocm(arg.removeprefix("--rocm="))
  args = [a for a in args if not a.startswith("--rocm=")]

  # A block at random, so that tests running side by side spread over the host.
  cpus = sorted(os.sched_getaffinity(0))
  start = random.randrange(max(len(cpus) - _CPUS, 0) + 1)
  os.sched_setaffinity(0, cpus[start:start + _CPUS])
  sys.path.insert(0, os.getcwd())
  # For the processes that tests start: they get neither sys.path nor a home.
  base = os.path.realpath(sys.base_prefix)
  os.environ["PYTHONPATH"] = os.pathsep.join(
      p for p in sys.path if p and not os.path.realpath(p).startswith(base))
  tmp = os.environ["TEST_TMPDIR"]
  os.environ["HOME"] = tmp
  # The GPU job of CI does not let a memory fault dump all GPU memory either.
  os.environ["HSA_DISABLE_COREDUMP_ON_EXCEPTION"] = "1"

  args += ["-p", "no:cacheprovider", f"--basetemp={tmp}/pytest"]
  if "XML_OUTPUT_FILE" in os.environ:
    args.append(f"--junitxml={os.environ['XML_OUTPUT_FILE']}")
  only = os.environ.get("TESTBRIDGE_TEST_ONLY")
  if only:
    args += ["-k", only]
  shards = int(os.environ.get("TEST_TOTAL_SHARDS", "1"))
  if shards > 1:
    pathlib.Path(os.environ["TEST_SHARD_STATUS_FILE"]).touch()
  if shards > 1 and only:
    # The first shard runs all that the filter keeps: split, a shard could get
    # none of it and fail.
    if int(os.environ["TEST_SHARD_INDEX"]):
      return 0
  elif shards > 1:
    args += [
        f"--splits={shards}",
        f"--group={int(os.environ['TEST_SHARD_INDEX']) + 1}",
        "--splitting-algorithm=least_duration",
        "--durations-path=tests/cpu_test_durations.json",
    ]

  import pytest  # pylint: disable=g-import-not-at-top

  peak = [0]
  threading.Thread(target=_watch_memory, args=(peak,), daemon=True).start()
  code = pytest.main(args)
  # tests/BUILD.bazel tags the tests that need most `high_memory`.
  print(f"Peak memory of the test: {peak[0] / 2**30:.1f} GiB")
  # A shard may hold only tests of the other kind, CPU or gpu. A filter that
  # keeps no test fails, as it would pass for a test that ran.
  if code == pytest.ExitCode.NO_TESTS_COLLECTED and not only:
    return 0
  return int(code)


if __name__ == "__main__":
  sys.exit(main())
