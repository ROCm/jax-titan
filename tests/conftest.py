"""Tests run on 8 CPU devices, and the tests marked `gpu` on ROCm.

`pytest tests/` runs every test but those marked `gpu`. `pytest tests/ --gpus=N`
runs only those, with JAX on ROCm: a test marked `gpu` needs one GPU and one
marked `gpu(4)` four, and a test that needs more than N is skipped.
"""

import os

import pytest

# The ROCm runtime that jaxlib loads sets these with setenv(), outside
# os.environ. Subprocesses inherit them, force-load rocprofiler-sdk, and abort
# on a second LLVM ("Option 'bitcode-mdindex-threshold' registered more than
# once") when they import MaxText. Tests that start subprocesses after using
# jax themselves pass env=dict(os.environ), which never holds them.
_ROCPROFILER_VARS = ("ROCPROFILER_REGISTER_FORCE_LOAD", "ROCPROFILER_REGISTER_LIBRARY")


def pytest_addoption(parser):
  parser.addoption(
      "--gpus", type=int, default=0,
      help="Run only the tests marked gpu that need at most this many GPUs, on ROCm.")
  parser.addoption(
      "--gpu-targets", default=None,
      help="The GPU counts Bazel declares targets for, such as 1,2. A test that "
      "needs another count is an error (tests/defs.bzl).")


def _gpus_needed(item):
  """The GPUs the test's gpu marker asks for; 0 without the marker."""
  marker = item.get_closest_marker("gpu")
  return (marker.args[0] if marker.args else 1) if marker else 0


def _check_gpu_targets(config, items):
  """Fails when no Bazel target would run a test marked gpu."""
  declared = config.getoption("--gpu-targets")
  if declared is None:
    return
  have = {int(n) for n in declared.split(",") if n}
  missing = [item for item in items if _gpus_needed(item) not in have | {0}]
  if missing:
    tags = ", ".join(sorted({f'"gpu:{_gpus_needed(item)}"' for item in missing}))
    raise pytest.UsageError(
        f"add the tags {tags} to the file's target in tests/BUILD.bazel, or these "
        "tests never run:\n  " + "\n  ".join(item.nodeid for item in missing))


def pytest_configure(config):
  gpus = config.getoption("--gpus")
  platform = "rocm" if gpus else "cpu"
  # Also for the processes that tests start. With rocm, JAX raises when it
  # finds no GPU instead of running on CPU.
  os.environ["JAX_PLATFORMS"] = platform
  # transformers, which reference models come from, reads this when it is first
  # imported: without it, it loads TensorFlow beside torch.
  os.environ.setdefault("USE_TF", "0")
  if gpus:
    # hipBLASLt's first choice for every GEMM. By default XLA times its Triton
    # GEMMs and hipBLASLt's candidates for each GEMM it compiles, which makes
    # the tests several times slower.
    os.environ.setdefault(
        "XLA_FLAGS", "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false")
  import jax  # pylint: disable=g-import-not-at-top

  jax.config.update("jax_platforms", platform)
  if not gpus:
    jax.config.update("jax_num_cpu_devices", 8)
  elif len(jax.devices()) < gpus:
    raise pytest.UsageError(f"--gpus={gpus}, but JAX sees {len(jax.devices())} GPUs")


def pytest_collection_modifyitems(config, items):
  _check_gpu_targets(config, items)
  gpus = config.getoption("--gpus")
  kept, dropped = [], []
  for item in items:
    needs = _gpus_needed(item)
    if bool(needs) != bool(gpus):
      dropped.append(item)
      continue
    if needs > gpus:
      item.add_marker(pytest.mark.skip(reason=f"needs {needs} GPUs, --gpus={gpus}"))
    kept.append(item)
  items[:] = kept
  config.hook.pytest_deselected(items=dropped)


@pytest.fixture(autouse=True)
def _no_inherited_rocprofiler():
  for name in _ROCPROFILER_VARS:
    os.unsetenv(name)
  yield
  for name in _ROCPROFILER_VARS:
    os.unsetenv(name)
