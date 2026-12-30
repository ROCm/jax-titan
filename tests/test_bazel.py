"""Every test file has a Bazel target, and versions written twice agree."""

import os
import pathlib
import re

import pytest

TESTS = pathlib.Path(__file__).parent
REPO = TESTS.parent


def _read(path):
  return (REPO / path).read_text()


def test_every_test_file_has_a_target():
  build = (TESTS / "BUILD.bazel").read_text()
  targets = set(re.findall(r'name = "(test_\w+)"', build))
  assert targets == {p.stem for p in TESTS.glob("test_*.py")}


def test_maxdiffusion_is_at_the_adapters_commit():
  adapter = _read("jax_titan/models/adapters/maxdiffusion.py")
  pinned = re.search(r'^PINNED_COMMIT = "(\w+)"$', adapter, re.M).group(1)
  assert f'MAXDIFFUSION_COMMIT = "{pinned}"' in _read("MODULE.bazel")


@pytest.mark.parametrize("name, source", [
    ("ATOMRL_COMMIT", "jax_titan/rl/atomrl_worker.py"),
    ("TUNIX_COMMIT", "jax_titan/rl/tunix_loss.py"),
])
def test_rl_sources_are_at_the_commits_of_the_package(name, source):
  pinned = re.search(rf'^{name} = "(\w+)"$', _read(source), re.M).group(1)
  assert f'{name} = "{pinned}"' in _read("MODULE.bazel")


def test_xla_is_at_jaxs_commit():
  # Bazel copies JAX's MODULE.bazel here (//:jax_module_bazel).
  jax_module = REPO / "jax_MODULE.bazel"
  if "TEST_SRCDIR" not in os.environ and not jax_module.exists():
    pytest.skip("needs Bazel, which fetches JAX")
  pin = r"ROCm/xla/archive/(\w{40})\.tar\.gz"
  ours = re.search(pin, _read("MODULE.bazel")).group(1)
  assert ours == re.search(pin, jax_module.read_text()).group(1)
