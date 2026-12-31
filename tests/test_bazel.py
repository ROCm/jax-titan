"""Every test file has a Bazel target, versions written twice agree, and a skip
that no target declares fails."""

import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

from jax_titan.observability import env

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
  ours = re.search(r'^XLA_COMMIT = "(\w{40})"$', _read("MODULE.bazel"), re.M).group(1)
  theirs = re.search(r"ROCm/xla/archive/(\w{40})\.tar\.gz", jax_module.read_text()).group(1)
  assert ours == theirs


def test_the_wheel_has_the_packages_version():
  # The nightly builds the wheel; the pull request workflow does not.
  version = re.search(r'^__version__ = "(.+)"$', _read("jax_titan/__init__.py"), re.M).group(1)
  assert f'"jax_titan-{version}-py3-none-any.whl"' in _read("BUILD.bazel")


def test_a_run_records_the_commits_of_the_wheels(tmp_path, monkeypatch):
  # Shardy's wheel holds them (bazel/third_party/shardy_mpmd.bzl).
  info = tmp_path / "shardy_mpmd-0.0.1.dist-info"
  info.mkdir()
  (info / "METADATA").write_text("Metadata-Version: 2.1\nName: shardy_mpmd\nVersion: 0.0.1\n")
  (info / "COMMITS.json").write_text('{"jax": {"commit": "abc"}}')
  monkeypatch.syspath_prepend(tmp_path)
  assert env.software()["commits"]["jax"] == {"commit": "abc"}


_SKIPS = """
import pytest

def test_passes():
  pass

def test_import():
  pytest.importorskip("no_such_package")

@pytest.mark.skipif(True, reason="needs a checkpoint")
def test_mark():
  pass

@pytest.mark.xfail
def test_xfail():
  assert False
"""


@pytest.mark.parametrize("source, flags, code, summary", [
    # As plain pytest runs them, also in the nightly.
    (_SKIPS, [], 0, "1 passed, 2 skipped, 1 xfailed"),
    (_SKIPS, ["--fail-on-skip"], 1, "1 failed, 1 passed, 1 xfailed, 1 error"),
    (_SKIPS, ["--fail-on-skip", "--expected-skip=a checkpoint"], 1,
     "1 failed, 1 passed, 1 skipped, 1 xfailed"),
    (_SKIPS, ["--fail-on-skip", "--expected-skip=a checkpoint", "--expected-skip=no_such_package"],
     0, "1 passed, 2 skipped, 1 xfailed"),
    # A whole module, which without the guard is a green Bazel target.
    ('import pytest\npytest.importorskip("no_such_package")\n', ["--fail-on-skip"], 2, "1 error"),
], ids=["off", "on", "one-expected", "all-expected", "module"])
def test_an_unexpected_skip_fails(source, flags, code, summary, tmp_path):
  shutil.copy(TESTS / "conftest.py", tmp_path)
  (tmp_path / "test_skips.py").write_text(source)
  out = subprocess.run(
      [sys.executable, "-m", "pytest", "test_skips.py", "-p", "no:cacheprovider", *flags],
      cwd=tmp_path, capture_output=True, text=True, check=False)
  assert out.returncode == code, out.stdout + out.stderr
  assert summary in out.stdout
  assert ("unexpected skip" in out.stdout) == bool(code)
