"""The Bazel build names the same revisions and tests as the rest of the repository."""

import pathlib
import re

from jax_titan.models.adapters import maxdiffusion

REPO = pathlib.Path(__file__).resolve().parents[1]


def test_maxdiffusion_is_at_the_adapters_commit():
  module = (REPO / "MODULE.bazel").read_text()
  assert f'MAXDIFFUSION_COMMIT = "{maxdiffusion.PINNED_COMMIT}"' in module


def test_requirements_install_the_wheels_of_ci():
  lock = (REPO / "bazel/requirements_lock.txt").read_text()
  workflow = (REPO / ".github/workflows/ci.yml").read_text()
  release = re.search(r"^  WHEELS: (\S+)$", workflow, re.MULTILINE).group(1)
  for line in (REPO / ".github/ci-wheels.sha256").read_text().splitlines():
    checksum, path = line.split()
    wheel = path.removeprefix("wheels/").replace("+", "%2B")
    assert f"/{release}/{wheel}#sha256={checksum}" in lock


def test_every_test_file_has_a_target():
  build = (REPO / "tests/BUILD.bazel").read_text()
  targets = set(re.findall(r'name = "(test_\w+)"', build))
  assert targets == {p.stem for p in (REPO / "tests").glob("test_*.py")}
