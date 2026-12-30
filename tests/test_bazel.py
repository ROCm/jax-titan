"""Every test file has a Bazel target, and versions written twice agree."""

import pathlib
import re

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
