"""Every test file has a Bazel target."""

import pathlib
import re

TESTS = pathlib.Path(__file__).parent


def test_every_test_file_has_a_target():
  build = (TESTS / "BUILD.bazel").read_text()
  targets = set(re.findall(r'name = "(test_\w+)"', build))
  assert targets == {p.stem for p in TESTS.glob("test_*.py")}
