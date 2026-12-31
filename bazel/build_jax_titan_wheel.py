"""Builds JAX-Titan's wheel as pyproject.toml says, as `pip wheel .` would.

Run from the repository's root with the path of the wheel to write.
"""

import os
import pathlib
import shutil
import sys
import tempfile

from setuptools import build_meta


def main() -> None:
  out = pathlib.Path(sys.argv[1]).resolve()
  with tempfile.TemporaryDirectory() as tmp:
    # A copy: setuptools writes into the tree it builds.
    source = pathlib.Path(tmp, "source")
    shutil.copytree("jax_titan", source / "jax_titan",
                    ignore=shutil.ignore_patterns("__pycache__", "BUILD.bazel"))
    for name in ("pyproject.toml", "README.md", "LICENSE"):
      shutil.copy(name, source)
    os.chdir(source)
    name = build_meta.build_wheel(tmp)
    if name != out.name:
      sys.exit(f"the wheel is {name}, not {out.name}: change the outs of //:jax_titan_wheel")
    shutil.copyfile(pathlib.Path(tmp, name), out)


if __name__ == "__main__":
  main()
