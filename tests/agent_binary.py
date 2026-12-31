"""SeleneRT's agent for the tests that run it: SELENE_RT_AGENT's, Bazel's
(//csrc/selene_rt:selene_rt_agent, in the test's runfiles), or one built here
with the host's C++ compiler."""

import os
import pathlib
import shutil
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
SOURCES = ["json", "frame", "record", "supervisor", "agent", "agent_main"]


def path(out_dir) -> str:
  if os.environ.get("SELENE_RT_AGENT"):
    return os.environ["SELENE_RT_AGENT"]
  built = REPO / "csrc" / "selene_rt" / "selene_rt_agent"
  if built.is_file():
    return str(built)
  compiler = shutil.which(os.environ.get("CXX", "c++"))
  if not compiler:
    pytest.skip("needs SELENE_RT_AGENT, Bazel's agent or a C++20 compiler")
  out = pathlib.Path(out_dir) / "selene_rt_agent"
  subprocess.run([compiler, "-std=c++20", "-O1", "-g", "-pthread", f"-I{REPO}",
                  *[str(REPO / "csrc" / "selene_rt" / f"{s}.cpp") for s in SOURCES],
                  "-o", str(out)], check=True)
  return str(out)
