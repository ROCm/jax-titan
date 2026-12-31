"""Which checkpoint steps are complete, and the committed checkpoint of a run.

This module reads what jax_titan.trainer.checkpoint writes without JAX, for
the driver as for the trainer. A step is complete once Orbax has committed its
directory (`commit_success.txt`) and, when its stages are checkpoints of their
own, the directory of every stage.

A run's committed reference, `committed.json` in its run directory, names the
attempt, the checkpoint directory and the step that a restart restores. One
authority, the driver, writes it, and `publish` replaces it whole, so that a
reader finds the earlier reference or the new one and never part of either.
"""

import json
import os
import pathlib
import shutil

STAGES = "stages"
REFERENCE = "committed.json"


def _committed(path: pathlib.Path) -> bool:
  return (path / "commit_success.txt").is_file()


def steps(directory) -> list[int]:
  """The steps that have a directory in `directory`, committed or not."""
  directory = pathlib.Path(directory)
  if not directory.is_dir():
    return []
  return sorted(int(p.name) for p in directory.iterdir() if p.is_dir() and p.name.isdigit())


def complete(directory, step: int) -> bool:
  """Whether every part of the checkpoint of `step` in `directory` is written."""
  directory = pathlib.Path(directory)
  root = directory / str(step)
  if not _committed(root):
    return False
  meta = root / "meta" / "metadata"
  if not meta.is_file():
    return True
  record = json.loads(meta.read_text())
  if record.get("state") != STAGES:
    return True
  return all(_committed(directory / STAGES / str(stage) / str(step))
             for stage in range(len(record["stage_processes"])))


def complete_steps(directory) -> list[int]:
  return [s for s in steps(directory) if complete(directory, s)]


def delete(directory, step: int) -> None:
  """Deletes the checkpoint of `step` in `directory`, its commit first, so that
  no reader finds it complete while its parts go."""
  directory = pathlib.Path(directory)
  (directory / str(step) / "commit_success.txt").unlink(missing_ok=True)
  shutil.rmtree(directory / str(step), ignore_errors=True)
  for stage in sorted((directory / STAGES).glob("*")):
    shutil.rmtree(stage / str(step), ignore_errors=True)


def publish(run_dir, reference: dict) -> None:
  """Replaces the committed reference of the run in `run_dir` with `reference`."""
  run_dir = pathlib.Path(run_dir)
  path = run_dir / REFERENCE
  partial = run_dir / f".{REFERENCE}.{os.getpid()}"
  with open(partial, "w") as f:
    f.write(json.dumps(reference, indent=1, sort_keys=True) + "\n")
    f.flush()
    os.fsync(f.fileno())
  os.replace(partial, path)
  directory = os.open(run_dir, os.O_RDONLY)
  try:
    os.fsync(directory)
  finally:
    os.close(directory)


def read(run_dir) -> dict | None:
  """The committed reference of the run in `run_dir`; None before the first."""
  path = pathlib.Path(run_dir) / REFERENCE
  return json.loads(path.read_text()) if path.is_file() else None
