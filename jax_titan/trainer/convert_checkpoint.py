"""Converts a training checkpoint written before checkpoints recorded the
stages of the model, once, so that the trainer resumes from it.

  python -m jax_titan.trainer.convert_checkpoint CHECKPOINT_DIR [--out NEW_DIR]

A checkpoint of today holds one tree of parameters and one of optimizer state
per stage, and its record names the number of parameters of each stage
(`jax_titan.trainer.checkpoint`). An older checkpoint comes in two forms:

- One tree per stage already, with a record that tells a pipeline from none.
  Its arrays stay where they are, and its record is rewritten in place.
- One tree for the whole model, which the Llama trainer wrote without a
  pipeline. It becomes the one stage of a model without stages, in a new
  checkpoint under `--out`. This reads the whole state into host memory.

Every step of the directory is converted. A checkpoint of a run that drew its
frozen parameters from a seed is refused: it does not hold them, and a seed
gives other weights now. Runs on the CPU.
"""

import argparse
import json
import os
import pathlib
import sys


def _is_step(path: pathlib.Path) -> bool:
  return path.is_dir() and path.name.isdigit() and (path / "meta" / "metadata").exists()


def _record(old: dict, stages: list[int]) -> dict:
  new = {k: v for k, v in old.items() if k != "structure"}
  new["stages"] = stages
  return new


def convert(directory: str, out: str = "") -> list[str]:
  """Converts every step of the checkpoint in `directory`; returns one line per
  step saying what was done."""
  import jax  # pylint: disable=g-import-not-at-top
  import orbax.checkpoint as ocp  # pylint: disable=g-import-not-at-top

  from jax_titan.trainer import checkpoint  # pylint: disable=g-import-not-at-top

  source = pathlib.Path(directory).absolute()
  if out and os.path.exists(out):
    raise FileExistsError(f"--out={out} exists: give a new directory")
  steps = sorted((p for p in source.iterdir() if _is_step(p)), key=lambda p: int(p.name))
  if not steps:
    raise ValueError(f"{source} holds no checkpoint")
  reader = ocp.StandardCheckpointer()
  done, writer = [], None
  for step_dir in steps:
    step = int(step_dir.name)
    record_path = step_dir / "meta" / "metadata"
    old = json.loads(record_path.read_text())
    if "stages" in old:
      done.append(f"step {step}: already records its stages")
      continue
    if str(old.get("frozen_from", "")).startswith("seed "):
      raise ValueError(
          f"step {step} of {source} took its frozen parameters from {old['frozen_from']}, and "
          "a seed gives other weights now: this run cannot be resumed")
    tree = reader.metadata(step_dir / "state").item_metadata.tree
    params = tree[0]
    if not isinstance(params, dict):
      # One tree per stage already: the arrays stay.
      record = _record(old, checkpoint.stage_sizes(params))
      tmp = record_path.with_suffix(".tmp")
      tmp.write_text(json.dumps(record))
      os.replace(tmp, record_path)
      done.append(f"step {step}: {len(params)} stages, record rewritten in place")
      continue
    if not out:
      raise ValueError(
          f"step {step} of {source} holds one tree for the whole model: give --out, a new "
          "directory for the converted checkpoint")
    # The arrays were saved sharded over the run's devices; here they go to the host.
    host = jax.sharding.make_single_device_sharding(jax.local_devices()[0])
    target = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=host), tree)
    params, opt_state = reader.restore(step_dir / "state", target)
    if writer is None:
      writer = checkpoint.Checkpointer(out, save_every=1, keep=len(steps))
    writer.save(step, ((params,), (opt_state,)),
                _record(old, checkpoint.stage_sizes([params])), force=True)
    done.append(f"step {step}: the whole model as one stage, written to {out}")
  reader.close()
  if writer is not None:
    writer.close()
  return done


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("checkpoint_dir", help="A --checkpoint_dir of the trainer.")
  parser.add_argument(
      "--out", default="",
      help="A new directory, for a checkpoint that holds one tree for the whole model.")
  args = parser.parse_args(argv)
  os.environ["JAX_PLATFORMS"] = "cpu"
  for line in convert(args.checkpoint_dir, args.out):
    print(line)
  return 0


if __name__ == "__main__":
  sys.exit(main())
