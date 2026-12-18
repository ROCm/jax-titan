"""A MaxText model's parameters in its published checkpoint's names and layout.

A rollout engine, vLLM or ATOM, loads a model's Hugging Face checkpoint, so the
weights a trainer sends it, or writes for it, are in that checkpoint's names,
shapes and dtype. MaxText converts its parameters to that layout for each model
family it supports (maxtext/checkpoint_conversion at the adapter's pinned
maxtext-v0.2.5), and raises for a parameter it has no name for: `Export` applies
its mapping and transforms to the parameters in memory, which its converter
reads back from an Orbax checkpoint. `write_safetensors` writes the tensors as
the weight files of a checkpoint directory, without PyTorch.
"""

from collections.abc import Iterable, Iterator, Mapping
import json
import pathlib

import ml_dtypes
import numpy as np

from jax_titan.models import weights


def _dtype(dtype) -> np.dtype:
  return np.dtype(ml_dtypes.bfloat16) if str(dtype) in ("bfloat16", "bf16") else np.dtype(dtype)


def hf_config(path) -> dict:
  """The `config.json` of the checkpoint directory `path`."""
  return json.loads((pathlib.Path(path) / "config.json").read_text())


class Export:
  """The Hugging Face tensors of a MaxText model's parameters.

  `cfg` is the model's MaxText config, `hf_config` the `config.json` of the
  checkpoint the rollout engine loads, as a dict, from which the names and
  shapes follow.
  """

  def __init__(self, cfg, hf_config: Mapping):
    # pylint: disable=g-import-not-at-top
    from maxtext.checkpoint_conversion.utils import hf_shape
    from maxtext.checkpoint_conversion.utils import param_mapping

    name = cfg.model_name
    if not all(name in m for m in (param_mapping.PARAM_MAPPING, param_mapping.HOOK_FNS,
                                   hf_shape.HF_SHAPE)):
      raise NotImplementedError(f"MaxText has no conversion of {name} to Hugging Face")
    config = dict(hf_config)
    self.cfg = cfg
    self.param_map = param_mapping.PARAM_MAPPING[name](config, cfg, cfg.scan_layers)
    self.hook_fns = param_mapping.HOOK_FNS[name](config, cfg, cfg.scan_layers, saving_to_hf=True)
    # A hook of several MaxText parameters, such as an expert's gate and up
    # kernels, takes them together, as MaxText's to_huggingface promotes them.
    for key in list(self.hook_fns):
      if isinstance(key, tuple) and self.param_map.get(key[0]) is not None:
        self.param_map[key] = self.param_map[key[0]]
        for part in key:
          self.param_map.pop(part, None)
    self.shapes = hf_shape.HF_SHAPE[name](config)

  def tensors(self, params, dtype="bfloat16") -> Iterator[tuple[str, np.ndarray]]:
    """`(name, tensor)` of each Hugging Face weight, on the host in `dtype`,
    one MaxText parameter at a time. Each is laid out and cast on its devices,
    so only its bytes in `dtype` leave them."""
    from maxtext.checkpoint_conversion.utils import utils  # pylint: disable=g-import-not-at-top

    dtype = _dtype(dtype)
    cfg = _SavingAs(self.cfg, str(dtype))
    flat = utils.extract_nnx_weights(params)
    for key in utils.validate_and_filter_param_map_keys(self.param_map.keys(), set(flat)):
      weight = [flat[k] for k in key] if isinstance(key, tuple) else flat[key]
      for name, value in utils.process_maxtext_param(key, weight, self.param_map, self.hook_fns,
                                                     self.shapes, cfg):
        yield name, np.asarray(value).astype(dtype, copy=False)


class _SavingAs:
  """A MaxText config whose `weight_dtype` is `dtype`: the dtype MaxText's
  conversion casts a weight to, before it gathers the weight to the host."""

  def __init__(self, cfg, dtype: str):
    self._cfg = cfg
    self.weight_dtype = dtype

  def __getattr__(self, name):
    return getattr(self._cfg, name)


def write_safetensors(directory, tensors: Iterable[tuple[str, np.ndarray]],
                      max_shard_bytes: int = 4 << 30) -> list[pathlib.Path]:
  """Writes `tensors` as AtomRL's file sync lays a checkpoint out: shards of
  at most `max_shard_bytes` (a larger tensor alone),
  `model-0000i-of-0000n.safetensors`, and `model.safetensors.index.json`. The
  shards a previous sync left in `directory` are removed first, and each file
  appears whole, under its name, once written. Returns the shards."""
  directory = pathlib.Path(directory)
  directory.mkdir(parents=True, exist_ok=True)
  for old in [*directory.glob("model-*.safetensors"), *directory.glob("model.safetensors")]:
    old.unlink()
  written, keys, total, current, size = [], [], 0, {}, 0

  def flush():
    nonlocal current, size
    if current:
      temp = directory / f"model-{len(written) + 1:05d}.safetensors.tmp"
      weights.write(temp, current, metadata={"format": "pt"})
      written.append(temp)
      keys.append(list(current))
      current, size = {}, 0

  for name, value in tensors:
    if current and size + value.nbytes > max_shard_bytes:
      flush()
    current[name] = value
    size += value.nbytes
    total += value.nbytes
  flush()
  files, weight_map = [], {}
  for i, (temp, names) in enumerate(zip(written, keys)):
    file = directory / f"model-{i + 1:05d}-of-{len(written):05d}.safetensors"
    temp.replace(file)
    files.append(file)
    weight_map.update(dict.fromkeys(names, file.name))
  index = {"metadata": {"total_size": total}, "weight_map": weight_map}
  (directory / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
  return files
