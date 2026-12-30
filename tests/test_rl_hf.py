"""jax_titan.rl.hf: a MaxText model exported to Hugging Face's layout is the same
model in transformers, which is what a rollout engine loads. Needs the maxtext
extra and transformers with torch."""

import importlib.util
import json

import numpy as np
import pytest

from jax_titan.models import weights
from jax_titan.models.config import AdapterConfig
from jax_titan.rl import hf

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("maxtext") is None, reason="needs the maxtext extra")

SMALL = {
    "base_emb_dim": 64, "base_mlp_dim": 128, "base_num_query_heads": 4, "base_num_kv_heads": 2,
    "head_dim": 16, "base_num_decoder_layers": 2, "vocab_size": 256, "max_target_length": 32,
    "per_device_batch_size": 1, "dtype": "float32", "weight_dtype": "float32",
    "matmul_precision": "highest",
}


def _hf_config(name, cfg) -> dict:
  config = {
      "vocab_size": cfg.vocab_size, "hidden_size": cfg.emb_dim, "intermediate_size": cfg.mlp_dim,
      "num_hidden_layers": cfg.num_decoder_layers, "num_attention_heads": cfg.num_query_heads,
      "num_key_value_heads": cfg.num_kv_heads, "head_dim": cfg.head_dim,
      "rms_norm_eps": cfg.normalization_layer_epsilon, "rope_theta": float(cfg.rope_max_timescale),
      "tie_word_embeddings": bool(cfg.logits_via_embedding), "max_position_embeddings": 4096,
      "attention_bias": False, "torch_dtype": "float32",
  }
  if name.startswith("llama3.1"):
    config.update(architectures=["LlamaForCausalLM"], model_type="llama", rope_scaling={
        "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192})
  else:
    config.update(architectures=["Qwen3ForCausalLM"], model_type="qwen3")
  return config


@pytest.mark.parametrize("name", ["qwen3-8b", "llama3.1-8b"])
def test_export_is_the_same_model_in_transformers(name, tmp_path):
  torch = pytest.importorskip("torch")
  transformers = pytest.importorskip("transformers")
  import jax  # pylint: disable=g-import-not-at-top
  from jax_titan.models.adapters import maxtext as mt  # pylint: disable=g-import-not-at-top

  cfg = mt.config(name, **SMALL)
  model = mt.AdapterModel(AdapterConfig("maxtext", name), cfg, mt.mesh(cfg, jax.devices()[:1]))
  (params,) = model.init(0)
  config = _hf_config(name, cfg)
  tensors = dict(hf.Export(cfg, config).tensors(params, dtype="float32"))

  hf_model = transformers.AutoModelForCausalLM.from_config(
      transformers.AutoConfig.for_model(**config), torch_dtype=torch.float32)
  hf_model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in tensors.items()}, strict=True)
  tokens = np.random.default_rng(0).integers(1, cfg.vocab_size, (2, 12)).astype(np.int32)
  with torch.no_grad():
    want = hf_model(torch.from_numpy(tokens.astype(np.int64))).logits.numpy()
  got, _ = model.logits(params, tokens, np.broadcast_to(np.arange(12), (2, 12)), np.ones((2, 12)))
  np.testing.assert_allclose(np.asarray(got), want, rtol=1e-4, atol=1e-4)

  # In bf16, the fp32 weights rounded to nearest even, as the host rounds them,
  # written as a sharded checkpoint and read back.
  bf16 = dict(hf.Export(cfg, config).tensors(params))
  for k, v in bf16.items():
    np.testing.assert_array_equal(v.view(np.uint16), tensors[k].astype(v.dtype).view(np.uint16))
  files = hf.write_safetensors(tmp_path, bf16.items(), max_shard_bytes=64 << 10)
  assert len(files) > 1
  index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
  assert set(index["weight_map"]) == set(bf16)
  read = weights.read(tmp_path)
  assert set(read) == set(bf16)
  for k, v in bf16.items():
    assert read[k].dtype == v.dtype and str(v.dtype) == "bfloat16"
    np.testing.assert_array_equal(read[k], v)


def test_only_the_exported_dtype_leaves_the_devices(monkeypatch):
  import jax  # pylint: disable=g-import-not-at-top
  from jax.experimental import multihost_utils  # pylint: disable=g-import-not-at-top
  from jax_titan.models.adapters import maxtext as mt  # pylint: disable=g-import-not-at-top

  name = "qwen3-8b"
  cfg = mt.config(name, **SMALL)
  model = mt.AdapterModel(AdapterConfig("maxtext", name), cfg, mt.mesh(cfg, jax.devices()[:1]))
  (params,) = model.init(0)
  gathered, allgather = [], multihost_utils.process_allgather

  def recording(tree, *args, **kwargs):
    gathered.extend(str(x.dtype) for x in jax.tree.leaves(tree))
    return allgather(tree, *args, **kwargs)

  monkeypatch.setattr(multihost_utils, "process_allgather", recording)
  tensors = dict(hf.Export(cfg, _hf_config(name, cfg)).tensors(params))
  assert np.dtype(cfg.weight_dtype) == np.float32 and len(gathered) == len(tensors)
  assert set(gathered) == {"bfloat16"}


def test_a_new_sync_replaces_the_last_ones_shards(tmp_path):
  hf.write_safetensors(tmp_path, [("a", np.ones(4, np.float32)), ("b", np.ones(4, np.float32))],
                       max_shard_bytes=16)
  assert len(list(tmp_path.glob("model-*.safetensors"))) == 2
  files = hf.write_safetensors(tmp_path, [("a", np.zeros(4, np.float32))])
  assert [f.name for f in files] == ["model-00001-of-00001.safetensors"]
  assert sorted(p.name for p in tmp_path.iterdir()) == [
      "model-00001-of-00001.safetensors", "model.safetensors.index.json"]
  index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
  assert index == {"metadata": {"total_size": 16},
                   "weight_map": {"a": "model-00001-of-00001.safetensors"}}
  np.testing.assert_array_equal(weights.read(tmp_path)["a"], 0)
