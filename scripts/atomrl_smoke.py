# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""JAX-Titan's actor started by AtomRL's driver in the cluster of
scripts/atomrl_run.sh: AtomRL resolves the actor key actor.jax_titan, Ray
places the actor on the JAX image's node by the GPUs and the jax_trainer
resource that the run's config asks for, and the actor takes a two-layer
random Qwen3 through a GRPO step's calls: log-probs, an update, and the export
of its weights to a folder of the host's /dev/shm, which the driver reads.
Runs in AtomRL's image, which has no JAX:

  python3 scripts/atomrl_smoke.py --gpus 4,5,6,7 [--cpu]
"""

import argparse
import json
import pathlib
import tempfile
import urllib.request

import numpy as np
import ray
import torch
from atomrl.controller.ray_cluster import ResourcePool
from atomrl.controller.ray_worker_group import RayWorkerGroup
from atomrl.core.protocol import DataProto
from safetensors import safe_open

# MaxText's qwen3-8b made small, and the config.json of the same model, by which
# the actor names the tensors it exports.
SMALL = {
    "base_emb_dim": 64, "base_mlp_dim": 128, "base_num_query_heads": 4, "base_num_kv_heads": 2,
    "head_dim": 16, "base_num_decoder_layers": 2, "vocab_size": 256,
}
HF_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": 256,
    "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0, "tie_word_embeddings": False, "max_position_embeddings": 4096,
    "attention_bias": False, "torch_dtype": "bfloat16",
}
# A layer's tensors and the three outside the layers, as Qwen3 names them.
TENSORS = 11 * HF_CONFIG["num_hidden_layers"] + 3
ROWS, WIDTH, TEMPERATURE = 8, 24, 0.7
GRPO = {"grpo": {"clip_ratio": 0.2, "kl_coeff": 0.0}, "loss_agg_mode": "token-mean"}


def _config(model_dir: str) -> dict:
  """The parts of AtomRL's config that the actor reads, as the driver passes it."""
  return {
      "policy": {"model_name": model_dir, "learning_rate": 1e-3, "lr_warmup_steps": 0,
                 "max_total_sequence_length": WIDTH, "max_token_len_per_gpu": 64,
                 "max_grad_norm": 1.0, "seed": 0},
      "algorithm": {"name": "grpo", **GRPO},
      "controller": {"ray": {"ref_in_actor": False}},
      "assembly": {"role_options": {"actor": {
          "maxtext_model": "qwen3-8b", "random_init": True, "maxtext_overrides": SMALL}}},
  }


def _batch() -> tuple[dict, dict]:
  """Left-padded rollouts whose responses are the last two thirds of each."""
  rng = np.random.default_rng(0)
  ids = np.zeros((ROWS, WIDTH), np.int64)
  mask = np.zeros((ROWS, WIDTH), np.int64)
  response = np.zeros((ROWS, WIDTH - 1), np.float32)
  for b, n in enumerate(rng.integers(WIDTH // 2, WIDTH + 1, ROWS)):
    ids[b, WIDTH - n:] = rng.integers(1, HF_CONFIG["vocab_size"], n)
    mask[b, WIDTH - n:] = 1
    response[b, WIDTH - n + n // 3 - 1:] = 1
  return ({"input_ids": ids, "attention_mask": mask},
          {"response_mask": response, "advantages": rng.standard_normal(ROWS).astype(np.float32)})


def _proto(tensors: dict, meta: dict) -> DataProto:
  return DataProto(tensors={k: torch.from_numpy(np.asarray(v)) for k, v in tensors.items()},
                   meta=meta)


def _devices(worker) -> dict:
  """What the actor's process sees: its JAX devices and GPU variables."""
  # pylint: disable=g-import-not-at-top
  import os

  import jax

  return {"platform": jax.devices()[0].platform, "devices": jax.local_device_count(),
          **{k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                                            "ROCR_VISIBLE_DEVICES")},
          "policy": type(worker.policy).__name__}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--gpus", required=True,
                      help="the actor's GPUs, the JAX node's HIP_VISIBLE_DEVICES")
  parser.add_argument("--cpu", action="store_true",
                      help="the actor's JAX runs on CPU, where Ray numbers the GPUs from 0")
  args = parser.parse_args()
  gpu_ids = args.gpus.split(",")
  gpus = len(gpu_ids)

  ray.init(address="auto", log_to_driver=True)
  resources = ray.cluster_resources()
  assert resources.get("jax_trainer", 0) >= 1, f"no node offers jax_trainer: {resources}"
  trainer_nodes = {n["NodeID"] for n in ray.nodes()
                   if n["Alive"] and n["Resources"].get("jax_trainer")}

  with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="atomrl_smoke_") as shared:
    model_dir = pathlib.Path(shared, "model")
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(HF_CONFIG))

    group = RayWorkerGroup(None, ResourcePool("actor", num_gpus=gpus), 1,
                           {"config": _config(str(model_dir))}, role_key="actor.jax_titan",
                           gpus_per_worker=gpus, resources={"jax_trainer": 1})
    group.start()
    try:
      (placed,) = group.execute_all_sync("get_colocation_info")
      assert placed["node_id"] in trainer_nodes, f"placed off the JAX node: {placed}"
      assert len(placed["gpu_ids"]) == gpus, placed
      assert args.cpu or sorted(placed["gpu_ids"], key=int) == gpu_ids, (placed, gpu_ids)
      assert group.execute_all_sync("setup_distributed", 0, 1, "", 0) == [True]
      group.execute_all_sync("init_model")
      (seen,) = ray.get([a.__ray_call__.remote(_devices) for a in group.actors])
      assert seen["devices"] == gpus and (seen["platform"] == "cpu") == args.cpu, seen
      assert not (seen["HIP_VISIBLE_DEVICES"] or seen["ROCR_VISIBLE_DEVICES"]), seen
      assert seen["CUDA_VISIBLE_DEVICES"] == ",".join(placed["gpu_ids"]), (seen, placed)

      query, train = _batch()
      (out,) = group.execute_all_sync(
          "compute_log_probs", _proto(query, {"temperature": TEMPERATURE}))
      log_probs = out["log_probs"].numpy()
      assert log_probs.shape == (ROWS, WIDTH - 1) and np.isfinite(log_probs).all()
      response = train["response_mask"]
      meta = {"algorithm": "grpo", "algo_config": GRPO, "dp_size": 1,
              "batch_num_tokens": float(response.sum()), "global_batch_size": ROWS,
              "temperature": TEMPERATURE}
      (metrics,) = group.execute_all_sync("update_policy", _proto(
          {**query, **train, "old_log_probs": log_probs, "rollout_log_probs": log_probs}, meta))
      assert np.isfinite(metrics["loss"]) and metrics["grad_norm"] > 0, metrics

      (export,) = group.execute_all_sync("export_state_dict_safetensors", shared + "/weights")
      index = json.loads(pathlib.Path(shared, "weights", "model.safetensors.index.json")
                         .read_text())["weight_map"]
      assert len(index) == export["num_params"] == TENSORS, (len(index), export)
      for shard in set(index.values()):
        with safe_open(f"{shared}/weights/{shard}", framework="pt") as f:
          assert all(f.get_tensor(k).dtype == torch.bfloat16 for k in f.keys())
      with urllib.request.urlopen(export["weight_url"] + "/model.safetensors.index.json") as r:
        assert json.loads(r.read())["weight_map"] == index
      group.execute_all_sync("cleanup")
    finally:
      group.stop()

  print(json.dumps({"placed": placed, "seen": seen, "loss": metrics["loss"],
                    "grad_norm": metrics["grad_norm"], "exported": export["num_params"],
                    "weight_url": export["weight_url"]}, default=str, indent=1))
  print("smoke: ok")


if __name__ == "__main__":
  main()
