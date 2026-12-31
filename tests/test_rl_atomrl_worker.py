"""JaxActorWorker, JAX-Titan as AtomRL's actor, on 8 CPU devices: the calls of
AtomRL's controller on DataProtos, the update's loss against AtomRL's own, the
weight exports and the checkpoints. Needs the maxtext extra, torch and AtomRL."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tomllib
import types
import urllib.request

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("maxtext", "torch", "atomrl")),
    reason="needs the maxtext extra, torch and AtomRL")

SMALL = {
    "base_emb_dim": 64, "base_mlp_dim": 128, "base_num_query_heads": 4, "base_num_kv_heads": 2,
    "head_dim": 16, "base_num_decoder_layers": 2, "vocab_size": 256, "dtype": "float32",
    "weight_dtype": "float32", "matmul_precision": "highest",
}
ROWS, WIDTH = 6, 20
LENGTHS = [20, 13, 7, 16, 9, 18]
TEMPERATURE = 0.7
GRPO = {"grpo": {"clip_ratio": 0.2, "kl_coeff": 0.05}, "kl_penalty": "low_var_kl",
        "loss_agg_mode": "token-mean"}


def _hf_config(cfg) -> dict:
  return {
      "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": cfg.vocab_size,
      "hidden_size": cfg.emb_dim, "intermediate_size": cfg.mlp_dim,
      "num_hidden_layers": cfg.num_decoder_layers, "num_attention_heads": cfg.num_query_heads,
      "num_key_value_heads": cfg.num_kv_heads, "head_dim": cfg.head_dim,
      "rms_norm_eps": cfg.normalization_layer_epsilon, "rope_theta": float(cfg.rope_max_timescale),
      "tie_word_embeddings": bool(cfg.logits_via_embedding), "max_position_embeddings": 4096,
      "attention_bias": False, "torch_dtype": "float32",
  }


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
  from jax_titan.models.adapters import maxtext as mt  # pylint: disable=g-import-not-at-top

  path = tmp_path_factory.mktemp("qwen3")
  (path / "config.json").write_text(json.dumps(_hf_config(mt.config("qwen3-8b", **SMALL))))
  return path


def _config(model_dir, **actor) -> dict:
  return {
      "policy": {"model_name": str(model_dir), "learning_rate": 1e-3, "lr_warmup_steps": 2,
                 "max_total_sequence_length": 32, "max_token_len_per_gpu": 8,
                 "max_grad_norm": 1.0, "seed": 0},
      "algorithm": {"name": "grpo", "grpo": {"kl_coeff": 0.05}},
      "controller": {"ray": {"ref_in_actor": True}},
      "assembly": {"role_options": {"actor": {
          "maxtext_model": "qwen3-8b", "random_init": True, "maxtext_overrides": SMALL, **actor}}},
  }


def _worker(config):
  from jax_titan.rl.atomrl_worker import JaxActorWorker  # pylint: disable=g-import-not-at-top

  worker = JaxActorWorker(0, 1, config)
  assert worker.setup_distributed(0, 1, "127.0.0.1", 29500)
  worker.init_model()
  return worker


@pytest.fixture(scope="module")
def shared(model_dir):
  """A worker the tests read without changing."""
  worker = _worker(_config(model_dir))
  yield worker
  worker.cleanup()


@pytest.fixture
def fresh(model_dir):
  worker = _worker(_config(model_dir))
  yield worker
  worker.cleanup()


def _proto(tensors, meta=None):
  import torch  # pylint: disable=g-import-not-at-top
  from atomrl.core.protocol import DataProto  # pylint: disable=g-import-not-at-top

  return DataProto(tensors={k: torch.from_numpy(np.asarray(v)) for k, v in tensors.items()},
                   meta=dict(meta or {}))


def _rollouts(seed=0):
  """Left-padded sequences, and each one's response: all but its first third."""
  rng = np.random.default_rng(seed)
  ids = np.zeros((ROWS, WIDTH), np.int64)
  mask = np.zeros((ROWS, WIDTH), np.int64)
  response = np.zeros((ROWS, WIDTH - 1), np.float32)
  for b, n in enumerate(LENGTHS):
    ids[b, WIDTH - n:] = rng.integers(1, 256, n)
    mask[b, WIDTH - n:] = 1
    response[b, WIDTH - n + n // 3 - 1:] = 1  # entry j is about token j + 1
  return ids, mask, response


def _alone(worker, ids):
  """Each sequence's log-probs and entropies with the model run on it alone."""
  import jax  # pylint: disable=g-import-not-at-top

  params = worker.policy.params
  lp = np.zeros((ROWS, WIDTH - 1), np.float32)
  ent = np.zeros((ROWS, WIDTH - 1), np.float32)
  for b, n in enumerate(LENGTHS):
    tokens = ids[b, WIDTH - n:].astype(np.int32)
    logits, _ = worker.policy.logits_fn(params, tokens[None], np.arange(n)[None], np.ones((1, n)))
    logp = np.asarray(jax.nn.log_softmax(np.asarray(logits[0], np.float32) / TEMPERATURE))
    lp[b, WIDTH - n:] = logp[np.arange(n - 1), tokens[1:]]
    ent[b, WIDTH - n:] = -(np.exp(logp) * logp).sum(-1)[:-1]
  return lp, ent


def test_a_driver_without_jax_imports_the_actor():
  # A module that is None in sys.modules fails to import.
  code = "\n".join([
      "import sys",
      "for name in ('jax', 'jaxlib', 'torch'):",
      "  sys.modules[name] = None",
      "from jax_titan.rl import atomrl_rdma, atomrl_worker, sync",
      "from jax_titan.rl.sync import shared_folder, vllm_nccl",
      "print(sorted(atomrl_worker.JaxActorWorker.capabilities))",
  ])
  out = subprocess.run([sys.executable, "-c", code], env=dict(os.environ), check=True,
                       capture_output=True, text=True).stdout
  assert "weight_sync:generic" in out


def test_the_actor_takes_atomrls_trainer_contract():
  """AtomRL's conformance check: every call its controller makes, for what the
  actor declares, binds to the actor's signatures."""
  from atomrl.architecture.abc.worker_roles import actor_contract_gaps  # pylint: disable=g-import-not-at-top
  from atomrl.controller.worker_group_factory import resolve_worker_class  # pylint: disable=g-import-not-at-top
  from jax_titan.rl.atomrl_worker import JaxActorWorker  # pylint: disable=g-import-not-at-top

  assert actor_contract_gaps(JaxActorWorker) == []
  # As the entry point actor.jax_titan names it.
  assert resolve_worker_class("jax_titan.rl.atomrl_worker:JaxActorWorker") is JaxActorWorker


def test_atomrls_example_run_of_the_actor_passes_its_setup_checks(monkeypatch, tmp_path):
  """AtomRL's example run of this actor names it by its entry point, sets only
  options it reads, and asks only for what it declares."""
  # pylint: disable=g-import-not-at-top
  import atomrl
  from atomrl.core.config import AtomRLConfig
  from atomrl.trainer.option_paths import TrainerPath, check_setup
  from jax_titan.rl import atomrl_worker

  path = (pathlib.Path(atomrl.__file__).parents[1] / "examples" / "JaxTitan" / "configs" /
          "grpo_qwen3_8b_base_jax_titan_vllm_tp4.yaml")
  if not path.is_file():
    pytest.skip(f"AtomRL at {path.parents[3]} has no examples directory")
  monkeypatch.setenv("DATA_ROOT", str(tmp_path))
  monkeypatch.setenv("MAXTEXT_CKPT", str(tmp_path / "qwen3-8b" / "0" / "items"))
  cfg = AtomRLConfig.from_yaml(path)
  project = tomllib.loads((pathlib.Path(__file__).parents[1] / "pyproject.toml").read_text())
  roles = project["project"]["entry-points"]["atomrl.worker_roles"]
  assert roles[cfg.assembly.role_impl_keys["actor"]] == (
      "jax_titan.rl.atomrl_worker:JaxActorWorker")
  assert set(cfg.assembly.role_options["actor"]) <= set(atomrl_worker.OPTIONS)
  check_setup(cfg, TrainerPath("rl", rollout="ray_http",
                               actor_capabilities=atomrl_worker.JaxActorWorker.capabilities,
                               actor="JaxActorWorker"))
  # An ATOM rollout samples from the tokenizer's vocabulary, which the actor scores over.
  cfg.policy.generation_backend = "atom"
  check_setup(cfg, TrainerPath("rl", rollout="ray_http",
                               actor_capabilities=atomrl_worker.JaxActorWorker.capabilities,
                               actor="JaxActorWorker"))


def test_log_probs_are_each_sequence_alone_and_the_reference_starts_equal(fresh):
  ids, mask, _ = _rollouts()
  out = fresh.compute_log_probs(_proto({"input_ids": ids, "attention_mask": mask},
                                       {"calculate_entropy": True, "temperature": TEMPERATURE}))
  assert set(out.tensors) == {"log_probs", "input_ids", "entropy"}
  assert out.meta["temperature"] == TEMPERATURE
  lp, ent = _alone(fresh, ids)
  np.testing.assert_allclose(out["log_probs"].numpy(), lp, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(out["entropy"].numpy(), ent, rtol=1e-5, atol=1e-5)
  ref = fresh.compute_ref_log_probs(_proto({"input_ids": ids, "attention_mask": mask},
                                           {"temperature": TEMPERATURE}))
  assert set(ref.tensors) == {"log_probs", "input_ids"}
  np.testing.assert_array_equal(ref["log_probs"].numpy(), out["log_probs"].numpy())


def test_an_atom_rollouts_vocabulary_is_the_one_scored(model_dir):
  """With AtomRL's sampled_logprob_vocab_size, which its driver sets for an ATOM
  rollout, the log-probs are over the tokenizer's columns alone, and the
  entropy, as AtomRL's, over every column."""
  import jax  # pylint: disable=g-import-not-at-top

  config = _config(model_dir)
  config["policy"]["training"] = {"sampled_logprob_vocab_size": 200}
  worker = _worker(config)
  try:
    ids, mask, _ = _rollouts()
    ids = np.minimum(ids, 199)  # the tokens such a rollout samples
    out = worker.compute_log_probs(_proto({"input_ids": ids, "attention_mask": mask},
                                          {"calculate_entropy": True, "temperature": TEMPERATURE}))
    params = worker.policy.params
    for b, n in enumerate(LENGTHS):
      tokens = ids[b, WIDTH - n:].astype(np.int32)
      logits, _ = worker.policy.logits_fn(params, tokens[None], np.arange(n)[None],
                                          np.ones((1, n)))
      logp = np.asarray(jax.nn.log_softmax(np.asarray(logits[0], np.float32)[:, :200] /
                                           TEMPERATURE))
      np.testing.assert_allclose(out["log_probs"].numpy()[b, WIDTH - n:],
                                 logp[np.arange(n - 1), tokens[1:]], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out["entropy"].numpy(), _alone(worker, ids)[1], rtol=1e-5,
                               atol=1e-5)
  finally:
    worker.cleanup()


def _atomrl_loss(log_probs, tensors, meta):
  """AtomRL's actor loss and metrics on the whole batch."""
  import torch  # pylint: disable=g-import-not-at-top
  from atomrl.algorithms.score_centering import NO_SCORE_CENTERING  # pylint: disable=g-import-not-at-top
  from atomrl.workers.actor_worker import AtomActorWorker  # pylint: disable=g-import-not-at-top

  owner = types.SimpleNamespace(_pol_meta=meta, _sc=NO_SCORE_CENTERING, _engine=None,
                                _mismatch_metrics=AtomActorWorker._mismatch_metrics)
  data = {k: torch.from_numpy(np.asarray(v)) for k, v in tensors.items()}
  loss, metrics = AtomActorWorker._policy_loss_fn(
      owner, {"log_probs": torch.from_numpy(log_probs)}, data)
  return float(loss), metrics


def test_the_update_takes_atomrls_loss_of_the_algorithm_in_its_meta(fresh):
  from jax_titan.rl import optim  # pylint: disable=g-import-not-at-top

  ids, mask, response = _rollouts()
  rng = np.random.default_rng(1)
  current, _ = _alone(fresh, ids)
  noise = rng.standard_normal(current.shape).astype(np.float32)
  tensors = {
      "input_ids": ids, "attention_mask": mask, "response_mask": response,
      "old_log_probs": (current + 0.3 * noise * response).astype(np.float32),
      "advantages": rng.standard_normal(ROWS).astype(np.float32),
      "ref_log_probs": (current - 0.2 * np.abs(noise) * response).astype(np.float32),
      "rollout_log_probs": (current + 0.1 * noise * response).astype(np.float32),
  }
  meta = {"algorithm": "grpo", "algo_config": GRPO, "dp_size": 1,
          "batch_num_tokens": float(response.sum()), "global_batch_size": ROWS,
          "temperature": TEMPERATURE}
  want_loss, want = _atomrl_loss(current, tensors, meta)

  metrics = fresh.update_policy(_proto(tensors, meta))
  assert set(metrics) == {"loss", "ppo_kl_sum", "ppo_kl_tok", "rollout_corr_kl_sum",
                          "rollout_corr_kl_tok", "mismatch_abs_sum", "mismatch_k3_sum",
                          "mismatch_chi2_tok_sum", "mismatch_chi2_seq_sum", "mismatch_seq_n",
                          "mismatch_tail_sum", "mismatch_tok", "grad_norm", "lr"}
  np.testing.assert_allclose(metrics["loss"], want_loss, rtol=1e-4, atol=1e-6)
  for key in ("ppo_kl_sum", "rollout_corr_kl_sum", "mismatch_abs_sum", "mismatch_k3_sum"):
    np.testing.assert_allclose(metrics[key], want[key], rtol=1e-4, atol=1e-5)
  for key in ("ppo_kl_tok", "rollout_corr_kl_tok", "mismatch_tok", "mismatch_seq_n"):
    assert metrics[key] == want[key]
  assert np.isfinite(metrics["grad_norm"]) and metrics["grad_norm"] > 0
  schedule = optim.Schedule.from_policy(fresh.config["policy"])
  assert metrics["lr"] == schedule(1) == 1e-3

  # The policy moved; the reference stayed with the initial weights.
  query = _proto({"input_ids": ids, "attention_mask": mask}, {"temperature": TEMPERATURE})
  after = fresh.compute_log_probs(query)["log_probs"].numpy()
  assert np.abs(after - current).max() > 1e-4
  np.testing.assert_allclose(fresh.compute_ref_log_probs(query)["log_probs"].numpy(), current,
                             rtol=1e-5, atol=1e-5)


def test_the_update_can_take_tunixs_loss(model_dir):
  """`policy_loss: tunix` takes Tunix's loss of the config named: here GRPO's
  with a token mean and no reference KL, AtomRL's loss for GRPO, so the same
  step from the same weights, with Tunix's figures besides. The reference's
  log-probs reach it only where AtomRL computes them, with a KL; without, it
  sends zeros."""
  pytest.importorskip("tunix.rl.algo.algo_core")
  tunix_config = {"beta": 0.0, "epsilon_high": 0.28, "loss_agg_mode": "token-mean",
                  "use_rollout_logps": False}
  without_kl = _config(model_dir, policy_loss="tunix", tunix_config=tunix_config)
  without_kl["algorithm"]["grpo"]["kl_coeff"] = 0.0
  workers = [_worker(_config(model_dir, policy_loss="tunix", tunix_config=tunix_config)),
             _worker(without_kl), _worker(_config(model_dir))]
  try:
    ids, mask, response = _rollouts()
    rng = np.random.default_rng(1)
    current, _ = _alone(workers[0], ids)
    noise = rng.standard_normal(current.shape).astype(np.float32)
    tensors = {
        "input_ids": ids, "attention_mask": mask, "response_mask": response,
        "old_log_probs": (current + 0.3 * noise * response).astype(np.float32),
        "advantages": rng.standard_normal(ROWS).astype(np.float32),
        "ref_log_probs": (current - 0.2 * np.abs(noise) * response).astype(np.float32),
    }
    meta = {"algorithm": "grpo", "algo_config": {"grpo": {"clip_ratio": 0.2},
                                                 "loss_agg_mode": "token-mean"},
            "dp_size": 1, "batch_num_tokens": float(response.sum()), "global_batch_size": ROWS,
            "temperature": TEMPERATURE}
    got, got_without_kl, want = (w.update_policy(_proto(tensors, meta)) for w in workers)
    assert got["tunix/kl"] > 0 and got_without_kl["tunix/kl"] == 0
    for key in ("loss", "grad_norm", "ppo_kl_sum", "ppo_kl_tok", "lr"):
      for metrics in (got, got_without_kl):
        np.testing.assert_allclose(metrics[key], want[key], rtol=1e-5, atol=1e-7, err_msg=key)
    query = _proto({"input_ids": ids, "attention_mask": mask}, {"temperature": TEMPERATURE})
    after = [w.compute_log_probs(query)["log_probs"].numpy() for w in workers]
    assert np.abs(after[-1] - current).max() > 1e-4
    for each in after[:-1]:
      np.testing.assert_allclose(each, after[-1], rtol=1e-5, atol=1e-5)
  finally:
    for w in workers:
      w.cleanup()


def test_what_the_tunix_loss_option_refuses(model_dir):
  pytest.importorskip("tunix.rl.algo.algo_core")
  from jax_titan.rl.atomrl_worker import JaxActorWorker  # pylint: disable=g-import-not-at-top

  without_reference = _config(model_dir, policy_loss="tunix")  # GRPOConfig's beta is 0.04
  without_reference["algorithm"]["grpo"]["kl_coeff"] = 0.0
  for config, error, match in [
      (_config(model_dir, policy_loss="verl"), ValueError, "atomrl or tunix"),
      (_config(model_dir, tunix_algorithm="dapo"), ValueError, "only policy_loss: tunix"),
      (_config(model_dir, policy_loss="tunix", tunix_algorithm="drgrpo"), NotImplementedError,
       "sequence-mean-token-scale"),
      (without_reference, ValueError, "kl_coeff above 0"),
  ]:
    with pytest.raises(error, match=match):
      JaxActorWorker(0, 1, config).init_model()


def test_per_token_arrays_align_as_atomrls_loss_reads_them():
  from jax_titan.rl.atomrl_worker import _aligned  # pylint: disable=g-import-not-at-top

  full = np.arange(12).reshape(2, 6)
  np.testing.assert_array_equal(_aligned("response_mask", full, 5), full[:, 1:])
  np.testing.assert_array_equal(_aligned("old_log_probs", full, 5), full[:, :5])
  np.testing.assert_array_equal(_aligned("advantages", np.ones(2), 5), np.ones(2))
  np.testing.assert_array_equal(_aligned("advantages", full, 5), full[:, :5])


def test_the_file_export_is_atomrls_and_served_over_http(shared, tmp_path):
  from jax_titan.models import weights  # pylint: disable=g-import-not-at-top
  from jax_titan.rl import hf  # pylint: disable=g-import-not-at-top

  (tmp_path / "model-00009-of-00009.safetensors").write_bytes(b"stale")
  out = shared.export_state_dict_safetensors(str(tmp_path), max_shard_bytes=64 << 10)
  config = hf.hf_config(shared.config["policy"]["model_name"])
  want = dict(hf.Export(shared._cfg, config).tensors(shared.policy.params))
  assert out["writer"] and out["num_params"] == len(want)
  assert out["total_bytes"] == sum(v.nbytes for v in want.values())
  assert out["num_shards"] == len(list(tmp_path.glob("model-*.safetensors"))) > 1
  assert not (tmp_path / "model-00009-of-00009.safetensors").exists()
  read = weights.read(tmp_path)
  assert set(read) == set(want)
  for name, value in want.items():
    assert str(read[name].dtype) == "bfloat16"
    np.testing.assert_array_equal(read[name], value)
  with urllib.request.urlopen(out["weight_url"] + "/model.safetensors.index.json") as response:
    served = json.loads(response.read())
  assert served == json.loads((tmp_path / "model.safetensors.index.json").read_text())

  name = sorted(want)[0]
  only = shared.export_state_dict_safetensors(str(tmp_path / "one"), include_names=[name],
                                              publish_http=False)
  assert (only["num_params"], only["num_shards"], only["weight_url"]) == (1, 1, "")
  assert list(weights.read(tmp_path / "one")) == [name]


def test_the_generic_calls_drive_a_sender(shared, tmp_path):
  from jax_titan.models import weights  # pylint: disable=g-import-not-at-top

  configs = shared.weight_sync_setup("shared_folder", [{"ranks": 2}, {"ranks": 2}],
                                     {"path": str(tmp_path)})
  assert configs == [{"path": str(tmp_path)}] * 2
  assert shared.weight_sync_connect()
  with pytest.raises(RuntimeError, match=r"weight_sync_prepare\(4\)"):
    shared.weight_sync_send(4)
  assert shared.weight_sync_prepare(4) == {"path": str(tmp_path), "version": 4}
  stats = shared.weight_sync_send(4)
  assert stats["writer"] and stats["version"] == 4 and stats["tensors"] > 0
  assert len(weights.read(tmp_path)) == stats["tensors"]
  assert shared.weight_sync_close()
  with pytest.raises(RuntimeError, match="weight_sync_setup"):
    shared.weight_sync_prepare(5)


def test_checkpoints_restore_the_policy_and_return_the_step(fresh, tmp_path):
  import jax  # pylint: disable=g-import-not-at-top

  ids, mask, response = _rollouts(2)
  current, _ = _alone(fresh, ids)
  update = _proto({"input_ids": ids, "attention_mask": mask, "response_mask": response,
                   "old_log_probs": current, "advantages": np.linspace(-1, 1, ROWS, dtype=np.float32)},
                  {"algorithm": "grpo", "algo_config": {"loss_agg_mode": "token-mean"},
                   "batch_num_tokens": float(response.sum()), "temperature": TEMPERATURE})
  fresh.update_policy(update)
  root = tmp_path / "ckpt"
  assert fresh.save_checkpoint(str(root / "global_step_1" / "actor"), global_step=1)
  saved = jax.device_get(fresh.policy.params)
  fresh.update_policy(update)
  assert fresh.policy.step == 2
  assert fresh.load_checkpoint(str(root / "global_step_1" / "actor")) == 1
  assert fresh.policy.step == 1
  jax.tree.map(np.testing.assert_array_equal, jax.device_get(fresh.policy.params), saved)

  for step in (2, 3, 4):
    (root / f"global_step_{step}" / "actor").mkdir(parents=True)
  # Step 4's save crashed: it goes first, and does not count among the two kept.
  assert fresh.prune_checkpoints(str(root), 2, discard_step=4) == [
      str(root / "global_step_4"), str(root / "global_step_1")]
  assert fresh.prune_checkpoints(str(root), 1) == [str(root / "global_step_2")]
  with pytest.raises(FileNotFoundError, match="no JAX actor checkpoint"):
    fresh.load_checkpoint(str(root / "global_step_3" / "actor"))

  # Before a save: step 6, newer than the committed step 5, is a crashed save's
  # leftover and goes; 5 stays though it is the oldest, and 3 makes room.
  for step in (5, 6):
    (root / f"global_step_{step}" / "actor").mkdir(parents=True)
  assert fresh.prune_checkpoints(str(root), 1, discard_step=None, committed_step=5) == [
      str(root / "global_step_6"), str(root / "global_step_3")]
  # After a save, a newer directory may be a rewound run's commit: drop_newer=False keeps 8.
  for step in (7, 8):
    (root / f"global_step_{step}" / "actor").mkdir(parents=True)
  assert fresh.prune_checkpoints(str(root), 2, committed_step=7, drop_newer=False) == [
      str(root / "global_step_5")]


def test_atomrls_controller_saves_and_resumes_the_actor(fresh, tmp_path):
  """AtomRL's checkpoint callback saves a step through the actor, and its
  trainer resumes from it, which it refuses unless what the save returned
  agrees with the actor's `get_checkpoint_commit`."""
  from atomrl.core.config import AtomRLConfig  # pylint: disable=g-import-not-at-top
  from atomrl.trainer.callbacks import CheckpointCallback  # pylint: disable=g-import-not-at-top
  from atomrl.trainer.rl_trainer import RLTrainer  # pylint: disable=g-import-not-at-top

  class Group:
    """AtomRL's worker group, over the actor in this process."""

    def execute_all_sync(self, method, *args, **kwargs):
      return [getattr(fresh, method)(*args, **kwargs)]

  config = AtomRLConfig()
  config.checkpointing.checkpoint_dir = str(tmp_path)
  trainer = object.__new__(RLTrainer)
  trainer.__dict__.update(config=config, _actor_wg=Group(), _rollout_weight_version=0)
  callback = CheckpointCallback(str(tmp_path), save_interval=1, save_total_limit=1)
  for step in (1, 2):
    callback._save_ray_controller_checkpoint(trainer, step, {})  # pylint: disable=protected-access
  assert [p.name for p in tmp_path.glob("global_step_*")] == ["global_step_2"]
  trainer._try_resume_ray_checkpoint()  # pylint: disable=protected-access
  assert trainer._resume_step == 2  # pylint: disable=protected-access


def test_what_the_jax_actor_refuses(shared, model_dir):
  ids, mask, response = _rollouts()
  with pytest.raises(NotImplementedError, match="CUDA IPC"):
    shared.update_weights_ipc_send(bucket_size_mb=64, use_shm=False, version=1)
  with pytest.raises(NotImplementedError, match="task_type=sft"):
    shared.update_policy(_proto({"input_ids": ids}, {"task_type": "sft"}))
  with pytest.raises(NotImplementedError, match="without old_log_probs"):
    shared.update_policy(_proto({"input_ids": ids, "attention_mask": mask}))
  with pytest.raises(NotImplementedError, match="routing replay"):
    shared.compute_log_probs(_proto({"input_ids": ids, "attention_mask": mask,
                                     "rollout_routed_experts": np.zeros((ROWS, WIDTH - 1, 2, 2))}))
  with pytest.raises(NotImplementedError, match="one worker with every GPU"):
    shared.setup_distributed(0, 2, "127.0.0.1", 29500)
  shared.setup_distributed(0, 1, "127.0.0.1", 29500)

  from jax_titan.rl.atomrl_worker import JaxActorWorker  # pylint: disable=g-import-not-at-top

  bare = JaxActorWorker(0, 1, _config(model_dir, lora_rank=8))
  with pytest.raises(ValueError, match=r"\['lora_rank'\]"):
    bare.init_model()
  with pytest.raises(RuntimeError, match=r"init_model\(\) must be called before update_policy"):
    bare.update_policy(_proto({"input_ids": ids}))
  assert bare.get_memory_stats()["max_allocated_bytes"] == 0.0


def test_memory_figures_have_atomrls_keys(shared):
  assert set(shared.get_memory_stats()) == {
      "max_reserved_bytes", "max_allocated_bytes", "reserved_bytes", "allocated_bytes",
      "cpu_memory_used_bytes"}
  assert set(shared.free_cached_memory()) == {"reserved_before_bytes", "reserved_after_bytes"}
  assert shared.reset_memory_stats()
  assert shared.get_mp_info()["dp_size"] == 1 and shared.get_is_collect()


# JAX-Titan's own Qwen3 (`model: qwen3`).


def _checkpoint(path, config):
  """A Hugging Face checkpoint in bf16 at `path`, of weights JAX-Titan's Qwen3 draws."""
  from jax_titan.models import qwen3  # pylint: disable=g-import-not-at-top
  from jax_titan.models import weights  # pylint: disable=g-import-not-at-top

  (path / "config.json").write_text(json.dumps(config))
  model = qwen3.Model(qwen3.config_from_hf(config))
  weights.write(path / "model.safetensors", dict(model.hf_tensors(model.init(7))))
  return path


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory, model_dir):
  """The model of `model_dir`'s config."""
  return _checkpoint(tmp_path_factory.mktemp("qwen3-hf"),
                     json.loads((model_dir / "config.json").read_text()))


@pytest.fixture(scope="module")
def checkpoint_128(tmp_path_factory, model_dir):
  """A model whose GEMMs take inputs in whole groups of 128, as the FP8 block
  recipes need."""
  config = {**json.loads((model_dir / "config.json").read_text()), "hidden_size": 128,
            "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 64}
  return _checkpoint(tmp_path_factory.mktemp("qwen3-hf-128"), config)


def _native_config(checkpoint, **actor) -> dict:
  config = _config(checkpoint)
  config["assembly"]["role_options"]["actor"] = {"model": "qwen3", "compute_dtype": "float32",
                                                 **actor}
  return config


def test_jax_titans_qwen3_starts_from_the_checkpoint_and_trains(checkpoint, tmp_path):
  from jax_titan.models import weights  # pylint: disable=g-import-not-at-top

  worker = _worker(_native_config(checkpoint))
  try:
    # The weights are the checkpoint's: widened to float32, they export as they were.
    exported = dict(worker._hf_tensors())
    read = weights.read(checkpoint)
    assert set(exported) == set(read)
    for name, value in read.items():
      np.testing.assert_array_equal(exported[name], value)

    ids, mask, response = _rollouts()
    query = _proto({"input_ids": ids, "attention_mask": mask},
                   {"calculate_entropy": True, "temperature": TEMPERATURE})
    out = worker.compute_log_probs(query)
    current, ent = _alone(worker, ids)
    np.testing.assert_allclose(out["log_probs"].numpy(), current, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out["entropy"].numpy(), ent, rtol=1e-5, atol=1e-5)

    rng = np.random.default_rng(1)
    noise = rng.standard_normal(current.shape).astype(np.float32)
    tensors = {
        "input_ids": ids, "attention_mask": mask, "response_mask": response,
        "old_log_probs": (current + 0.3 * noise * response).astype(np.float32),
        "advantages": rng.standard_normal(ROWS).astype(np.float32),
        "ref_log_probs": (current - 0.2 * np.abs(noise) * response).astype(np.float32),
    }
    meta = {"algorithm": "grpo", "algo_config": GRPO, "dp_size": 1,
            "batch_num_tokens": float(response.sum()), "global_batch_size": ROWS,
            "temperature": TEMPERATURE}
    want_loss, _ = _atomrl_loss(current, tensors, meta)
    metrics = worker.update_policy(_proto(tensors, meta))
    np.testing.assert_allclose(metrics["loss"], want_loss, rtol=1e-4, atol=1e-6)
    assert np.abs(worker.compute_log_probs(query)["log_probs"].numpy() - current).max() > 1e-4
    np.testing.assert_allclose(worker.compute_ref_log_probs(query)["log_probs"].numpy(), current,
                               rtol=1e-5, atol=1e-5)

    assert worker.save_checkpoint(str(tmp_path / "actor"), global_step=1)
    saved = json.loads((tmp_path / "actor" / "jax_actor.json").read_text())
    assert saved == {"global_step": 1, "maxtext_model": None, "model": "qwen3"}
  finally:
    worker.cleanup()


def test_quantization_takes_the_recipe_but_in_the_rollouts_bf16_layers(checkpoint_128):
  from jax_titan import ops  # pylint: disable=g-import-not-at-top

  quantized = _native_config(checkpoint_128, compute_dtype="bfloat16",
                             quantization="fp8_block_pow2")
  quantized["quantization"] = {"rollout": {"num_first_layers_in_bf16": 1,
                                           "num_last_layers_in_bf16": 0}}
  workers = [_worker(quantized), _worker(_native_config(checkpoint_128, compute_dtype="bfloat16"))]
  try:
    ids, mask, _ = _rollouts()
    query = _proto({"input_ids": ids, "attention_mask": mask}, {"temperature": TEMPERATURE})
    ops.reset_selections()
    got = workers[0].compute_log_probs(query)["log_probs"].numpy()
    # Of the two layers, the first computes in BF16 and the second takes the recipe.
    assert {(s.op, s.provider, s.name, s.recipe) for s in ops.selections()} == {
        (op, "native", None, None)
        for op in ("rms_norm", "rope", "attention", "linear", "swiglu")} | {
            ("linear", "xla", f"attn.{n}", "fp8_block_pow2") for n in "qkvo"} | {
                ("swiglu", "xla", "mlp", "fp8_block_pow2")}
    bf16 = workers[1].compute_log_probs(query)["log_probs"].numpy()
    real = mask[:, 1:] > 0
    assert 0 < np.abs(got - bf16)[real].max() < 0.1
  finally:
    for w in workers:
      w.cleanup()


def test_what_jax_titans_qwen3_refuses(checkpoint, model_dir):
  from jax_titan.rl.atomrl_worker import JaxActorWorker  # pylint: disable=g-import-not-at-top

  both = _config(model_dir, model="qwen3")
  neither = _native_config(checkpoint)
  del neither["assembly"]["role_options"]["actor"]["model"]
  unbounded = _native_config(checkpoint)
  del unbounded["policy"]["max_total_sequence_length"]
  bf16 = {"compute_dtype": "bfloat16"}
  for config, match in [
      (both, "names one model"),
      (neither, "names one model"),
      (_native_config(checkpoint, model="llama3"), "is qwen3, JAX-Titan's model for AtomRL"),
      (_native_config(checkpoint, load_parameters_path="/ckpt"), "only maxtext_model reads"),
      (_config(model_dir, quantization="fp8"), "only model: qwen3 reads"),
      (unbounded, "max_total_sequence_length"),
      (_native_config(checkpoint, ops="linear=xla_fp8"),
       "'xla_fp8' is gone: write --quantization=fp8"),
      (_native_config(checkpoint, quantization_exclude="attn.o"),
       "change the region of quantization"),
      (_native_config(checkpoint, quantization="fp8_delayed"), "not 'fp8_delayed'"),
      (_native_config(checkpoint, quantization="fp8"), "takes compute_dtype bfloat16, not float32"),
      (_native_config(checkpoint, **bf16, quantization="fp8", ops="linear=te,swiglu=te"),
       "fp8 on te is wrong with FSDP"),
      (_native_config(checkpoint, **bf16, quantization="fp8_block"),
       r"cannot run on attn\.q:\n  xla: needs input dimensions that are multiples of 128, "
       r"not \[64\]"),
      (_native_config(checkpoint, **bf16, quantization="fp8", quantization_include="router"),
       "router names no linear layer; the model's linear layers are attn.k, attn.o, attn.q, "
       "attn.v, mlp"),
  ]:
    with pytest.raises((ValueError, NotImplementedError), match=match):
      JaxActorWorker(0, 1, config).init_model()
