"""The training budget planner against published and measured numbers."""

import dataclasses
import json
import math
import pathlib

import pytest

from jax_titan.models import llama
from jax_titan.observability import flops as flops_lib
from jax_titan.planning import budget
from jax_titan.planning import comms
from jax_titan.planning import gpus
from jax_titan.planning import memory
from jax_titan.planning import model_index
from jax_titan.planning import models
from jax_titan.planning import step

RESULTS = pathlib.Path(__file__).parent.parent / "docs" / "results" / "2026-11-07"

LLAMA3_70B = {"vocab_size": 128256, "hidden_size": 8192, "num_hidden_layers": 80,
              "num_attention_heads": 64, "num_key_value_heads": 8, "intermediate_size": 28672}
LLAMA3_405B = {"vocab_size": 128256, "hidden_size": 16384, "num_hidden_layers": 126,
               "num_attention_heads": 128, "num_key_value_heads": 8,
               "intermediate_size": 53248}
MIXTRAL_8X7B = {"vocab_size": 32000, "hidden_size": 4096, "num_hidden_layers": 32,
                "num_attention_heads": 32, "num_key_value_heads": 8,
                "intermediate_size": 14336, "num_local_experts": 8, "num_experts_per_tok": 2}


def _hf(tmp_path, name, config) -> models.Model:
  path = tmp_path / name / "config.json"
  path.parent.mkdir()
  path.write_text(json.dumps(config))
  return models.from_name(f"hf:{path}")


def test_llama_matches_the_trainers_flops():
  cfg = llama.CONFIGS["llama3.1-8b"]
  model = models.from_name("llama3.1-8b")
  assert model.params() == cfg.num_params()
  # The trainer's 6N excludes the norms' parameters, a 3e-5 difference.
  assert model.training_flops_per_token(2048) == pytest.approx(cfg.flops_per_token(2048),
                                                               rel=1e-4)
  assert model.recompute_flops_per_token(2048) == pytest.approx(
      flops_lib.recompute_flops_per_token(cfg, 2048, remat=True))


def test_published_parameter_counts(tmp_path):
  mixtral = _hf(tmp_path, "mixtral", MIXTRAL_8X7B)
  assert mixtral.params() / 1e9 == pytest.approx(46.7, rel=0.005)
  assert mixtral.params(active=True) / 1e9 == pytest.approx(12.9, rel=0.01)
  assert _hf(tmp_path, "70b", LLAMA3_70B).params() / 1e9 == pytest.approx(70.6, rel=0.005)
  assert _hf(tmp_path, "405b", LLAMA3_405B).params() / 1e9 == pytest.approx(405.9, rel=0.005)


@pytest.mark.parametrize("name,total,active", [
    ("llama3.1-8b", 8.03, None), ("llama3.1-70b", 70.6, None), ("llama3.1-405b", 405.9, None),
    ("mistral-7b", 7.24, None), ("mixtral-8x7b", 46.7, 12.9), ("mixtral-8x22b", 141, 39),
    ("qwen3-8b", 8.2, None), ("qwen3-32b", 32.8, None), ("qwen3-30b-a3b", 30.5, 3.3),
    ("qwen3-235b-a22b", 235, 22),
])
def test_index_models_match_their_model_cards(name, total, active):
  model = models.from_name(name)
  assert model.params() / 1e9 == pytest.approx(total, rel=0.01)
  if active:
    assert model.params(active=True) / 1e9 == pytest.approx(active, rel=0.02)


def test_index_resolves_hugging_face_repositories_in_any_case():
  assert models.lookup("meta-llama/Llama-3.1-70B") == "llama3.1-70b"
  assert models.lookup("Qwen3-235B-A22B") == "qwen3-235b-a22b"
  assert models.lookup("Mixtral-8x7B-v0.1") == "mixtral-8x7b"
  assert models.lookup("no-such-model") is None
  assert models.from_name("llama3.1-70b").source.startswith("unsloth/Meta-Llama-3.1-70B@")


def test_index_matches_the_trainers_llama():
  trainer = models.from_llama(llama.CONFIGS["llama3.1-8b"], "llama3.1-8b")
  assert dataclasses.replace(models.from_name("llama3.1-8b"), source="") == (
      dataclasses.replace(trainer, source=""))


def test_maxtext_names_in_the_index_need_no_maxtext(monkeypatch):
  monkeypatch.setattr(models, "from_maxtext", lambda name: pytest.fail(f"read MaxText's {name}"))
  assert models.from_name("maxtext:llama3.1-8b") == models.from_name("llama3.1-8b")


def test_hf_takes_a_downloaded_model_directory(tmp_path):
  model_dir = tmp_path / "Llama-3-70B"
  model_dir.mkdir()
  (model_dir / "config.json").write_text(json.dumps(LLAMA3_70B))
  for name in (f"hf:{model_dir}", str(model_dir), str(model_dir / "config.json")):
    model = models.from_name(name)
    assert model.name == "Llama-3-70B"
    assert model.params() / 1e9 == pytest.approx(70.6, rel=0.005)


def test_index_add_points_a_local_config_to_hf(tmp_path, capsys):
  with pytest.raises(SystemExit):
    model_index.main(["--add", "qwen3-14b", str(tmp_path)])
  assert "--model=<config.json or its directory>" in capsys.readouterr().err


def test_llama3_405b_compute_matches_the_paper(tmp_path):
  model = _hf(tmp_path, "405b", LLAMA3_405B)
  r = budget.estimate(model, gpus.get("H100"), 16384, tokens=15.6e12, mfu=0.4, ettr=1.0,
                      attention="none")
  assert r["model_flops"] == pytest.approx(3.8e25, rel=0.03)


def test_llama31_405b_gpu_hours(tmp_path):
  # The model card's 30.84M H100-hours lie between Llama 3's 38-43% MFU (Table 4) at an
  # ETTR of 0.9 and 1.
  model = _hf(tmp_path, "405b", LLAMA3_405B)

  def gpu_hours(mfu, ettr):
    return budget.estimate(model, gpus.get("H100"), 16384, tokens=15.6e12, mfu=mfu, ettr=ettr,
                           attention="none")["gpu_hours"]

  assert gpu_hours(0.43, 1.0) < 30.84e6 < gpu_hours(0.38, 0.9)


def test_palm_mfu_counts_attention_in_full():
  # PaLM 540B (arXiv:2204.02311, Table 3 and Appendix B): 238.3k tokens/s on 6,144 TPU v4
  # chips of 275 TFLOP/s is 46.2% MFU with 6N + 12LHQT.
  palm = models.Model("palm-540b", 256000, 18432, 118, 48, 1, 256, 73728, tied_embeddings=True)
  assert palm.params() / 1e9 == pytest.approx(540.35, rel=0.002)
  mfu = 238.3e3 * palm.training_flops_per_token(2048, "full") / (6144 * 275e12)
  assert mfu == pytest.approx(0.462, abs=0.001)
  assert palm.training_flops_per_token(2048, "causal") < palm.training_flops_per_token(
      2048, "full")


def test_one_mi350x_and_the_scaling_book_examples(tmp_path):
  model = _hf(tmp_path, "70b", LLAMA3_70B)
  one = budget.estimate(model, gpus.get("MI350X"), 1, tokens=20e12, mfu=0.4, ettr=1.0,
                        attention="none")
  assert one["wall_days"] / 365.25 == pytest.approx(286, rel=0.02)
  layout = memory.Layout(seq_len=8192)
  assert memory.per_gpu(model, layout)["state_bytes"] > 3 * 288e9
  pods = budget.estimate(model, gpus.get("TPUv5p"), 4 * 8960, tokens=15e12, mfu=0.4,
                         ettr=1.0, attention="none")
  assert pods["wall_days"] == pytest.approx(11.0, rel=0.03)


def test_tokens_and_time_budgets_invert():
  model = models.from_name("llama3.1-8b")
  forward = budget.estimate(model, gpus.get("MI325X"), 256, tokens=2e12, mfu=0.35, ettr=0.9)
  back = budget.estimate(model, gpus.get("MI325X"), 256, seconds=forward["wall_days"] * 86400,
                         mfu=0.35, ettr=0.9)
  assert back["tokens"] == pytest.approx(2e12)
  assert forward["compute_days"] == pytest.approx(0.9 * forward["wall_days"])


def test_gpu_table():
  for gpu in gpus.GPUS.values():
    assert gpu.source.startswith("https://")
    assert gpu.bf16_tflops and gpu.hbm_gb
  mi325 = gpus.get("MI325")
  assert (mi325.bf16_tflops, mi325.fp8_tflops, mi325.hbm_gb, mi325.board_power_w) == (
      1307.4, 2614.9, 256, 1000)
  assert gpus.get("AMD Instinct MI355X") is gpus.GPUS["MI355X"]
  assert gpus.get("MI450") is gpus.GPUS["MI455X"]
  assert gpus.GPUS["MI455X"].bf16_tflops * 2 == pytest.approx(10.1e3, rel=0.005)
  with pytest.raises(ValueError):
    gpus.get("MI300X").peak_tflops("fp4")


def test_memory_layers_and_ends():
  model = models.from_name("llama3.1-8b")
  one = memory.per_gpu(model, memory.Layout(pipeline_stages=1))
  assert one["params_per_gpu"] == model.params()
  two = memory.per_gpu(model, memory.Layout(pipeline_stages=2, microbatches=2))
  assert two["params_per_gpu"] == pytest.approx(
      (model.params() - model.embedding_params()) / 2 + model.vocab * model.emb)
  moe = models.Model("half-moe", 1000, 64, 4, 4, 4, 16, 256, experts=8, experts_per_token=2,
                     expert_mlp=32, moe_layers=2)
  dense = dataclasses.replace(moe, experts=0, experts_per_token=0, expert_mlp=0, moe_layers=0)
  all_moe = dataclasses.replace(moe, moe_layers=4)
  assert memory.activation_elements_per_token_layer(moe) == pytest.approx(
      (memory.activation_elements_per_token_layer(dense)
       + memory.activation_elements_per_token_layer(all_moe)) / 2)


def test_memory_floor_against_a_recorded_run():
  c = memory.calibrate(RESULTS / "llama3.1-8b_pp2_run-dir")
  assert c["layout"]["pipeline_stages"] == 2 and c["layout"]["grad_copies"]
  assert 1.8 < c["overhead"] < 2.2


def test_layout_of_a_run_from_its_layout_event():
  """The data axis of a device mesh is DP times FSDP, and FSDP shards it above 1."""
  start = {"num_devices": 8, "args": {"model": "llama3.1-8b", "microbatches": 8,
                                      "microbatch_size": 4, "seq_len": 2048}}
  pipeline = {"pipeline_parallel": 2, "data_parallel": 1, "fsdp_parallel": 4,
              "tensor_parallel": 1, "num_stages": 2, "stage_layers": None,
              "schedule": "ZERO_BUBBLE_H1", "reduce_grads": "step", "per_device": "vmap"}
  lo = memory.run_layout(start, {"parallelism": pipeline})
  assert (lo.data_parallel, lo.pipeline_stages, lo.fsdp, lo.grad_copies, lo.microbatches) == (
      4, 2, True, True, 8)
  s = step.run_layout(start, {"parallelism": pipeline})
  assert (s.gpus, s.pp, s.dp, s.fsdp, s.schedule, s.reduce_grads) == (8, 2, 4, True, "zb-h1",
                                                                       "step")
  dp = dict(pipeline, pipeline_parallel=1, data_parallel=8, fsdp_parallel=1, num_stages=1,
            reduce_grads=None)
  lo = memory.run_layout(start, {"parallelism": dp})
  assert (lo.data_parallel, lo.pipeline_stages, lo.fsdp, lo.grad_copies, lo.microbatches,
          lo.microbatch_size) == (8, 1, False, False, 1, 32)
  assert step.run_layout(start, {"parallelism": dp}).reduce_grads == "step"


def test_data_parallel_communication(tmp_path):
  out = tmp_path / "plan.json"
  budget.main(["--model=llama3.1-8b", "--tokens=1e12", "--gpu=MI355X", "--gpus=16",
               "--fsdp", f"--json={out}"])
  c = json.loads(out.read_text())["data_parallel"]
  assert (c["domains"], c["ranks_per_domain"]) == (2, 8)
  params = models.from_name("llama3.1-8b").params()
  assert [x["op"] for x in c["collectives"]] == ["all_gather", "all_gather", "reduce_scatter"]
  assert c["bytes_per_gpu"] == pytest.approx(params * (2 + 2 + 4))
  assert c["total_s"] == pytest.approx(sum(x["time_us"] for x in c["collectives"]) / 1e6)
  assert comms.ranks_per_domain(1024, 128, 8, 8) == 1
  assert comms.ranks_per_domain(8, 4, 1, 8) == 4
  assert comms.ranks_per_domain(4608, 576, 8, 72) == 9
  # Four GPUs of a fully connected MI355X platform share three of each GPU's seven links.
  assert gpus.get("MI355X").scaleup_gbs_for(4) == pytest.approx(3 * 72)
  assert gpus.get("MI455X").scaleup_gbs_for(9) == gpus.get("MI455X").scaleup_gbs


def test_twenty_tokens_per_parameter_is_compute_optimal():
  model = models.from_name("llama3.1-8b")
  r = budget.estimate(model, gpus.get("MI300X"), 64, tokens=20 * model.params(), mfu=0.3)
  assert r["compute_optimal"]["params"] == pytest.approx(model.params())


def test_cli_compares_gpus(tmp_path, capsys):
  out = tmp_path / "plan.json"
  assert budget.main(["--model=llama3.1-8b", "--tokens=1e12", "--gpu=MI300X,MI325,MI355X",
                      "--gpus=512", f"--json={out}"]) == 0
  rows = json.loads(out.read_text())
  assert [r["gpu"] for r in rows] == ["AMD Instinct MI300X", "AMD Instinct MI325X",
                                      "AMD Instinct MI355X"]
  assert rows[0]["wall_days"] == pytest.approx(rows[1]["wall_days"])
  assert rows[0]["wall_days"] / rows[2]["wall_days"] == pytest.approx(2516.6 / 1307.4, rel=1e-3)
  assert rows[1]["energy_mwh"] > rows[0]["energy_mwh"]
  assert "AMD Instinct MI325X" in capsys.readouterr().out


def test_from_run_carries_measured_throughput(tmp_path):
  run = budget.from_run(str(RESULTS / "llama3.1-8b_pp2_run-dir"))
  assert run["device_kind"] == "AMD Instinct MI355X" and run["memory_overhead"] > 1.8
  out = tmp_path / "plan.json"
  budget.main(["--model=llama3.1-8b", "--tokens=1e11", "--gpu=MI355X,MI325X", "--gpus=8",
               "--seq_len=2048", f"--from_run={RESULTS / 'llama3.1-8b_pp2_run-dir'}",
               f"--json={out}"])
  same, other = json.loads(out.read_text())
  assert same["mfu"] * same["peak_tflops"] == pytest.approx(run["achieved_tflops_per_gpu"])
  assert other["mfu"] == pytest.approx(run["mfu"])
  assert other["mfu_source"].startswith("carried over")
  assert math.isclose(same["memory"]["overhead"], run["memory_overhead"])


@pytest.mark.parametrize("name, flops_per_clock", [("MI300X", 2048), ("MI325X", 2048),
                                                   ("MI350X", 4096), ("MI355X", 4096)])
def test_cus_and_clock_reproduce_the_bf16_peak(name, flops_per_clock):
  gpu = gpus.get(name)
  assert gpu.cus * gpu.clock_ghz * 1e9 * flops_per_clock / 1e12 == pytest.approx(gpu.bf16_tflops, rel=1e-3)
  assert gpu.peak_tflops_at("bf16", gpu.clock_ghz / 2) == pytest.approx(gpu.bf16_tflops / 2)
