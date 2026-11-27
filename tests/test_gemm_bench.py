import json
import pathlib
import types

from jax_titan.observability import gemm_bench


def test_trials_do_not_reuse_compiled_algorithms(monkeypatch):
  environments = []

  def run(cmd, env, **kwargs):
    del kwargs
    environments.append(env)
    out = pathlib.Path(cmd[cmd.index("--worker_out") + 1])
    out.write_text(json.dumps([{
        "id": "gemm",
        "m": 1,
        "n": 1,
        "k": 1,
        "batch": 1,
        "layout": "MK,KN",
        "dtype": "bf16",
        "lowered_to": "hipBLASLt",
        "ms": 1.0,
        "rel_l2": 0.0,
        "flops": 2,
    }]))
    return types.SimpleNamespace(returncode=0, stderr="")

  monkeypatch.setattr(gemm_bench.subprocess, "run", run)
  monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", "/stale")
  gemm_bench.run(
      [{"id": "gemm", "m": 1, "n": 1, "k": 1, "layout": "MK,KN"}],
      ["xla_hipblaslt"],
      trials=1,
      iters=1,
      rounds=1,
  )

  assert environments[0]["JAX_ENABLE_COMPILATION_CACHE"] == "false"
  assert "JAX_COMPILATION_CACHE_DIR" not in environments[0]
