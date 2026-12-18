"""JAX-Titan as AtomRL's actor.

`JaxActorWorker` is a Ray worker that answers the calls AtomRL's controller
makes of its actor (`AtomActorWorker` at ROCm/ATOM fd34c4eba) with a
`jax_titan.rl.policy.Policy` of a MaxText model: the log-probs of the policy
and of its reference copy, the policy update, checkpoints and memory figures,
and the weights for the rollout engines, by AtomRL's file export, by AtomRL's
`rdma` backend (`jax_titan.rl.atomrl_rdma`), or by any sender of
`jax_titan.rl.sync` through the generic weight-sync calls. CUDA IPC, AtomRL's
path to a colocated engine, is refused: the weights leave a JAX process by the
others.

One worker drives every GPU that Ray gives it, as one JAX process, and is one
data-parallel rank to AtomRL. The module imports neither JAX nor torch at its
top, since AtomRL's driver imports the class to start the actor. Batches arrive
as AtomRL `DataProto`s of torch CPU tensors and leave as them, so the worker's
process has torch (a CPU build is enough) and AtomRL, besides JAX-Titan and
MaxText.

The worker reads AtomRL's `policy` section as AtomRL's actor does (the model,
the learning rate, AdamW's settings, `max_grad_norm`, the warmup,
`max_token_len_per_gpu`, `max_total_sequence_length`), and its own options from
`assembly.role_options.actor`:

* `maxtext_model`: MaxText's name of the model, such as `qwen3-8b`;
* `load_parameters_path`: the model's MaxText parameter checkpoint, converted
  from `policy.model_name` by MaxText's `checkpoint_conversion/to_maxtext.py`;
  or `random_init: true`, MaxText's initialization, for tests;
* `maxtext_overrides`: MaxText settings over the model's, by default bfloat16
  compute over float32 weights, as AtomRL's FSDP2 engine trains;
* `fsdp` (true): shard the parameters and the optimizer state over the GPUs;
* `schedule` (`fsdp2`): the learning-rate schedule of AtomRL's `fsdp2` or
  `megatron` engines (`jax_titan.rl.optim`);
* `reference_dtype`: the reference copy's dtype, by default the compute dtype;
* `hf_config_path`: the `config.json` the exported weights follow, by default
  that of `policy.model_name`;
* `export_dtype` (`bfloat16`): the dtype of the exported weights, float32
  under AtomRL's `ATOMRL_SYNC_FP32=1`;
* `policy_loss` (`atomrl`): the loss of AtomRL's actor (`jax_titan.rl.losses`),
  or `tunix`, one of Tunix's (`jax_titan.rl.tunix_loss`): that of its config
  `tunix_algorithm`, by default AtomRL's `algorithm.name`, with the fields of
  `tunix_config`. AtomRL still computes the rewards and the advantages; its
  loss settings go unused, but for its reference KL coefficient, without which
  it computes no reference log-probs for Tunix's `beta` to weigh.
"""

import functools
import json
import logging
import os
import pathlib
import re
import resource
import shutil
import socket
import time
from typing import Any

import ml_dtypes
import numpy as np

logger = logging.getLogger(__name__)

OPTIONS = ("maxtext_model", "load_parameters_path", "random_init", "maxtext_overrides", "fsdp",
           "schedule", "reference_dtype", "hf_config_path", "export_dtype", "policy_loss",
           "tunix_algorithm", "tunix_config")
# What AtomRL's controller checks a configuration against.
CAPABILITIES = frozenset({
    "loss:grpo", "loss:dapo", "loss:ppo",  # losses.PolicyLoss
    "ref_in_actor",          # compute_ref_log_probs under the weights of init_model
    "weight_sync:shared_folder",
    "weight_sync:rdma",
    "weight_sync:generic",   # the weight_sync_* calls, any jax_titan.rl.sync sender
    "checkpoint",
})


def _nested(config, *keys, default=None):
  for key in keys:
    if not isinstance(config, dict) or key not in config:
      return default
    config = config[key]
  return config


def _settle_gpu_visibility() -> None:
  """Names this actor's GPUs in `CUDA_VISIBLE_DEVICES` alone, which HIP honours,
  as AtomRL's workers do (atomrl/workers/base_worker.py): ROCm filters by
  `ROCR_VISIBLE_DEVICES` and then by `HIP_VISIBLE_DEVICES` within what is left,
  so both set to a GPU's physical id hide it. Without any, the GPUs Ray
  assigned. JAX must not have started its backend yet."""
  visible = os.environ.get("CUDA_VISIBLE_DEVICES")
  for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    value = os.environ.pop(name, None)
    if value and not visible:
      visible = os.environ["CUDA_VISIBLE_DEVICES"] = value
  if visible:
    return
  try:
    import ray  # pylint: disable=g-import-not-at-top

    if ray.is_initialized():
      ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
      if ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in ids)
  except (ImportError, AttributeError, RuntimeError):
    pass


@functools.cache
def _restore_cuda_storages_on_cpu() -> None:
  """Restores on the CPU what Ray unpickles here from a CUDA device, as
  `torch.load(map_location="cpu")` would. AtomRL's driver keeps a rollout on its
  own GPU (`RLTrainer._device`) and sends `update_policy` that batch as it is;
  this process's torch, which only carries `DataProto`s, has none."""
  import torch  # pylint: disable=g-import-not-at-top

  if not torch.cuda.is_available():
    # Ahead of torch's own CUDA deserializer, at priority 20.
    torch.serialization.register_package(
        15, lambda storage: None,
        lambda storage, location: storage if location.startswith("cuda") else None)


def to_numpy(tensor) -> np.ndarray:
  """A torch tensor as a host array, half precision widened to float32."""
  import torch  # pylint: disable=g-import-not-at-top

  tensor = tensor.detach().cpu()
  if tensor.dtype in (torch.bfloat16, torch.float16):
    tensor = tensor.float()
  return tensor.numpy()


def to_torch(value: np.ndarray):
  """A host array as a torch tensor over the same memory; bfloat16 by its bits."""
  import torch  # pylint: disable=g-import-not-at-top

  value = np.ascontiguousarray(value)
  if value.dtype == np.dtype(ml_dtypes.bfloat16):
    return torch.from_numpy(value.view(np.int16)).view(torch.bfloat16)
  return torch.from_numpy(value)


def _aligned(name: str, value: np.ndarray, width: int) -> np.ndarray:
  """A per-token array of the batch at the log-probs' width, S - 1, as AtomRL's
  `_policy_loss_fn` aligns it: a response mask of width S loses its first
  column, and every array its columns past the width; advantages may be per
  row."""
  if name == "advantages" and value.ndim == 1:
    return value
  if name == "response_mask" and value.shape[-1] == width + 1:
    value = value[:, 1:]
  return value[..., :width]


class JaxActorWorker:
  """AtomRL's actor with a JAX-Titan policy: `AtomActorWorker`'s calls, on one
  JAX process that drives the GPUs Ray gives the actor."""

  capabilities = CAPABILITIES

  def __init__(self, rank: int, world_size: int, config: dict | None = None):
    _settle_gpu_visibility()
    _restore_cuda_storages_on_cpu()
    self.rank = int(rank)
    self.world_size = int(world_size)
    self.config = dict(config or {})
    self.policy = None
    self._cfg = None
    self._export = None
    self._sender = None
    self._staged = None
    self._rdma_group = None
    self._http = None

  # -- placement and identity ----------------------------------------------------

  def get_dp_rank(self) -> int:
    return self.rank

  def get_is_collect(self) -> bool:
    return True

  def get_mp_info(self) -> dict[str, Any]:
    return {"dp_rank": self.rank, "dp_size": self.world_size, "tp_rank": 0, "pp_rank": 0,
            "cp_rank": 0, "cp_size": 1, "is_last_stage": True}

  def get_node_ip(self) -> str:
    try:
      import ray  # pylint: disable=g-import-not-at-top

      return ray.util.get_node_ip_address()
    except (ImportError, OSError, RuntimeError, AttributeError):
      return socket.gethostbyname(socket.gethostname())

  def find_free_port(self) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
      sock.bind((self.get_node_ip(), 0))
      return int(sock.getsockname()[1])

  def get_colocation_info(self) -> dict[str, Any]:
    import ray  # pylint: disable=g-import-not-at-top

    return {"rank": self.rank, "node_id": ray.get_runtime_context().get_node_id(),
            "gpu_ids": [str(g) for g in ray.get_gpu_ids()]}

  def get_process_info(self, attempt_dir: str | None = None,
                       attempt_token: str | None = None) -> dict[str, Any]:
    from atomrl.utils.process_info import process_info  # pylint: disable=g-import-not-at-top

    return {"rank": self.rank, **process_info(attempt_dir, attempt_token)}

  def wall_time_ns(self) -> int:
    return time.time_ns()

  def setup_distributed(self, rank: int, world_size: int, master_addr: str, master_port: int,
                        local_rank: int = 0, backend: str = "", timeout_s: int = 7200) -> bool:
    """The controller's rendezvous of its actors, before `init_model`. A JAX
    actor is one process, with nothing to join."""
    del master_addr, master_port, local_rank, backend, timeout_s
    self.rank, self.world_size = int(rank), int(world_size)
    if self.world_size != 1:
      raise NotImplementedError(
          f"{self.world_size} JAX actors: one JAX process drives all the GPUs it is given, so the "
          "actor role takes one worker with every GPU")
    return True

  # -- the model -----------------------------------------------------------------

  def _options(self) -> dict:
    options = dict(_nested(self.config, "assembly", "role_options", "actor", default={}) or {})
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
      raise ValueError(f"assembly.role_options.actor has {unknown}, which the JAX actor does not "
                       f"read; it reads {list(OPTIONS)}")
    return options

  def _policy_config(self) -> dict:
    return dict(_nested(self.config, "policy", default={}) or {})

  def _algorithm(self) -> str:
    return str(_nested(self.config, "algorithm", "name", default="") or "").lower()

  def _kl_coeff(self) -> float:
    """AtomRL's reference KL coefficient; at 0 it computes no reference log-probs."""
    return float(_nested(self.config, "algorithm", self._algorithm(), "kl_coeff", default=0.0)
                 or 0.0)

  def _keeps_reference(self) -> bool:
    """Whether the controller asks this actor for the reference's log-probs:
    `controller.ray.ref_in_actor` with a reference KL."""
    return (bool(_nested(self.config, "controller", "ray", "ref_in_actor", default=False))
            and self._kl_coeff() > 0)

  def _tunix_loss(self, temperature: float = 1.0):
    """Tunix's loss when `policy_loss` asks for it, else None, for AtomRL's."""
    options = self._options()
    choice = str(options.get("policy_loss", "atomrl")).lower()
    if choice not in ("atomrl", "tunix"):
      raise ValueError(f"assembly.role_options.actor.policy_loss is atomrl or tunix, not {choice!r}")
    if choice == "atomrl":
      stray = [key for key in ("tunix_algorithm", "tunix_config") if key in options]
      if stray:
        raise ValueError(f"assembly.role_options.actor has {stray}, which only policy_loss: "
                         "tunix reads")
      return None
    from jax_titan.rl import tunix_loss  # pylint: disable=g-import-not-at-top

    return tunix_loss.TunixLoss.create(options.get("tunix_algorithm") or self._algorithm(),
                                       options.get("tunix_config"), temperature)

  def init_model(self, forward_only: bool = False) -> None:
    """Builds the MaxText model on this process's GPUs, loads its parameters and
    makes the policy, with the reference copy when the controller will ask for
    its log-probs."""
    del forward_only
    # pylint: disable=g-import-not-at-top
    import jax
    from jax_titan.models.adapters import maxtext as mt
    from jax_titan.models.config import AdapterConfig
    from jax_titan.rl import optim
    from jax_titan.rl import packing
    from jax_titan.rl import policy as policy_lib

    if jax.process_count() != 1:
      raise NotImplementedError("a JAX actor is one JAX process")
    policy_config, options = self._policy_config(), self._options()
    tunix = self._tunix_loss()
    if tunix is not None:
      from jax_titan.rl import tunix_loss  # pylint: disable=g-import-not-at-top

      tunix_config = tunix.config()
      if tunix.algorithm != "ppo" and tunix_config.beta and not self._kl_coeff() > 0:
        raise ValueError(
            f"tunix_config beta={tunix_config.beta} weighs a KL to the reference, whose log-probs "
            f"AtomRL computes only with algorithm.{self._algorithm()}.kl_coeff above 0; set one "
            "or the other")
      logger.info("JAX actor: Tunix's loss (google/tunix@%s): %s", tunix_loss.TUNIX_COMMIT[:12],
                  tunix_config)
    name = options.get("maxtext_model")
    if not name:
      raise ValueError("assembly.role_options.actor.maxtext_model names the MaxText model, such as "
                       "qwen3-8b")
    max_len = int(policy_config.get("max_total_sequence_length", 0) or 0)
    overrides = {"dtype": "bfloat16", "weight_dtype": "float32", "per_device_batch_size": 1}
    if max_len:
      # The longest bucket's rows: the length rounded up as the ladder aligns it.
      overrides["max_target_length"] = max(b.length for b in packing.ladder(max_len, max_len))
    overrides.update(options.get("maxtext_overrides") or {})
    cfg = mt.config(name, **overrides)
    devices = jax.local_devices()
    mesh = mt.mesh(cfg, devices)
    model = mt.AdapterModel(AdapterConfig("maxtext", name), cfg, mesh,
                            fsdp=bool(options.get("fsdp", True)))
    if options.get("load_parameters_path"):
      (params,) = model.load(options["load_parameters_path"])
    elif options.get("random_init"):
      (params,) = model.init(int(policy_config.get("seed", 42)))
    else:
      raise ValueError("assembly.role_options.actor.load_parameters_path is the MaxText checkpoint "
                       f"of {policy_config.get('model_name')!r}")
    max_len = max_len or int(cfg.max_target_length)
    # AtomRL's budget is each GPU's; the packed rows of a micro-batch split over them all.
    budget = int(policy_config.get("max_token_len_per_gpu", 0) or 0) or max_len
    budget *= len(devices)
    self.policy = policy_lib.Policy(
        model.logits, params, mesh, optimizer_config=policy_config,
        buckets=packing.ladder(max_len, budget, len(devices)), budget=budget,
        schedule=optim.Schedule.from_policy(policy_config, options.get("schedule", "fsdp2")),
        reference=self._keeps_reference(),
        reference_dtype=options.get("reference_dtype") or cfg.dtype)
    self._cfg = cfg
    self._export = None
    logger.info("JAX actor: %s on %d %s devices, budget %d tokens, %d buckets, reference=%s",
                name, len(devices), devices[0].platform, budget, len(self.policy.buckets),
                self.policy.reference is not None)

  def _require_policy(self, call: str) -> None:
    if self.policy is None:
      raise RuntimeError(f"init_model() must be called before {call}().")

  @staticmethod
  def _refuse_routing_replay(batch) -> None:
    if "rollout_routed_experts" in batch.tensors or batch.ragged.get("rollout_routing"):
      raise NotImplementedError("routing replay (R3): the JAX actor routes its own experts")

  def snapshot_reference_weights(self) -> None:
    """Keeps the current weights as the reference policy."""
    self._require_policy("snapshot_reference_weights")
    self.policy.snapshot_reference()

  # -- log-probs and the update --------------------------------------------------

  def compute_log_probs(self, batch):
    """The policy's per-token log-probs, `[B, S - 1]`, and the entropies when
    the batch's meta asks for them."""
    return self._log_probs(batch, reference=False)

  def compute_ref_log_probs(self, batch):
    """The reference policy's per-token log-probs."""
    return self._log_probs(batch, reference=True)

  def _log_probs(self, batch, *, reference: bool):
    from atomrl.core.protocol import DataProto  # pylint: disable=g-import-not-at-top

    self._require_policy("compute_log_probs")
    if "input_ids" not in batch.tensors:
      raise KeyError("batch must contain 'input_ids'")
    self._refuse_routing_replay(batch)
    input_ids = to_numpy(batch["input_ids"])
    mask = batch.tensors.get("attention_mask")
    mask = to_numpy(mask) if mask is not None else np.ones_like(input_ids)
    entropy = bool(batch.meta.get("calculate_entropy", False))
    out = self.policy.log_probs(input_ids, mask,
                                temperature=float(batch.meta.get("temperature", 1.0) or 1.0),
                                entropy=entropy, reference=reference)
    tensors = {"log_probs": to_torch(out["log_probs"]), "input_ids": batch["input_ids"]}
    if entropy:
      tensors["entropy"] = to_torch(out["entropy"])
    return DataProto(tensors=tensors, meta=dict(batch.meta))

  def update_policy(self, batch) -> dict[str, float]:
    """One optimizer step on the batch, with the loss of AtomRL's actor for the
    algorithm and settings in its meta, or Tunix's that `policy_loss` names.
    Returns what AtomRL's actor returns: the loss, the sums and counts behind
    the KL and mismatch diagnostics, the gradient norm and the next step's
    learning rate; with Tunix's loss, its own figures too, under `tunix/`."""
    from jax_titan.rl import losses  # pylint: disable=g-import-not-at-top
    from jax_titan.rl import policy as policy_lib  # pylint: disable=g-import-not-at-top

    self._require_policy("update_policy")
    if batch.batch_size == 0:
      return {"loss": 0.0}
    meta = dict(batch.meta)
    if meta.get("task_type") == "sft":
      raise NotImplementedError("supervised fine-tuning (task_type=sft) on the JAX actor")
    if "old_log_probs" not in batch.tensors or "advantages" not in batch.tensors:
      raise NotImplementedError("an update without old_log_probs and advantages")
    self._refuse_routing_replay(batch)
    input_ids = to_numpy(batch["input_ids"])
    width = input_ids.shape[1] - 1
    mask = batch.tensors.get("attention_mask")
    arrays = {"input_ids": input_ids,
              "attention_mask": to_numpy(mask) if mask is not None else np.ones_like(input_ids)}
    for name in ("advantages", *policy_lib.PER_TOKEN):
      if name in batch.tensors:
        arrays[name] = _aligned(name, to_numpy(batch[name]), width)
    if self._kl_coeff() <= 0:
      arrays.pop("ref_log_probs", None)  # zeros: without a KL, AtomRL computes no reference
    if "response_mask" not in arrays:
      arrays["response_mask"] = arrays["attention_mask"][..., :width]  # as AtomRL falls back
    temperature = float(meta.get("temperature", 1.0) or 1.0)
    loss_fn = self._tunix_loss(temperature) or losses.PolicyLoss.from_algo_config(
        str(meta.get("algorithm", "dapo")).lower(), meta.get("algo_config") or {},
        dp_size=int(meta.get("dp_size", 1) or 1))
    tokens = meta.get("batch_num_tokens")
    metrics = self.policy.train_step(
        arrays, loss_fn, temperature=temperature,
        batch_num_tokens=None if tokens is None else float(tokens),
        global_batch_size=int(meta.get("global_batch_size") or 0) or None)
    metrics.pop("micro_batches", None)
    return metrics

  # -- memory --------------------------------------------------------------------

  def _device_memory(self) -> dict[str, float]:
    import jax  # pylint: disable=g-import-not-at-top

    stats = [d.memory_stats() or {} for d in jax.local_devices()]

    def most(*keys):
      return float(max((s.get(next((k for k in keys if k in s), keys[-1]), 0) for s in stats),
                       default=0))

    return {"max_reserved_bytes": most("peak_pool_bytes", "peak_bytes_in_use"),
            "max_allocated_bytes": most("peak_bytes_in_use"),
            "reserved_bytes": most("pool_bytes", "bytes_in_use"),
            "allocated_bytes": most("bytes_in_use")}

  def reset_memory_stats(self) -> bool:
    """XLA keeps its peaks for the life of the process, so the step's peak is
    the process's."""
    return True

  def free_cached_memory(self) -> dict[str, float]:
    """XLA's allocator keeps its pool: what a colocated engine may use is what
    JAX did not take (`XLA_PYTHON_CLIENT_MEM_FRACTION`)."""
    reserved = self._device_memory()["reserved_bytes"] if self.policy is not None else 0.0
    return {"reserved_before_bytes": reserved, "reserved_after_bytes": reserved}

  def get_memory_stats(self) -> dict[str, float]:
    figures = (self._device_memory() if self.policy is not None else
               dict.fromkeys(("max_reserved_bytes", "max_allocated_bytes", "reserved_bytes",
                              "allocated_bytes"), 0.0))
    figures["cpu_memory_used_bytes"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return figures

  # -- weights for the rollout engines -------------------------------------------

  def _hf_config(self) -> dict:
    path = self._options().get("hf_config_path") or str(self._policy_config().get("model_name", ""))
    local = pathlib.Path(path)
    if (local / "config.json").is_file():
      return json.loads((local / "config.json").read_text())
    if local.is_file():
      return json.loads(local.read_text())
    from huggingface_hub import hf_hub_download  # pylint: disable=g-import-not-at-top

    return json.loads(pathlib.Path(hf_hub_download(path, "config.json")).read_text())

  def _hf_tensors(self, include_names=None):
    """The policy's weights in the rollout engine's names and layout, on the
    host, one at a time."""
    from jax_titan.rl import hf  # pylint: disable=g-import-not-at-top

    if self._export is None:
      self._export = hf.Export(self._cfg, self._hf_config())
    dtype = ("float32" if os.environ.get("ATOMRL_SYNC_FP32") == "1"
             else self._options().get("export_dtype", "bfloat16"))
    selected = set(include_names) if include_names is not None else None
    for name, value in self._export.tensors(self.policy.params, dtype):
      if selected is None or name in selected:
        yield name, value

  def get_state_dict(self) -> dict[str, Any]:
    """The weights as torch CPU tensors under the rollout engine's names."""
    self._require_policy("get_state_dict")
    return {name: to_torch(value) for name, value in self._hf_tensors()}

  def export_state_dict_safetensors(self, sync_dir: str, max_shard_bytes: int = 4 << 30,
                                    include_names: list[str] | None = None) -> dict[str, Any]:
    """Writes the weights into `sync_dir` as AtomRL's actor does (its file sync,
    and the fallback of its CUDA IPC sync), and serves the directory over HTTP
    for rollout replicas on other nodes."""
    from jax_titan.rl import hf  # pylint: disable=g-import-not-at-top

    self._require_policy("export_state_dict_safetensors")
    count = total = 0

    def counted():
      nonlocal count, total
      for name, value in self._hf_tensors(include_names):
        count += 1
        total += value.nbytes
        yield name, value

    directory = pathlib.Path(sync_dir)
    files = hf.write_safetensors(directory, counted(), int(max_shard_bytes))
    return {"writer": True, "num_params": count, "total_bytes": total, "num_shards": len(files),
            "weight_url": self._serve(directory)}

  def _serve(self, directory: pathlib.Path) -> str:
    import http.server  # pylint: disable=g-import-not-at-top
    import threading  # pylint: disable=g-import-not-at-top

    if self._http is None or self._http[1] != directory:
      self._stop_serving()

      class Quiet(http.server.SimpleHTTPRequestHandler):

        def log_message(self, *args) -> None:
          del args

      server = http.server.ThreadingHTTPServer(
          ("0.0.0.0", 0), functools.partial(Quiet, directory=str(directory)))
      threading.Thread(target=server.serve_forever, name="jax-titan-weight-http",
                       daemon=True).start()
      self._http = (server, directory)
    return f"http://{self.get_node_ip()}:{self._http[0].server_port}"

  def _stop_serving(self) -> None:
    if self._http is not None:
      self._http[0].shutdown()
      self._http[0].server_close()
      self._http = None

  def update_weights_ipc_send(self, *args, **kwargs) -> dict[str, Any]:
    del args, kwargs
    raise NotImplementedError(
        "CUDA IPC weight sync from a JAX actor; use weight_sync.backend shared_folder, rdma, or a "
        "jax_titan.rl.sync sender")

  # AtomRL's `rdma` backend (`jax_titan.rl.atomrl_rdma`).

  def get_rdma_rendezvous(self, interface: str) -> dict[str, Any]:
    from jax_titan.rl import atomrl_rdma  # pylint: disable=g-import-not-at-top

    address = atomrl_rdma.interface_address(interface)
    return {"address": address, "port": atomrl_rdma.free_port(address)}

  def rdma_preflight(self, interface: str, hca: str) -> dict[str, Any]:
    uverbs = sorted(pathlib.Path("/dev/infiniband").glob("uverbs*"))
    if not uverbs or not (pathlib.Path("/sys/class/infiniband") / hca).exists():
      raise RuntimeError(f"RDMA unavailable in actor container: uverbs={uverbs}, hca={hca}")
    return {"interface": interface, "hca": hca, "uverbs": len(uverbs),
            "address": self.get_rdma_rendezvous(interface)["address"]}

  def init_rdma_weight_group(self, master_addr: str, master_port: int, world_size: int,
                             group_name: str, timeout_s: int = 600) -> bool:
    from jax_titan.rl import atomrl_rdma  # pylint: disable=g-import-not-at-top

    if self._rdma_group is None:
      self._rdma_group = atomrl_rdma.join(master_addr, master_port, world_size, group_name,
                                          timeout_s)
    return True

  def send_weights_rdma(self, version: int, bucket_size_mb: int, fp8_quantize: bool = False,
                        integrity_check: bool = False) -> dict[str, Any]:
    from jax_titan.rl import atomrl_rdma  # pylint: disable=g-import-not-at-top

    self._require_policy("send_weights_rdma")
    if self._rdma_group is None:
      raise RuntimeError("RDMA weight group is not initialized")
    return atomrl_rdma.send(
        self._rdma_group, self._hf_tensors(), version=version, bucket_size_mb=bucket_size_mb,
        fp8_quantize=fp8_quantize,
        pow2_scales=bool(_nested(self.config, "quantization", "rollout", "use_weight_pow2_scale",
                                 default=False)),
        integrity_check=(bool(integrity_check)
                         or os.environ.get("ATOMRL_WEIGHT_SYNC_INTEGRITY", "0") == "1"))

  def destroy_rdma_weight_group(self) -> bool:
    if self._rdma_group is not None:
      from jax_titan.rl import atomrl_rdma  # pylint: disable=g-import-not-at-top

      atomrl_rdma.leave(self._rdma_group)
      self._rdma_group = None
    return True

  # Any `jax_titan.rl.sync` sender, through the controller's generic calls.

  def weight_sync_setup(self, backend: str, replicas: list[dict],
                        options: dict | None = None) -> list[dict]:
    """Makes the sender of `backend` with `options` and returns one transport
    config per replica (`ranks` each) for the controller to deliver."""
    from jax_titan.rl import sync  # pylint: disable=g-import-not-at-top

    self.weight_sync_close()
    self._sender = sync.load(backend)(**dict(options or {}))
    return self._sender.setup([sync.Replica(**r) for r in replicas])

  def weight_sync_connect(self) -> bool:
    self._require_sender()
    self._sender.connect()
    return True

  def weight_sync_prepare(self, version: int) -> dict:
    """Exports version `version` of the weights and returns what the receivers
    are told of them."""
    from jax_titan.rl import sync  # pylint: disable=g-import-not-at-top

    self._require_policy("weight_sync_prepare")
    self._require_sender()
    self._staged = (int(version), list(self._hf_tensors()))
    return self._sender.prepare(sync.meta_of(self._staged[1]), int(version))

  def weight_sync_send(self, version: int) -> dict:
    self._require_sender()
    if self._staged is None or self._staged[0] != int(version):
      raise RuntimeError(f"weight_sync_prepare({version}) comes before weight_sync_send({version})")
    (_, tensors), self._staged = self._staged, None
    return {"writer": True, **self._sender.send(tensors, int(version))}

  def weight_sync_close(self) -> bool:
    self._staged = None
    if self._sender is not None:
      self._sender.close()
      self._sender = None
    return True

  def _require_sender(self) -> None:
    if self._sender is None:
      raise RuntimeError("weight_sync_setup() comes first")

  # -- checkpoints ---------------------------------------------------------------

  def save_checkpoint(self, local_path: str, global_step: int = 0) -> bool:
    """Writes the parameters, the optimizer state and the step counts under
    `local_path`."""
    self._require_policy("save_checkpoint")
    path = pathlib.Path(local_path)
    path.mkdir(parents=True, exist_ok=True)
    self.policy.save(path / "policy")
    (path / "jax_actor.json").write_text(json.dumps(
        {"global_step": int(global_step), "maxtext_model": self._options().get("maxtext_model")}))
    return True

  def load_checkpoint(self, local_path: str) -> int:
    """Reads what `save_checkpoint` wrote and returns its global step."""
    self._require_policy("load_checkpoint")
    path = pathlib.Path(local_path)
    meta = path / "jax_actor.json"
    if not meta.is_file():
      raise FileNotFoundError(f"{path} holds no JAX actor checkpoint ({meta.name})")
    self.policy.restore(path / "policy")
    return int(json.loads(meta.read_text())["global_step"])

  def prune_checkpoints(self, checkpoint_root: str, max_to_keep: int) -> list[str]:
    """Removes all but the newest `max_to_keep` `global_step_N` directories."""
    root = pathlib.Path(checkpoint_root)
    if self.rank != 0 or not root.is_dir():
      return []
    steps = sorted((int(m.group(1)), child) for child in root.iterdir()
                   if child.is_dir() and (m := re.fullmatch(r"global_step_(\d+)", child.name)))
    removed = []
    while len(steps) > max(0, int(max_to_keep)):
      _, old = steps.pop(0)
      shutil.rmtree(old)
      removed.append(str(old))
    return removed

  def cleanup(self) -> None:
    self.weight_sync_close()
    self.destroy_rdma_weight_group()
    self._stop_serving()
