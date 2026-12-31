"""The trainer's JSONL log: one record per step, and timeline events.

Step records hold `step`, `loss`, `grad_norm`, `step_time_s`, `tokens_per_s`,
`tokens_per_s_per_gpu`, `mfu` where the model has a FLOP count, and `time`, the
wall-clock time the step ended.
Event records hold `event` and `time`:

  start    `process_start`, `main_start` and `jax_ready` wall-clock times (and
           `launch_time` when the launcher exports JAX_TITAN_LAUNCH_TIME), host,
           pid, process index and count, devices, the process's `local_devices`,
           device kind, the args, and `clocks`, the process's wall-clock and
           monotonic times when every process had started
           (jax_titan.runtime.distributed.clocks)
  layout   `structure` ("spmd" or "mpmd:<stages>"), `placement`, `mesh_processes`
           (the process of each device of each device mesh), `parallelism`
           (the fields of `PARALLELISM`, resolved), `fsdp_unsharded_bytes`,
           `num_params`, tokens and FLOPs per step, and the model's `config`
  state    `seconds` to initialize or restore the training state, and
           `restored_step` (0 when initialized)
  compile  `lower_s`, `compile_s`, and `programs`: each compiled program a step
           runs (by HLO module name) and its calls per step
  data     `seconds` to open the data
  warmup   `seconds` and `steps` of --synthetic_warmup, the state initialized again
  run_start  the first training step's data is about to be read: MLPerf's clock starts
  memory   `peak_hbm_gib` per device after the first step
  eval     `step` (updates done), validation `loss` and `seconds`; `samples`, the
           training sequences done, and `eval_samples`, the sequences validated
  save     `step` and `blocking_s`, how long the step loop waited for the save
  end      `status` ("completed", or the exception) and `steps_done`; with
           `--target_eval_loss`, `target_reached`

A log appended across restarts holds one attempt per `start` event.
"""

import json
import os
import time

# The fields of the `layout` event's `parallelism`.
PARALLELISM = ("pipeline_parallel", "data_parallel", "fsdp_parallel", "tensor_parallel",
               "num_stages", "stage_layers", "schedule", "reduce_grads", "per_device")
# JAX-Titan models other than Llama, whose gradients the trainer reduced per microbatch
# before the flags changed where --reduce_grads was not given.
_REDUCED_PER_MICROBATCH = ("ideogram4", "command-a-plus", "flux-dev", "flux-schnell")


def process_start_time() -> float | None:
  """Wall-clock time this process started, from /proc; None elsewhere."""
  try:
    with open("/proc/self/stat") as f:
      fields = f.read().rsplit(")", 1)[1].split()
    with open("/proc/stat") as f:
      boot = next(int(line.split()[1]) for line in f if line.startswith("btime"))
    return boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
  except (OSError, ValueError, IndexError, StopIteration):
    return None


class Log:
  """Appends records to a JSONL file, without a path to none, and hands each
  record to `listeners` (such as jax_titan.mlperf.mllog's) as it is written."""

  def __init__(self, path: str | None, listeners=()):
    self._file = open(path, "a") if path else None
    self._listeners = tuple(listeners)

  def write(self, record: dict):
    if self._file:
      self._file.write(json.dumps(record) + "\n")
      self._file.flush()
    for listener in self._listeners:
      listener(record)

  def event(self, name: str, **fields):
    self.write({"event": name, "time": time.time(), **fields})

  def close(self):
    if self._file:
      self._file.close()


def read(path) -> list[dict]:
  with open(path) as f:
    return [json.loads(line) for line in f if line.strip()]


def is_step(record: dict) -> bool:
  return "event" not in record


def steps(records) -> list[dict]:
  return [r for r in records if is_step(r)]


def events(records, name: str) -> list[dict]:
  return [r for r in records if r.get("event") == name]


def attempts(records) -> list[list[dict]]:
  """Records split at each `start` event; records before the first start
  (logs from before timeline events) form one attempt of their own."""
  out = []
  for r in records:
    if r.get("event") == "start" or not out:
      out.append([])
    out[-1].append(r)
  return out


def parallelism(start: dict, layout: dict | None = None) -> dict:
  """The parallelism of a run, by the fields of `PARALLELISM`.

  It is the `layout` event's `parallelism` where the run wrote one. Otherwise it is derived
  from the `start` event's `args` and `num_devices`: from the flags of today by
  `jax_titan.parallel.degrees`, with `reduce_grads` None where the flags leave it to the
  model; and for a record written before the flags changed, which holds `--parallel`, from
  it, `--num_stages`, `--stages_per_mesh` and `--stage_fsdp` by the trainer's rule of that
  time. There `mpmd` is a pipeline of `num_stages / stages_per_mesh` device meshes with data
  parallelism inside, or FSDP with `--stage_fsdp`, and `dp` and `fsdp` run without a
  pipeline over all devices.
  """
  if layout and layout.get("parallelism"):
    return dict(layout["parallelism"])
  args, num_devices = start["args"], start["num_devices"]
  tp = args.get("tensor_parallel", 1)
  if "parallel" not in args:
    from jax_titan import parallel  # pylint: disable=g-import-not-at-top

    pp, dp, fsdp, tp = parallel.degrees(
        num_devices, pipeline_parallel=args.get("pipeline_parallel", 1),
        data_parallel=args.get("data_parallel", 1), fsdp_parallel=args.get("fsdp_parallel"),
        tensor_parallel=tp)
    num_stages = args.get("num_stages") or pp
    reduce_grads = args.get("reduce_grads")
  else:
    old = args["parallel"]
    num_stages = args.get("num_stages") or 1
    pp = num_stages // args.get("stages_per_mesh", 1) if old == "mpmd" else 1
    axis = num_devices // (pp * tp)
    sharded = old == "fsdp" or (old == "mpmd" and args.get("stage_fsdp"))
    dp, fsdp = (1, axis) if sharded else (axis, 1)
    model = args.get("model", "")
    reduce_grads = args.get("reduce_grads") or (
        "microbatch" if ":" in model or model in _REDUCED_PER_MICROBATCH else "step")
  layers = args.get("stage_layers")
  return {"pipeline_parallel": pp, "data_parallel": dp, "fsdp_parallel": fsdp,
          "tensor_parallel": tp, "num_stages": num_stages,
          "stage_layers": [int(n) for n in layers.split(",")] if layers else None,
          "schedule": args.get("schedule", ""),
          "reduce_grads": reduce_grads if pp > 1 else None,
          "per_device": args.get("per_device", "vmap")}
