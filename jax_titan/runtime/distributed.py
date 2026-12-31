"""JAX's distributed runtime for a run of several processes.

`add_flags` declares the trainer's flags of processes and `initialize`, called
before anything creates a JAX backend, starts the runtime with them: process 0
serves JAX's coordination service at `--coordinator_address`, and every process
connects to it and then sees the devices of every other. A run of one process,
the default, starts nothing.

`agree`, `gather` and `barrier` go through the coordination service's key-value
store, not through a device, so a process that disagrees about the run fails
with the values every process holds, and one that never arrives fails at a
timeout, before a collective would hang on it. Every process calls them in the
same order.
"""

import collections
import itertools
import json
import time

# JAX's defaults (jax.distributed.initialize).
HEARTBEAT_TIMEOUT_S = 100
SHUTDOWN_TIMEOUT_S = 300
INITIALIZATION_TIMEOUT_S = 300

# Keys of the key-value store are unique per call; every process counts its calls alike.
_CALLS = itertools.count()


def add_flags(parser) -> None:
  """Declares the flags of `initialize` on the trainer's argument parser."""
  parser.add_argument(
      "--num_processes", type=int, default=1,
      help="JAX processes of the run, each driving its own devices (docs/multi_process.md). "
      "Every process takes the same flags but --process_id, --local_device_ids and "
      "--transfer_address.",
  )
  parser.add_argument("--process_id", type=int, default=0,
                      help="This process's index, 0 to --num_processes - 1.")
  parser.add_argument(
      "--coordinator_address", default="",
      help="host:port where process 0 serves JAX's coordination service, which every process "
      "reaches; needed with --num_processes above 1.",
  )
  parser.add_argument(
      "--coordinator_bind_address", default="",
      help="host:port the coordination service listens on; default --coordinator_address, so "
      "that it listens on that interface alone.",
  )
  parser.add_argument(
      "--local_device_ids", default="",
      help="Comma-separated indices of the devices of this process's host that it drives, e.g. "
      "4,5,6,7; default every device it sees.",
  )
  parser.add_argument(
      "--heartbeat_timeout_s", type=int, default=HEARTBEAT_TIMEOUT_S,
      help="Seconds after which the coordination service takes a process that sent it no "
      "heartbeat for dead and ends every process.",
  )
  parser.add_argument(
      "--shutdown_timeout_s", type=int, default=SHUTDOWN_TIMEOUT_S,
      help="Seconds a process that ends waits for the others to end too.",
  )
  parser.add_argument(
      "--initialization_timeout_s", type=int, default=INITIALIZATION_TIMEOUT_S,
      help="Seconds every process has to reach the coordination service.",
  )
  parser.add_argument(
      "--transfer_address", default="",
      help="host:port of this process's server for copies between devices of different "
      "processes, which JAX then makes over sockets: needed on CPU for a pipeline whose device "
      "meshes are in different processes. On GPUs the ROCm plugin makes them without it.",
  )


def initialize(args) -> None:
  """Starts JAX's distributed runtime for the flags of `add_flags` in `args`.

  Call it before anything creates a JAX backend, such as `jax.devices()`. With
  one process it checks the flags and starts nothing.
  """
  n, index = args.num_processes, args.process_id
  if n < 1 or not 0 <= index < n:
    raise ValueError(f"--process_id={index} is not a process of --num_processes={n}")
  if n == 1:
    if args.coordinator_address or args.transfer_address:
      raise ValueError("--coordinator_address and --transfer_address are for --num_processes "
                       "above 1")
    return
  if not args.coordinator_address:
    raise ValueError(f"--num_processes={n} needs --coordinator_address")
  import jax  # pylint: disable=g-import-not-at-top

  if args.transfer_address:
    jax.config.update("jax_cross_host_transfer_socket_address", args.transfer_address)
  local = [int(i) for i in args.local_device_ids.split(",")] if args.local_device_ids else None
  jax.distributed.initialize(
      coordinator_address=args.coordinator_address,
      num_processes=n,
      process_id=index,
      local_device_ids=local,
      cluster_detection_method="deactivate",
      initialization_timeout=args.initialization_timeout_s,
      coordinator_bind_address=args.coordinator_bind_address or args.coordinator_address,
      heartbeat_timeout_seconds=args.heartbeat_timeout_s,
      shutdown_timeout_seconds=args.shutdown_timeout_s,
  )


def shutdown() -> None:
  """Leaves JAX's distributed runtime, once every process has come to leave it;
  does nothing in a run of one process."""
  import jax  # pylint: disable=g-import-not-at-top

  if jax.distributed.is_initialized():
    jax.distributed.shutdown()


def check(args, devices) -> None:
  """Raises unless `devices`, every device of the run, are what the flags in
  `args` ask for: --num_processes processes that drive the same number of
  devices each, --local_device_ids of them here, and GPUs unless
  --platform=cpu."""
  import jax  # pylint: disable=g-import-not-at-top

  if (jax.process_count(), jax.process_index()) != (args.num_processes, args.process_id):
    raise RuntimeError(
        f"JAX runs process {jax.process_index()} of {jax.process_count()}, and the flags ask for "
        f"process {args.process_id} of {args.num_processes}")
  per_process = collections.Counter(d.process_index for d in devices)
  if sorted(per_process) != list(range(args.num_processes)) or len(set(per_process.values())) > 1:
    raise RuntimeError(f"the processes drive {dict(sorted(per_process.items()))} devices: every "
                       "process must drive the same number")
  here = per_process[args.process_id]
  if args.local_device_ids and here != len(args.local_device_ids.split(",")):
    raise RuntimeError(f"--local_device_ids={args.local_device_ids}, and JAX gives this process "
                       f"{here} devices")
  if args.num_processes > 1 and args.platform != "cpu" and devices[0].platform == "cpu":
    raise RuntimeError("JAX found no GPU and fell back to CPU: pass --platform=cpu for a run on "
                       "CPUs")


def _client():
  from jax._src import distributed  # pylint: disable=g-import-not-at-top

  # JAX has no public handle on its coordination service; Orbax uses this one too.
  client = distributed.global_state.client
  if client is None:
    raise RuntimeError("JAX's distributed runtime is not running")
  return client


def gather(name: str, value, timeout_s: float = 300.0) -> list:
  """`value`, which JSON represents, of every process by process index.

  Raises when a process has not given its value within `timeout_s`. With one
  process it returns `[value]`.
  """
  import jax  # pylint: disable=g-import-not-at-top

  n = jax.process_count()
  if n == 1:
    return [value]
  client = _client()
  key = f"jax_titan/{next(_CALLS)}/{name}"
  client.key_value_set(f"{key}/{jax.process_index()}", json.dumps(value, sort_keys=True))
  out = []
  for p in range(n):
    try:
      out.append(json.loads(client.blocking_key_value_get(f"{key}/{p}", int(timeout_s * 1000))))
    except Exception as e:  # pylint: disable=broad-exception-caught
      raise TimeoutError(f"process {p} gave no {name} within {timeout_s:.0f} s: {e}") from e
  return out


def agree(name: str, value, timeout_s: float = 300.0) -> None:
  """Raises, naming what each process holds, unless every process passes the
  same `value` (JSON) for `name`."""
  held = gather(name, value, timeout_s)
  if len({json.dumps(v, sort_keys=True) for v in held}) > 1:
    raise RuntimeError(f"the processes disagree about the {name}: "
                       + "; ".join(f"process {p} has {v}" for p, v in enumerate(held)))


def barrier(name: str, timeout_s: float = 300.0) -> None:
  """Returns once every process has called `barrier` for `name`."""
  import jax  # pylint: disable=g-import-not-at-top

  if jax.process_count() > 1:
    _client().wait_at_barrier(f"jax_titan/{next(_CALLS)}/{name}", int(timeout_s * 1000))


def clocks(name: str) -> dict:
  """This process's wall-clock and monotonic times, in nanoseconds, right after
  every process reached `name`, and the spread of the wall-clock times between
  processes, which bounds the error of aligning their records by wall-clock
  time."""
  barrier(name)
  wall, monotonic = time.time_ns(), time.monotonic_ns()
  walls = gather(f"clock/{name}", wall)
  return {"name": name, "wall_ns": wall, "monotonic_ns": monotonic,
          "wall_spread_ns": max(walls) - min(walls)}
