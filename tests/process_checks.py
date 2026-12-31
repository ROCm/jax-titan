"""Checks that run in each of two JAX CPU processes of one run, for
test_multiprocess.py. Each prints one JSON line of what it found.

  python -c "import sys; sys.path.insert(0, 'tests'); import process_checks; \
      process_checks.main()" CHECK LAYOUT PROCESS_ID COORDINATOR_PORT TRANSFER_PORT

The layouts are those of docs/multi_process.md on 2 x 4 devices: B puts each
device mesh on one process, C each on both, and N is one device mesh of all.
"""

import json
import sys


def _start(process_id: int, coordinator_port: int, transfer_port: int):
  import jax  # pylint: disable=g-import-not-at-top

  jax.config.update("jax_platforms", "cpu")
  jax.config.update("jax_num_cpu_devices", 4)
  jax.config.update("jax_cross_host_transfer_socket_address", f"127.0.0.1:{transfer_port}")
  jax.distributed.initialize(
      coordinator_address=f"127.0.0.1:{coordinator_port}", num_processes=2,
      process_id=process_id, local_device_ids=[0, 1, 2, 3],
      cluster_detection_method="deactivate", initialization_timeout=60,
      heartbeat_timeout_seconds=30, shutdown_timeout_seconds=30)


def _meshes(layout: str):
  import jax  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top

  from jax_titan.runtime import placement  # pylint: disable=g-import-not-at-top

  a, b = placement.local_devices(jax.devices()).values()
  stages = {"B": (a, b), "C": (a[:2] + b[:2], a[2:] + b[2:]), "N": (a + b,)}[layout]
  return [jax.sharding.Mesh(np.array(s), ("data",)) for s in stages]


def _put(value, sharding):
  import numpy as np  # pylint: disable=g-import-not-at-top

  from jax_titan.runtime import placement  # pylint: disable=g-import-not-at-top

  return placement.put(np.asarray(value, np.float32), sharding)


def _local(array) -> list:
  """This process's shards of `array`: (index of the shard along its axis, or
  None when replicated, value)."""
  import numpy as np  # pylint: disable=g-import-not-at-top

  out = [(s.index[0].start if s.index else None, float(np.asarray(s.data).reshape(-1)[0]))
         for s in array.addressable_shards]
  return sorted(out, key=lambda t: (t[0] is None, t[0] or 0))


def stage_boundary(layout: str) -> dict:
  """One SGD step of two stages on the RFC's test vector: lanes x = [1, 2, 3, 4]
  on the first device mesh, h = 2x, y = 3h on the second, and the loss
  sum(w * y**2) / 8 with weights w = [1, 2, 3, 4] that only the second has."""
  import jax  # pylint: disable=g-import-not-at-top
  import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
  from jax.sharding import NamedSharding  # pylint: disable=g-import-not-at-top
  from jax.sharding import PartitionSpec as P  # pylint: disable=g-import-not-at-top
  from shardy.integrations.python.jax import mpmd  # pylint: disable=g-import-not-at-top

  meshes = _meshes(layout)
  config = mpmd.make_config({"mesh0": meshes[0], "mesh1": meshes[1]},
                            {"stage0": "mesh0", "stage1": "mesh1"},
                            read_input_output_mesh_from_shardings=True)

  def stage0(a, x):
    return a * x

  def stage1(b, h, w):
    y = b * h
    return jnp.sum(w * y * y) / 8, y

  def loss(params, x, w):
    h = mpmd.named_computation(stage0, name="stage0")(params[0], x)
    return mpmd.named_computation(stage1, name="stage1")(params[1], h, w)

  def step(params, x, w):
    (l, y), g = jax.value_and_grad(loss, has_aux=True)(params, x, w)
    return tuple(p - d / 128 for p, d in zip(params, g)), l, y, g

  rep = [NamedSharding(m, P()) for m in meshes]
  lanes = [NamedSharding(m, P("data")) for m in meshes]
  params = (_put(2.0, rep[0]), _put(3.0, rep[1]))
  new, l, y, g = mpmd.jit(
      step, config, in_shardings=((rep[0], rep[1]), lanes[0], lanes[1]),
      out_shardings=((rep[0], rep[1]), rep[1], lanes[1], (rep[0], rep[1])),
  )(params, _put([1, 2, 3, 4], lanes[0]), _put([1, 2, 3, 4], lanes[1]))
  return {"a": _local(new[0]), "b": _local(new[1]), "loss": _local(l), "y": _local(y),
          "grad_a": _local(g[0]), "grad_b": _local(g[1]),
          "y_devices": sorted(int(s.device.id) for s in y.addressable_shards)}


def status(layout: str) -> dict:
  """`status.read` of scalars on the last device mesh: the values, a value that
  is not finite, and the error when the processes read different steps."""
  import jax  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top
  from jax.sharding import NamedSharding  # pylint: disable=g-import-not-at-top
  from jax.sharding import PartitionSpec as P  # pylint: disable=g-import-not-at-top

  from jax_titan.runtime import status as step_status  # pylint: disable=g-import-not-at-top

  rep = NamedSharding(_meshes(layout)[-1], P())
  out = {"local_copies": len(_put(0.0, rep).addressable_shards)}
  try:
    float(_put(19.0, rep))
    out["float"] = "read"
  except RuntimeError as e:
    out["float"] = "non-addressable" if "non-addressable" in str(e) else str(e)
  out["values"] = step_status.read([_put(2.5, rep), _put(0.75, rep)], step=7)
  out["nan"] = [str(v) for v in step_status.read([_put(np.nan, rep), _put(0.75, rep)], step=8)]
  try:
    step_status.read([_put(1.0, rep)], step=9 + jax.process_index())
    out["other_step"] = "read"
  except RuntimeError as e:
    out["other_step"] = str(e)
  return out


def main():
  check, layout, process_id, coordinator_port, transfer_port = sys.argv[1:6]
  _start(int(process_id), int(coordinator_port), int(transfer_port))
  import jax  # pylint: disable=g-import-not-at-top

  found = {"status": status, "stage_boundary": stage_boundary}[check](layout)
  print(json.dumps({"process": jax.process_index(), **found}), flush=True)
  jax.distributed.shutdown()
