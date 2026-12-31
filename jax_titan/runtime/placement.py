"""Which device is each slot of a run's device meshes, and host data on them.

`--stage_devices` names the devices of each device mesh by process and local
index: `0:0,0:1/1:0,1:1` puts the first device mesh on the first two devices
JAX gives process 0 and the second on the first two of process 1. A device is
found by its process and its place among that process's devices, never from
its global id. `order` turns the flag into the order `jax_titan.parallel.resolve`
reads: one device mesh after another, each in the order of its data and tensor
axes. `describe` is what every process must agree on before the first step.

`put` places a host array that every process holds in full, each process only
on its own devices, so that placing needs no collective; `empty` makes an array
of devices that this process does not drive.
"""

from collections.abc import Sequence


def add_flags(parser) -> None:
  parser.add_argument(
      "--stage_devices", default="",
      help="The devices of each device mesh as process:index pairs, device meshes separated by "
      "'/', e.g. '0:0,0:1,1:0,1:1/0:2,0:3,1:2,1:3' for two device meshes that each span two "
      "processes; index counts the devices JAX gives the process. Default: JAX's order of the "
      "devices, by process, so that a device mesh takes consecutive devices.",
  )


def local_devices(devices) -> dict[int, list]:
  """`devices` by process index, each process's in the order of their ids."""
  out = {}
  for d in devices:
    out.setdefault(d.process_index, []).append(d)
  return {p: sorted(ds, key=lambda d: d.id) for p, ds in sorted(out.items())}


def order(devices: Sequence, spec: str, pipeline_parallel: int) -> list:
  """`devices` in the order `spec`, a --stage_devices value, names them, one
  device mesh after another; `devices` unchanged without `spec`."""
  if not spec:
    return list(devices)
  by_process = local_devices(devices)
  counts = {p: len(ds) for p, ds in by_process.items()}
  rows = spec.split("/")
  if len(rows) != pipeline_parallel:
    raise ValueError(f"--stage_devices names {len(rows)} device meshes, and "
                     f"--pipeline_parallel={pipeline_parallel}")
  out = []
  for row in rows:
    entries = row.split(",")
    if len(entries) * len(rows) != len(devices):
      raise ValueError(f"--stage_devices names {len(entries)} devices in '{row}': every device "
                       f"mesh has {len(devices) // len(rows)} of the run's {len(devices)}")
    for entry in entries:
      try:
        process, index = (int(x) for x in entry.split(":"))
        out.append(by_process[process][index])
      except (ValueError, KeyError, IndexError):
        raise ValueError(f"--stage_devices: '{entry}' is no process:index of the run's devices, "
                         f"of which the processes drive {counts}") from None
  if len(set(out)) != len(out):
    raise ValueError(f"--stage_devices names a device twice: {spec}")
  return out


def describe(parallelism) -> dict:
  """The placement of a run that every process must agree on: the global ids
  of each device mesh's devices, their processes and their kind."""
  meshes = [list(m.devices.flat) for m in parallelism.meshes]
  return {
      "meshes": [[int(d.id) for d in m] for m in meshes],
      "processes": [[int(d.process_index) for d in m] for m in meshes],
      "kind": sorted({d.device_kind for m in meshes for d in m}),
  }


def owners(sharding) -> list[int]:
  """The processes that drive devices of `sharding`."""
  return sorted({int(d.process_index) for d in sharding.device_set})


def put(host, shardings):
  """`host`, a tree of arrays that every process holds in full, as global
  arrays placed by `shardings`, a tree of the same structure."""
  import jax  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top

  def one(a, sharding):
    a = np.asarray(a)
    return jax.make_array_from_callback(a.shape, sharding, lambda index: a[index], dtype=a.dtype)

  return jax.tree.map(one, host, shardings)


def empty(abstract):
  """An array of the shape, dtype and sharding of `abstract`, a
  ShapeDtypeStruct, whose devices this process does not drive."""
  import jax  # pylint: disable=g-import-not-at-top

  return jax.make_array_from_single_device_arrays(
      abstract.shape, abstract.sharding, [], dtype=abstract.dtype)
