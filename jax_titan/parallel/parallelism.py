"""What a run asks for: the degrees of its parallel strategies, its stages and
its device meshes.

`resolve` makes a `Parallelism` from the flags and the devices of a run. A
builder and the layout functions read it, and no flag of parallelism
(`jax_titan.trainer.builders`, `jax_titan.trainer.layout`).

Every strategy has a degree, and the degrees multiply to the devices of the
run: `pipeline_parallel` device meshes, each of `data_parallel * fsdp_parallel`
devices along its data axis and `tensor_parallel` along its tensor axis. Data
parallelism replicates the parameters and the optimizer state along the data
axis, and FSDP shards them along it. Both above 1 is hybrid sharding, which no
layout runs yet.
"""

from collections.abc import Sequence
import dataclasses

import jax
import numpy as np

from jax_titan.parallel.sharding import DATA_AXIS
from jax_titan.parallel.sharding import TENSOR_AXIS


def degrees(
    num_devices: int,
    *,
    pipeline_parallel: int = 1,
    data_parallel: int = 1,
    fsdp_parallel: int | None = None,
    tensor_parallel: int = 1,
) -> tuple[int, int, int, int]:
  """The degrees of pipeline, data, FSDP and tensor parallelism of a run on
  `num_devices` devices.

  The degree of FSDP is what the others leave when it is None, and checked
  when it is given.
  """
  written = {"pipeline_parallel": pipeline_parallel, "data_parallel": data_parallel,
             "tensor_parallel": tensor_parallel}
  if fsdp_parallel is not None:
    written["fsdp_parallel"] = fsdp_parallel
  for name, degree in written.items():
    if degree < 1:
      raise ValueError(f"--{name}={degree}: a degree is 1 or more")
  others = pipeline_parallel * data_parallel * tensor_parallel
  if fsdp_parallel is None:
    if num_devices % others:
      raise ValueError(
          f"{num_devices} devices do not split into --pipeline_parallel={pipeline_parallel} x "
          f"--data_parallel={data_parallel} x --tensor_parallel={tensor_parallel}")
    fsdp_parallel = num_devices // others
  elif others * fsdp_parallel != num_devices:
    raise ValueError(
        f"--pipeline_parallel={pipeline_parallel} x --data_parallel={data_parallel} x "
        f"--fsdp_parallel={fsdp_parallel} x --tensor_parallel={tensor_parallel} is "
        f"{others * fsdp_parallel} devices, and the run has {num_devices}")
  if data_parallel > 1 and fsdp_parallel > 1:
    raise NotImplementedError(
        f"--data_parallel={data_parallel} with FSDP over {fsdp_parallel} devices is hybrid "
        "sharding, which no layout runs yet: for data parallelism alone, write "
        f"--data_parallel={data_parallel * fsdp_parallel}")
  return pipeline_parallel, data_parallel, fsdp_parallel, tensor_parallel


@dataclasses.dataclass(frozen=True)
class Parallelism:
  """The degrees, the stages and the device meshes of a run.

  `meshes` holds one `jax.sharding.Mesh` per degree of pipeline parallelism,
  all of one shape, with the axes `data` and `tensor`. Stage `i` of the model
  runs on `meshes[i % pipeline_parallel]`. `reduce_grads` is None until the
  model's builder settles it.
  """

  devices: tuple
  pipeline_parallel: int
  data_parallel: int
  fsdp_parallel: int
  tensor_parallel: int
  num_stages: int
  stage_layers: tuple | None
  schedule: str
  reduce_grads: str | None
  per_device: str
  mpmd_options: tuple
  meshes: tuple

  @property
  def data_axis_size(self) -> int:
    """The devices along the data axis of a device mesh."""
    return self.data_parallel * self.fsdp_parallel

  @property
  def reduces_per_step(self) -> bool:
    """Whether a stage of a pipeline keeps its gradients on each device until
    the last microbatch of a step."""
    return self.pipeline_parallel > 1 and self.reduce_grads == "step"

  def constrain(self, x):
    """`x`, an activation, kept in the batch's tensor placement, so that FSDP
    gathers the weights and not the activations.

    Where a stage runs on one device's share of a microbatch, it returns `x`.
    """
    if self.reduces_per_step:
      return x
    return jax.lax.with_sharding_constraint(
        x, jax.sharding.NamedSharding(self.meshes[0], jax.sharding.PartitionSpec(DATA_AXIS)))

  def describe(self) -> str:
    """One line for a run's log."""
    inside = [f"FSDP {self.fsdp_parallel}" if self.fsdp_parallel > 1
              else f"DP {self.data_parallel}"]
    if self.tensor_parallel > 1:
      inside.append(f"TP {self.tensor_parallel}")
    inside = " x ".join(inside)
    if self.pipeline_parallel == 1:
      stages = f", {self.num_stages} stages" if self.num_stages > 1 else ""
      return f"{inside} over {len(self.devices)} devices{stages}, no pipeline"
    line = (f"PP {self.pipeline_parallel} x {inside} | {self.num_stages} stages | "
            f"schedule={self.schedule or 'default'}")
    if self.reduce_grads:
      line += f" | gradients reduced per {self.reduce_grads}"
      if self.reduce_grads == "step" and self.per_device != "vmap":
        line += f" (copies via {self.per_device})"
    if self.mpmd_options:
      line += f" | {dict(self.mpmd_options)}"
    return line


def resolve(
    devices: Sequence,
    *,
    pipeline_parallel: int = 1,
    data_parallel: int = 1,
    fsdp_parallel: int | None = None,
    tensor_parallel: int = 1,
    num_stages: int | None = None,
    stage_layers: Sequence[int] | None = None,
    schedule: str = "ZERO_BUBBLE_H1",
    reduce_grads: str | None = None,
    per_device: str = "vmap",
    mpmd_options: Sequence = (),
) -> Parallelism:
  """The `Parallelism` of a run on `devices`.

  `num_stages` defaults to one stage per device mesh. Consecutive devices form
  a device mesh, and inside it consecutive devices share a tensor-parallel
  group.
  """
  devices = tuple(devices)
  pipeline_parallel, data_parallel, fsdp_parallel, tensor_parallel = degrees(
      len(devices), pipeline_parallel=pipeline_parallel, data_parallel=data_parallel,
      fsdp_parallel=fsdp_parallel, tensor_parallel=tensor_parallel)
  if num_stages is None:
    num_stages = pipeline_parallel
  if num_stages < 1 or num_stages % pipeline_parallel:
    raise ValueError(
        f"--num_stages={num_stages} does not split over --pipeline_parallel={pipeline_parallel} "
        "device meshes")
  if reduce_grads not in (None, "microbatch", "step"):
    raise ValueError(f"--reduce_grads={reduce_grads!r}; expected microbatch or step")
  if per_device not in ("vmap", "shard_map"):
    raise ValueError(f"--per_device={per_device!r}; expected vmap or shard_map")
  if pipeline_parallel == 1 and (reduce_grads == "step" or per_device != "vmap"):
    raise ValueError(
        "--reduce_grads=step and --per_device say how a pipeline reduces its gradients: "
        "without --pipeline_parallel a step has one reduction")
  per_mesh = len(devices) // pipeline_parallel
  shape = (data_parallel * fsdp_parallel, tensor_parallel)
  meshes = tuple(
      jax.sharding.Mesh(
          np.asarray(devices[i * per_mesh:(i + 1) * per_mesh]).reshape(shape),
          (DATA_AXIS, TENSOR_AXIS))
      for i in range(pipeline_parallel))
  return Parallelism(
      devices=devices, pipeline_parallel=pipeline_parallel, data_parallel=data_parallel,
      fsdp_parallel=fsdp_parallel, tensor_parallel=tensor_parallel, num_stages=num_stages,
      stage_layers=None if stage_layers is None else tuple(stage_layers), schedule=schedule,
      reduce_grads=reduce_grads, per_device=per_device, mpmd_options=tuple(mpmd_options),
      meshes=meshes)
