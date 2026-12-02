"""The parallelism of a run: its degrees and device meshes, and the shardings
of model state inside a device mesh under DP, FSDP and TP."""

from jax_titan.parallel.parallelism import degrees
from jax_titan.parallel.parallelism import Parallelism
from jax_titan.parallel.parallelism import resolve
from jax_titan.parallel.sharding import DATA_AXIS
from jax_titan.parallel.sharding import RULE
from jax_titan.parallel.sharding import SCANNED_AXIS
from jax_titan.parallel.sharding import TENSOR_AXIS
from jax_titan.parallel.sharding import TENSOR_PARALLEL_AXES
from jax_titan.parallel.sharding import spec
from jax_titan.parallel.sharding import tree_specs
from jax_titan.parallel.sharding import unsharded
from jax_titan.parallel.sharding import without_axis

__all__ = [
    "DATA_AXIS",
    "Parallelism",
    "RULE",
    "SCANNED_AXIS",
    "TENSOR_AXIS",
    "TENSOR_PARALLEL_AXES",
    "degrees",
    "resolve",
    "spec",
    "tree_specs",
    "unsharded",
    "without_axis",
]
