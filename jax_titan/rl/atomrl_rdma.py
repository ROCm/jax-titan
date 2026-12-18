"""AtomRL's `rdma` weight sync, sent from a JAX policy.

AtomRL's own backend (atomrl/engine/inference/rdma_weight_transfer.py at
ROCm/ATOM fd34c4eba): rank 0 of the trainer and every rollout worker form an
RCCL group of their own, and the trainer broadcasts the weights in buckets of
Hugging Face-named tensors, framed by ATOM's `rdma_protocol`. The JAX actor
answers AtomRL's calls for it with AtomRL's own sender: the policy's tensors,
exported to the host, become torch tensors that `send_weight_stream` packs into
buckets on the GPU and broadcasts. The actor's process therefore needs torch for
ROCm, AtomRL and ATOM besides JAX, and leaves the GPU memory a bucket takes
outside JAX's preallocation: the optional extra this module is.

`RdmaSender` is the same backend as a `jax_titan.rl.sync.Sender`, for a
controller that drives it through the generic contract.
"""

from collections.abc import Iterable, Sequence
import datetime
import socket
from typing import Any

import numpy as np

from jax_titan.rl import sync
from jax_titan.rl.atomrl_worker import to_torch


def interface_address(interface: str) -> str:
  """The IPv4 address of the network interface `interface`, as AtomRL's actor
  reports it for the group's rendezvous (`get_rdma_rendezvous`)."""
  import fcntl  # pylint: disable=g-import-not-at-top
  import struct  # pylint: disable=g-import-not-at-top

  sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  try:
    packed = struct.pack("256s", interface[:15].encode("utf-8"))
    return socket.inet_ntoa(fcntl.ioctl(sock.fileno(), 0x8915, packed)[20:24])  # SIOCGIFADDR
  finally:
    sock.close()


def free_port(host: str) -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind((host, 0))
    return int(sock.getsockname()[1])


def join(master_addr: str, master_port: int, world_size: int, group_name: str,
         timeout_s: int = 600):
  """Joins the weight group as its source, rank 0."""
  from atomrl.utils.independent_process_group import (  # pylint: disable=g-import-not-at-top
      init_independent_process_group)

  return init_independent_process_group(
      backend="nccl", init_method=f"tcp://{master_addr}:{master_port}",
      timeout=datetime.timedelta(seconds=int(timeout_s)), world_size=int(world_size), rank=0,
      group_name=group_name)


def leave(group) -> None:
  import torch.distributed as dist  # pylint: disable=g-import-not-at-top

  dist.destroy_process_group(group)


def send(group, tensors: Iterable[tuple[str, np.ndarray]], *, version: int, bucket_size_mb: int,
         fp8_quantize: bool = False, pow2_scales: bool = False,
         integrity_check: bool = False) -> dict[str, Any]:
  """Broadcasts `(name, host array)` pairs to the group as AtomRL's actor does
  in `send_weights_rdma`: optionally checked finite, optionally quantized to
  FP8 in 128x128 blocks, in buckets of `bucket_size_mb`."""
  # pylint: disable=g-import-not-at-top
  from atomrl.engine.inference.rdma_weight_transfer import send_weight_stream

  params = ((name, to_torch(value)) for name, value in tensors)
  if integrity_check:
    from atomrl.engine.inference.weight_integrity import require_finite_stream

    params = require_finite_stream(params, stage="export")
  if fp8_quantize:
    from atomrl.engine.inference.fp8_weight_quantizer import quantize_weights_fp8_per_block

    params = quantize_weights_fp8_per_block(params, pow2_scales=pow2_scales)
    if integrity_check:
      params = require_finite_stream(params, stage="fp8_quantize")
  stats = send_weight_stream(group, params, bucket_size_bytes=int(bucket_size_mb) << 20,
                             version=int(version))
  stats["writer"] = True
  stats["fp8_quantized"] = bool(fp8_quantize)
  return stats


class RdmaSender(sync.Sender):
  """The trainer's half of AtomRL's `rdma` backend. The group meets at the
  address of `interface`, or of the host, on a free port; each replica's config
  is the rendezvous and its first rank in the group."""

  name = "rdma"
  capabilities = frozenset({"gpu_direct", "engine:vllm", "engine:atom"})

  def __init__(self, *, interface: str | None = None, bucket_size_mb: int = 1024,
               timeout_s: int = 600, group_name: str = "jax-titan-rdma-weights",
               fp8_quantize: bool = False, pow2_scales: bool = False):
    self.interface = interface
    self.bucket_size_mb = int(bucket_size_mb)
    self.timeout_s = int(timeout_s)
    self.group_name = group_name
    self.fp8_quantize = bool(fp8_quantize)
    self.pow2_scales = bool(pow2_scales)
    self._rendezvous = None
    self._group = None
    self.world_size = 0

  def setup(self, replicas: Sequence[sync.Replica]) -> list[dict]:
    self.close()
    address = (interface_address(self.interface) if self.interface
               else socket.gethostbyname(socket.gethostname()))
    self._rendezvous = (address, free_port(address))
    self.world_size = 1 + sum(r.ranks for r in replicas)
    configs, offset = [], 1
    for replica in replicas:
      configs.append({"master_addr": address, "master_port": self._rendezvous[1],
                      "world_size": self.world_size, "rank_offset": offset,
                      "group_name": self.group_name})
      offset += replica.ranks
    return configs

  def connect(self) -> None:
    if self._rendezvous is None:
      raise RuntimeError("setup() comes before connect()")
    self._group = join(*self._rendezvous, self.world_size, self.group_name, self.timeout_s)

  def prepare(self, tensors: Sequence[sync.TensorMeta], version: int) -> dict:
    return {"version": int(version), "fp8_quantize": self.fp8_quantize}

  def send(self, tensors: Sequence[tuple[str, Any]], version: int) -> dict:
    if self._group is None:
      raise RuntimeError("connect() comes before send()")
    return send(self._group, tensors, version=version, bucket_size_mb=self.bucket_size_mb,
                fp8_quantize=self.fp8_quantize, pow2_scales=self.pow2_scales)

  def close(self) -> None:
    if self._group is not None:
      leave(self._group)
      self._group = None
