#!/usr/bin/env python3
"""One-process multi-GPU MORI CCO SDMA lifecycle and epoch-reuse smoke test."""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import os

import numpy as np
import triton
import triton.language as tl

from mori.cco import CCODevCommRequirements
from mori.cco import Communicator
from mori.cco import GDA_CONNECTION_NONE
from mori.ir.triton import cco


_COUNT = 256
_NBYTES = _COUNT * 4
_SEND_OFF = 0
_RECV_OFF = _NBYTES
_WINDOW_BYTES = _RECV_OFF + 8 * _NBYTES
_PER_RANK_VMM = 256 * 1024 * 1024
_H2D = 1
_D2H = 2


@triton.jit
def _ring_epoch(
    dev_comm,
    window,
    epoch,
    peer: tl.constexpr,
    source: tl.constexpr,
    dst_off: tl.constexpr,
    nbytes: tl.constexpr,
):
  cco.Sdma.put(
      dev_comm,
      peer,
      window,
      dst_off,
      window,
      _SEND_OFF,
      nbytes,
      0,
      coop=cco.CoopScope.BLOCK,
      local_signal=False,
      remote_signal=True,
  )
  cco.Sdma.quiet_queue(dev_comm, peer, 0)
  cco.Sdma.wait_signal(dev_comm, source, 0, epoch)


class _Hip:
  """The HIP calls needed to initialize threads and inspect window memory."""

  def __init__(self):
    self.lib = ctypes.CDLL("libamdhip64.so")
    self.lib.hipSetDevice.argtypes = [ctypes.c_int]
    self.lib.hipSetDevice.restype = ctypes.c_int
    self.lib.hipMemcpy.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    ]
    self.lib.hipMemcpy.restype = ctypes.c_int
    self.lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    self.lib.hipMemset.restype = ctypes.c_int
    self.lib.hipDeviceSynchronize.argtypes = []
    self.lib.hipDeviceSynchronize.restype = ctypes.c_int

  @staticmethod
  def _check(status: int, name: str):
    if status:
      raise RuntimeError(f"{name} failed with HIP status {status}")

  def set_device(self, rank: int):
    self._check(self.lib.hipSetDevice(rank), "hipSetDevice")

  def zero(self, ptr: int, size: int):
    self._check(self.lib.hipMemset(ptr, 0, size), "hipMemset")

  def write(self, ptr: int, values: list[int]):
    host = (ctypes.c_uint32 * len(values))(*values)
    self._check(
        self.lib.hipMemcpy(ptr, ctypes.addressof(host), ctypes.sizeof(host), _H2D),
        "hipMemcpy(H2D)",
    )

  def read(self, ptr: int, count: int) -> list[int]:
    host = (ctypes.c_uint32 * count)()
    self._check(
        self.lib.hipMemcpy(ctypes.addressof(host), ptr, ctypes.sizeof(host), _D2H),
        "hipMemcpy(D2H)",
    )
    return list(host)

  def sync(self):
    self._check(self.lib.hipDeviceSynchronize(), "hipDeviceSynchronize")


def _create_rank(rank: int, world: int, uid, hip: _Hip):
  hip.set_device(rank)
  comm = Communicator.init(world, rank, uid, per_rank_vmm=_PER_RANK_VMM)
  memory = comm.alloc_mem(_WINDOW_BYTES)
  window = comm.register_window(memory.ptr, memory.size)
  requirements = CCODevCommRequirements()
  requirements.gda_connection_type = GDA_CONNECTION_NONE
  requirements.gda_context_count = 0
  requirements.gda_signal_count = 0
  requirements.gda_counter_count = 0
  requirements.sdma_queue_count = 1
  dev_comm = comm.create_dev_comm(requirements)
  hip.zero(window.local_ptr, window.size)
  return comm, memory, window, dev_comm


def _destroy_rank(rank: int, resource, hip: _Hip):
  hip.set_device(rank)
  resource[0].destroy()


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--devices", type=int, default=8)
  parser.add_argument("--epochs", type=int, default=2)
  args = parser.parse_args()
  if os.environ.get("MORI_ENABLE_SDMA", "").lower() not in ("1", "true", "on"):
    raise RuntimeError("set MORI_ENABLE_SDMA=1 before starting the process")
  if args.devices != 8:
    raise ValueError("--devices must be 8")

  import jax
  from jax_titan import parallel
  from jax_titan.ops.providers import mori

  devices = jax.devices()[:args.devices]
  mesh = jax.sharding.Mesh(
      np.asarray(devices).reshape(args.devices, 1),
      (parallel.DATA_AXIS, parallel.TENSOR_AXIS),
  )
  runtime = mori.Runtime.create(devices, mesh, arena_bytes=16 * 1024 * 1024)
  try:
    query = np.asarray(jax.jit(mori.resource_query)(runtime.packet))
    expected_query = np.asarray(
        [[rank, args.devices, rank, args.devices] for rank in range(args.devices)],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(query, expected_query)
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(parallel.DATA_AXIS, None)
    )
    for epoch in range(1, args.epochs + 1):
      source = np.asarray(
          [
              [epoch * 100000 + rank * 1000 + i for i in range(_COUNT)]
              for rank in range(args.devices)
          ],
          dtype=np.uint32,
      )
      placed = jax.device_put(source, sharding)
      received = np.asarray(
          jax.jit(
              lambda packet, x: mori.gluon_sdma_ring(packet, x, epoch)
          )(
              runtime.packet, placed
          )
      )
      expected = np.asarray(
          [
              source[(rank - 1) % args.devices]
              for rank in range(args.devices)
          ],
          dtype=np.uint32,
      )
      np.testing.assert_array_equal(received, expected)
      counts = np.asarray(jax.jit(mori.gluon_signal_count)(runtime.packet))
      np.testing.assert_array_equal(
          counts, np.full((args.devices,), epoch, dtype=np.uint32)
      )
      print(
          f"epoch {epoch}: all {args.devices} ranks passed",
          flush=True,
      )
  finally:
    runtime.close()
  print("MORI CCO one-process SDMA smoke passed", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
