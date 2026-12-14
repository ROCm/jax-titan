"""MORI CCO ABI helpers shared by production Gluon kernels."""

import functools

import triton
import triton.language as tl
from mori.ir.gluon import cco as gluon_cco
from mori.ir.triton import cco
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

PACKET_WORDS = 8
WORLD = 8


@functools.cache
def extern_libs():
  """Returns the CCO device bitcode as Triton's ``extern_libs`` option.

  JAX-Triton's backend options must be hashable, so the mapping is given as
  (name, path) pairs, which Triton turns back into a mapping.
  """
  return tuple(sorted(gluon_cco.get_extern_libs().items()))


@gluon.jit
def gluon_packet_u64(packet, word: gl.constexpr):
  lo = gl.load(packet + word).to(gl.uint64)
  hi = gl.load(packet + word + 1).to(gl.uint64)
  return lo | (hi << 32)


@triton.jit
def packet_u64(packet, word):
  lo = tl.load(packet + word).to(tl.uint64)
  hi = tl.load(packet + word + 1).to(tl.uint64)
  return lo | (hi << 32)


@triton.jit
def wait_sdma_acquire(dev_comm, source, expected):
  """Waits for one peer's queue-0 signal with system acquire semantics."""
  slot = cco.Sdma.signal_slot(dev_comm, source, 0)
  pointer = slot.to(tl.pointer_type(tl.uint64), bitcast=True)
  while tl.atomic_add(pointer, 0, sem="acquire", scope="sys") < expected:
    pass


@triton.jit
def window_lsa_ptr(window, rank, offset):
  return cco.Window.lsa_ptr(window, rank, offset)
