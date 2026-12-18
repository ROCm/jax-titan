"""A ctypes binding of the NCCL API, for RCCL on ROCm, and of the GPU runtime
calls a sender needs beside it.

Enough to send out of JAX buffers without torch: a unique id, a communicator,
an all-reduce and a broadcast, on a stream of the runtime's. `Nccl` loads the
library `JAX_TITAN_NCCL_LIBRARY` names, or the RCCL of the ROCm Python
packages JAX's ROCm plugin runs on, or `librccl.so.1` or NCCL's from the
system; `Runtime` likewise HIP's runtime, or CUDA's (`JAX_TITAN_GPU_RUNTIME`).
The process then holds one copy of each. The sender's RCCL must be the rollout
engine's, or one on its ROCm line.
"""

import ctypes
import os

import ml_dtypes
import numpy as np

UNIQUE_ID_BYTES = 128
# ncclDataType_t of each dtype a weight is sent in.
DTYPES = {
    np.dtype(np.int8): 0, np.dtype(np.uint8): 1, np.dtype(np.int32): 2, np.dtype(np.uint32): 3,
    np.dtype(np.int64): 4, np.dtype(np.uint64): 5, np.dtype(np.float16): 6,
    np.dtype(np.float32): 7, np.dtype(np.float64): 8, np.dtype(ml_dtypes.bfloat16): 9,
}
SUM = 0  # ncclSum


class UniqueId(ctypes.Structure):
  _fields_ = [("internal", ctypes.c_byte * UNIQUE_ID_BYTES)]


class NcclError(RuntimeError):
  pass


def _load(path: str | None, sdk_name: str, names: list[str]):
  """The library at `path`, or else the first to load of the ROCm Python
  packages' `sdk_name` and the system's `names`."""
  if path:
    names = [path]
  else:
    try:
      import rocm_sdk  # pylint: disable=g-import-not-at-top

      names = [str(p) for p in rocm_sdk.find_libraries(sdk_name)] + names
    except (ImportError, OSError, KeyError, ValueError, RuntimeError):
      pass
  errors = []
  for name in names:
    try:
      return ctypes.CDLL(name)
    except OSError as e:
      errors.append(f"{name}: {e}")
  raise OSError("; ".join(errors))


class Nccl:
  """NCCL's calls, raising `NcclError` on a failed one."""

  def __init__(self, path: str | None = None):
    self.lib = _load(path or os.environ.get("JAX_TITAN_NCCL_LIBRARY"), "rccl",
                     ["librccl.so.1", "librccl.so", "libnccl.so.2"])
    lib, c = self.lib, ctypes
    lib.ncclGetErrorString.restype = c.c_char_p
    lib.ncclGetErrorString.argtypes = [c.c_int]
    lib.ncclGetVersion.argtypes = [c.POINTER(c.c_int)]
    lib.ncclGetUniqueId.argtypes = [c.POINTER(UniqueId)]
    lib.ncclCommInitRank.argtypes = [c.POINTER(c.c_void_p), c.c_int, UniqueId, c.c_int]
    lib.ncclAllReduce.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int, c.c_int,
                                  c.c_void_p, c.c_void_p]
    lib.ncclBroadcast.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int, c.c_int,
                                  c.c_void_p, c.c_void_p]
    lib.ncclCommDestroy.argtypes = [c.c_void_p]

  def _check(self, result: int, call: str) -> None:
    if result:
      raise NcclError(f"{call}: {self.lib.ncclGetErrorString(result).decode()} ({result})")

  def version(self) -> int:
    version = ctypes.c_int()
    self._check(self.lib.ncclGetVersion(ctypes.byref(version)), "ncclGetVersion")
    return version.value

  def unique_id(self) -> bytes:
    uid = UniqueId()
    self._check(self.lib.ncclGetUniqueId(ctypes.byref(uid)), "ncclGetUniqueId")
    return bytes(bytearray(uid.internal))

  def comm_init_rank(self, world_size: int, unique_id: bytes, rank: int) -> ctypes.c_void_p:
    if len(unique_id) != UNIQUE_ID_BYTES:
      raise ValueError(f"a unique id is {UNIQUE_ID_BYTES} bytes, not {len(unique_id)}")
    uid = UniqueId()
    ctypes.memmove(uid.internal, unique_id, UNIQUE_ID_BYTES)
    comm = ctypes.c_void_p()
    self._check(self.lib.ncclCommInitRank(ctypes.byref(comm), world_size, uid, rank),
                "ncclCommInitRank")
    return comm

  def all_reduce(self, send: int, recv: int, count: int, dtype: int, op: int, comm, stream) -> None:
    self._check(self.lib.ncclAllReduce(send, recv, count, dtype, op, comm, stream), "ncclAllReduce")

  def broadcast(self, send: int, recv: int, count: int, dtype: int, root: int, comm, stream) -> None:
    self._check(self.lib.ncclBroadcast(send, recv, count, dtype, root, comm, stream),
                "ncclBroadcast")

  def comm_destroy(self, comm) -> None:
    self._check(self.lib.ncclCommDestroy(comm), "ncclCommDestroy")


class Runtime:
  """The GPU runtime's device of the calling thread, and streams."""

  def __init__(self, path: str | None = None):
    self.lib = _load(path or os.environ.get("JAX_TITAN_GPU_RUNTIME"), "amdhip64",
                     ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libcudart.so"])
    self.prefix = "cuda" if hasattr(self.lib, "cudaSetDevice") else "hip"
    c = ctypes
    self._fn("GetErrorString").restype = c.c_char_p
    self._fn("GetErrorString").argtypes = [c.c_int]
    self._fn("SetDevice").argtypes = [c.c_int]
    self._fn("StreamCreate").argtypes = [c.POINTER(c.c_void_p)]
    self._fn("StreamSynchronize").argtypes = [c.c_void_p]
    self._fn("StreamDestroy").argtypes = [c.c_void_p]

  def _fn(self, name):
    return getattr(self.lib, self.prefix + name)

  def _check(self, result: int, call: str) -> None:
    if result:
      raise RuntimeError(f"{self.prefix}{call}: {self._fn('GetErrorString')(result).decode()}")

  def set_device(self, index: int) -> None:
    self._check(self._fn("SetDevice")(index), "SetDevice")

  def stream_create(self) -> ctypes.c_void_p:
    stream = ctypes.c_void_p()
    self._check(self._fn("StreamCreate")(ctypes.byref(stream)), "StreamCreate")
    return stream

  def stream_synchronize(self, stream) -> None:
    self._check(self._fn("StreamSynchronize")(stream), "StreamSynchronize")

  def stream_destroy(self, stream) -> None:
    self._check(self._fn("StreamDestroy")(stream), "StreamDestroy")
