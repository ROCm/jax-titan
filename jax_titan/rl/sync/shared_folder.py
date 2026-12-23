"""The `shared_folder` option: the policy's weights as a checkpoint's safetensors
files in a directory that every rollout replica reads, or fetches over HTTP from
a server on the trainer's node. It needs nothing of a GPU framework on either
side, reaches every engine that reloads weights from a path, and is the
reference that a GPU-direct sync is checked against."""

from collections.abc import Sequence
import pathlib
import time
from typing import Any

from jax_titan.rl import hf
from jax_titan.rl import sync


class SharedFolderSender(sync.Sender):
  """Writes each version into `path`, in shards of at most `max_shard_bytes`;
  the transport config of every replica is the directory."""

  name = "shared_folder"
  capabilities = frozenset({"engine:vllm", "engine:atom", "files"})

  def __init__(self, *, path, max_shard_bytes: int = 4 << 30):
    self.path = pathlib.Path(path)
    self.max_shard_bytes = int(max_shard_bytes)

  def setup(self, replicas: Sequence[sync.Replica]) -> list[dict]:
    return [{"path": str(self.path)} for _ in replicas]

  def connect(self) -> None:
    self.path.mkdir(parents=True, exist_ok=True)

  def prepare(self, tensors: Sequence[sync.TensorMeta], version: int) -> dict:
    return {"path": str(self.path), "version": int(version)}

  def send(self, tensors: Sequence[tuple[str, Any]], version: int) -> dict:
    start = time.perf_counter()
    files = hf.write_safetensors(self.path, tensors, self.max_shard_bytes)
    return {"bytes": sum(f.stat().st_size for f in files), "files": len(files),
            "tensors": len(tensors), "seconds": time.perf_counter() - start,
            "path": str(self.path), "version": int(version)}
