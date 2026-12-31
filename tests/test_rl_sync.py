"""The weight-sync senders: the registry, the shared folder, and the vLLM NCCL
sender's protocol, against a recording NCCL and, on two GPUs, RCCL."""

import base64
import ctypes
import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
import sys
import types

import ml_dtypes
import numpy as np
import pytest

from jax_titan.models import weights
from jax_titan.rl import sync
from jax_titan.rl.sync import rccl

UID = bytes(range(128))
TENSORS = [
    ("model.embed_tokens.weight",
     np.arange(24, dtype=np.float32).reshape(4, 6).astype(ml_dtypes.bfloat16)),
    ("model.norm.weight", np.linspace(0.0, 1.0, 6, dtype=np.float32)),
    ("lm_head.weight", np.full((3, 2), -2.5, ml_dtypes.bfloat16)),
]


def test_the_three_options_load_by_name():
  # pylint: disable=g-import-not-at-top
  from jax_titan.rl import atomrl_rdma
  from jax_titan.rl.sync import shared_folder
  from jax_titan.rl.sync import vllm_nccl

  assert sync.load("shared_folder") is shared_folder.SharedFolderSender
  assert sync.load("vllm_nccl") is vllm_nccl.VllmNcclSender
  assert sync.load("rdma") is atomrl_rdma.RdmaSender
  assert {"shared_folder", "vllm_nccl", "rdma"} <= set(sync.available())
  for name in ("shared_folder", "vllm_nccl", "rdma"):
    assert sync.load(name).name == name


def test_rendezvous_ports_are_probed_on_the_address_that_listens(monkeypatch):
  # pylint: disable=g-import-not-at-top
  from jax_titan.rl import atomrl_rdma
  from jax_titan.rl import atomrl_worker

  bound = []

  class Socket(socket.socket):

    def bind(self, address):
      bound.append(address[0])
      super().bind(address)

  monkeypatch.setattr(socket, "socket", Socket)
  atomrl_rdma.free_port("127.0.0.1")
  atomrl_worker.JaxActorWorker.find_free_port(
      types.SimpleNamespace(get_node_ip=lambda: "127.0.0.2"))
  assert bound == ["127.0.0.1", "127.0.0.2"]


class _EntryPoint:

  def __init__(self, name, cls):
    self.name, self.value, self._cls = name, f"pkg:{cls.__name__}", cls

  def load(self):
    return self._cls


def test_another_package_registers_a_sender(monkeypatch):

  class Mine(sync.Sender):
    name = "mine"

  class Other(sync.Sender):
    name = "mine"

  registered = [_EntryPoint("mine", Mine), _EntryPoint("shared_folder", Other)]
  monkeypatch.setattr(importlib.metadata, "entry_points",
                      lambda group: registered if group == sync.GROUP else [])
  assert sync.load("mine") is Mine
  assert "mine" in sync.available()
  # A name that ships with jax-titan stays jax-titan's.
  assert sync.load("shared_folder").__module__ == "jax_titan.rl.sync.shared_folder"
  registered.append(_EntryPoint("mine", Other))
  with pytest.raises(KeyError, match="2 packages register a weight-sync sender named 'mine'"):
    sync.load("mine")
  with pytest.raises(KeyError, match="no weight-sync sender named 'aqueduct'"):
    sync.load("aqueduct")


def test_the_shared_folder_holds_each_version_for_every_replica(tmp_path):
  sender = sync.load("shared_folder")(path=tmp_path / "w", max_shard_bytes=64)
  assert sender.setup([sync.Replica(2), sync.Replica(4)]) == [{"path": str(tmp_path / "w")}] * 2
  sender.connect()
  assert sender.prepare(sync.meta_of(TENSORS), 3) == {"path": str(tmp_path / "w"), "version": 3}
  stats = sender.send(TENSORS, 3)
  assert (stats["files"], stats["tensors"], stats["version"]) == (2, 3, 3)
  back = weights.read(tmp_path / "w")
  for name, value in TENSORS:
    assert back[name].dtype == value.dtype
    np.testing.assert_array_equal(back[name], value)


def test_meta_of_names_dtypes_as_torch_does():
  assert sync.meta_of(TENSORS) == [
      ("model.embed_tokens.weight", "bfloat16", (4, 6)), ("model.norm.weight", "float32", (6,)),
      ("lm_head.weight", "bfloat16", (3, 2))]


class RecordingNccl:
  """NCCL's calls as the sender makes them, and the bytes each broadcast sends."""

  sizes = {7: 4, 9: 2}

  def __init__(self):
    self.calls = []

  def unique_id(self):
    return UID

  def comm_init_rank(self, world_size, unique_id, rank):
    self.calls.append(("init", world_size, unique_id, rank))
    return "comm"

  def all_reduce(self, send, recv, count, dtype, op, comm, stream):
    assert send == recv
    self.calls.append(("all_reduce", count, dtype, op, comm, stream))

  def broadcast(self, send, recv, count, dtype, root, comm, stream):
    assert send == recv
    data = ctypes.string_at(send, count * self.sizes[dtype])
    self.calls.append(("broadcast", count, dtype, root, comm, stream, data))

  def comm_destroy(self, comm):
    self.calls.append(("destroy", comm))


class RecordingRuntime:

  def __init__(self):
    self.calls = []

  def set_device(self, index):
    self.calls.append(("set_device", index))

  def stream_create(self):
    return "stream"

  def stream_synchronize(self, stream):
    self.calls.append(("sync", stream))

  def stream_destroy(self, stream):
    self.calls.append(("stream_destroy", stream))


def test_vllm_nccl_speaks_vllms_nccl_weight_transfer():
  import jax  # pylint: disable=g-import-not-at-top

  nccl, runtime = RecordingNccl(), RecordingRuntime()
  sender = sync.load("vllm_nccl")(device=jax.devices()[3], nccl=nccl, runtime=runtime)
  with pytest.raises(RuntimeError, match="setup"):
    sender.connect()
  configs = sender.setup([sync.Replica(4), sync.Replica(2), sync.Replica(4)])
  uid = base64.b64encode(UID).decode()
  assert configs == [
      {"nccl_unique_id_b64": uid, "rank_offset": 1, "world_size": 11, "packed": False},
      {"nccl_unique_id_b64": uid, "rank_offset": 5, "world_size": 11, "packed": False},
      {"nccl_unique_id_b64": uid, "rank_offset": 7, "world_size": 11, "packed": False}]
  # vLLM decodes the id with standard base64 into NCCL's 128 bytes.
  assert base64.b64decode(configs[0]["nccl_unique_id_b64"]) == UID

  sender.connect()
  # Rank 0 joins, then matches the receivers' one-element float32 sum.
  assert nccl.calls == [("init", 11, UID, 0), ("all_reduce", 1, 7, 0, "comm", "stream")]
  assert runtime.calls[-1] == ("sync", "stream")

  info = sender.prepare(sync.meta_of(TENSORS), 1)
  assert info == {"names": [n for n, _ in TENSORS],
                  "dtype_names": ["bfloat16", "float32", "bfloat16"],
                  "shapes": [[4, 6], [6], [3, 2]]}
  nccl.calls.clear()
  stats = sender.send(TENSORS, 1)
  # One broadcast from rank 0 per tensor, in the order of the update info.
  assert [c[:6] for c in nccl.calls] == [("broadcast", 24, 9, 0, "comm", "stream"),
                                         ("broadcast", 6, 7, 0, "comm", "stream"),
                                         ("broadcast", 6, 9, 0, "comm", "stream")]
  assert [c[6] for c in nccl.calls] == [v.tobytes() for _, v in TENSORS]
  assert (stats["bytes"], stats["tensors"], stats["version"]) == (48 + 24 + 12, 3, 1)

  sender.close()
  assert nccl.calls[-1] == ("destroy", "comm")
  assert runtime.calls[-1] == ("stream_destroy", "stream")
  with pytest.raises(RuntimeError, match="connect"):
    sender.send(TENSORS, 2)


def test_vllm_nccl_refuses_a_dtype_nccl_does_not_send():
  import jax  # pylint: disable=g-import-not-at-top

  sender = sync.load("vllm_nccl")(device=jax.devices()[0], nccl=RecordingNccl(),
                                  runtime=RecordingRuntime())
  with pytest.raises(ValueError, match="mask is bool"):
    sender.prepare([sync.TensorMeta("mask", "bool", (2,))], 1)


def test_the_binding_reports_a_failed_call():
  try:
    nccl = rccl.Nccl()
  except OSError:
    pytest.skip("no RCCL or NCCL library")
  assert nccl.version() > 0
  with pytest.raises(ValueError, match="128 bytes"):
    nccl.comm_init_rank(2, b"short", 0)


_RECEIVER = """
import base64, hashlib, json, sys
import ml_dtypes, numpy as np, jax
from jax_titan.rl.sync import rccl

config, info = json.loads(sys.argv[1]), json.loads(sys.argv[2])
nccl, runtime = rccl.Nccl(), rccl.Runtime()
device = jax.devices()[1]
runtime.set_device(device.local_hardware_id or 0)
stream = runtime.stream_create()
comm = nccl.comm_init_rank(config["world_size"], base64.b64decode(config["nccl_unique_id_b64"]),
                           config["rank_offset"])
warm = jax.device_put(np.zeros(1, np.float32), device)
warm.block_until_ready()
p = warm.unsafe_buffer_pointer()
nccl.all_reduce(p, p, 1, rccl.DTYPES[np.dtype(np.float32)], rccl.SUM, comm, stream)
runtime.stream_synchronize(stream)
digests = []
for dtype, shape in zip(info["dtype_names"], info["shapes"]):
  dtype = np.dtype(ml_dtypes.bfloat16) if dtype == "bfloat16" else np.dtype(dtype)
  buffer = jax.device_put(np.zeros(shape, dtype), device)
  buffer.block_until_ready()
  p = buffer.unsafe_buffer_pointer()
  nccl.broadcast(p, p, buffer.size, rccl.DTYPES[dtype], 0, comm, stream)
  runtime.stream_synchronize(stream)
  digests.append(hashlib.sha256(np.asarray(buffer).tobytes()).hexdigest())
nccl.comm_destroy(comm)
print(json.dumps(digests))
"""


@pytest.mark.gpu(2)
def test_vllm_nccl_sends_out_of_jax_buffers_over_rccl():
  """The sender on the first GPU and, as vLLM's worker receives, a receiver on
  the second, in its own process."""
  import jax  # pylint: disable=g-import-not-at-top

  sender = sync.load("vllm_nccl")(device=jax.devices()[0])
  (config,) = sender.setup([sync.Replica(1)])
  info = sender.prepare(sync.meta_of(TENSORS), 1)
  # The receiver sees this process's GPUs and receives on the second.
  env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
  receiver = subprocess.Popen([sys.executable, "-c", _RECEIVER, json.dumps(config),
                               json.dumps(info)], env=env, stdout=subprocess.PIPE, text=True)
  try:
    sender.connect()
    sender.send(TENSORS, 1)
    # Before waiting for the receiver: it destroys its communicator, which
    # returns only once the sender destroys its own.
    sender.close()
    out, _ = receiver.communicate(timeout=300)
  finally:
    sender.close()
    receiver.kill()
  assert receiver.returncode == 0
  assert json.loads(out.strip().splitlines()[-1]) == [
      hashlib.sha256(v.tobytes()).hexdigest() for _, v in TENSORS]
