# Several processes

The trainer runs as several JAX processes that train as one run, one process
per host or per group of GPUs. Every process holds the same program, drives
its own devices and calls the program in the same order; JAX's distributed
runtime lets each see every other's devices. A step without a pipeline is one
`jax.jit` program over every device. A pipeline step is one Shardy MPMD
program, an IFRT IR program that each process runs on its own devices, with
the copies between device meshes going between processes where the meshes
lie in different ones. This is the first step of
[the SeleneRT RFC](https://github.com/ROCm/jax-titan/issues/79).

What has run: two processes on CPU, in every layout below, against a run of
one process, and resumed from checkpoints in fresh processes
(`tests/test_multiprocess.py`). Its `gpu(2)` tests, with one GPU per process,
passed on two MI355X GPUs of one host. No run has spanned two hosts yet.

## Running

Every process takes the same flags, but its index and the devices it drives:

| Flag | Meaning |
|---|---|
| `--num_processes=N` | the processes of the run; 1, the default, starts no distributed runtime |
| `--process_id=I` | this process's index, 0 to N - 1 |
| `--coordinator_address=HOST:PORT` | where process 0 serves JAX's coordination service; every process must reach it |
| `--coordinator_bind_address` | where the service listens; default the coordinator address, so that it listens on that interface alone |
| `--local_device_ids=4,5,6,7` | the GPUs of this process's host that it drives; default every GPU it sees |
| `--heartbeat_timeout_s`, `--shutdown_timeout_s`, `--initialization_timeout_s` | JAX's timeouts: 100, 300 and 300 s by default |
| `--transfer_address=HOST:PORT` | this process's server for copies between processes' devices over sockets; needed on CPU only |
| `--stage_devices` | which devices make each device mesh (below) |

Two processes on one host of 8 GPUs, a pipeline of two stages:

```bash
COMMON="--model=llama3.1-8b --pipeline_parallel=2 --data_parallel=4 --num_processes=2 \
  --coordinator_address=$(hostname -i):12355 --run_dir=$RUN"
python -m jax_titan.trainer.train $COMMON --process_id=0 --local_device_ids=0,1,2,3 &
python -m jax_titan.trainer.train $COMMON --process_id=1 --local_device_ids=4,5,6,7
```

On two hosts, each process drives its host's GPUs, and the coordinator
address is one that the other host reaches. On CPU, `--platform=cpu` shares 8
devices out among the processes, and each process needs a `--transfer_address`
of its own for a pipeline whose device meshes lie in different processes:
`tests/processes.py` starts such runs.

Before the first step, every process checks that JAX gives it what the flags
ask for (process count and index, the same number of devices in every process,
no fall back to CPU without `--platform=cpu`), and the processes agree, through
the coordination service rather than a device, on their flags but the
per-process ones and on the placement of every device mesh. A process that
disagrees fails with what every process holds; one that never arrives fails at
a timeout.

## Layouts

`--stage_devices` names the devices of each device mesh as `process:index`
pairs, device meshes separated by `/`, where `index` counts the devices JAX
gives that process. Without it a device mesh takes consecutive devices of
JAX's order, which goes by process. On 2 processes of 4 devices each:

| Layout | Flags | Device meshes | Crosses processes |
|---|---|---|---|
| N | `--data_parallel=8` (or none, FSDP) | one of all 8 | every reduction over the data axis |
| B | `--pipeline_parallel=2 --data_parallel=4` | mesh 0 on process 0, mesh 1 on process 1 | the activations and their gradients between the stages |
| C | B and `--stage_devices=0:0,0:1,1:0,1:1/0:2,0:3,1:2,1:3` | each mesh on 2 devices of each process | each stage's reductions over the data axis; the copies between stages stay in a process |

B is the layout where a process drives no device of a device mesh. With one
process per host, it moves the least between hosts for a model the size of
Llama 3.1 8B: in C each stage reduces its float32 gradients between the hosts.

## What each process does

- **Inputs.** Every process makes the whole batch of a step, from the seed and
  the step, and places only the shards that its own devices hold
  (`jax_titan.runtime.placement.put`), so placing a batch needs no collective.
- **Step status.** A step's loss and gradient norm are replicated on the last
  device mesh. Where every process drives a device of it, each reads its own
  replica. In B, process 1 holds them alone: it broadcasts them to every
  process with a count of the processes that sent and the step, which every
  process checks (`jax_titan.runtime.status`). Every process then takes the same
  decisions on non-finite values, validation and saves. Validation losses
  travel the same way.
- **Records.** Each process writes its own log, `train.jsonl` for process 0 and
  `train.p<i>.jsonl` for the others, and its own rank map, `env.json` and
  `env.p<i>.json`. The `start` event holds the process's devices and `clocks`:
  its wall-clock and monotonic times right after every process reached the
  start, and the spread of the wall-clock times between processes, which bounds
  the error of aligning their records by time. The `layout` event holds the
  process of every device of every device mesh (`mesh_processes`). The `memory`
  event holds the process's own devices. `results.json` and the figures come
  from process 0.

## Checkpoints

Every process saves and restores together, into a directory that every host
sees. When every device mesh spans every process (one process, N and C), the
checkpoint is the one a single process writes. When a device mesh lies in some
processes only (B), Orbax can write its arrays neither from a process that
holds none of them nor from one that holds all of them, which it takes for
pmap's host-local arrays: each stage is then a checkpoint of its own,
`stages/<stage>/<step>`, written by the processes of its device mesh alone, and
the step's `meta` says so (`"state": "stages"`, with `stage_processes`).

Either form restores into every layout of the same stages, on any number of
processes; each process reads only the stages it holds. A step counts once
every part of it is written: a run resumes from the latest such step, and the
parts of later steps that a failure cut off are deleted before they are
written again. A run of several processes keeps the latest two complete steps
itself.

`--save_params` writes the parameters from one process, so it takes one
process; `--quantization=fp8_delayed`, which runs without a pipeline, saves
its state in the checkpoint of N.

## When a process fails

The coordination service ends every process when one stops sending heartbeats
for `--heartbeat_timeout_s`. A process stuck in a collective keeps sending
them, so `--step_timeout` (the step watchdog) and XLA's
`--xla_gpu_execution_terminate_timeout` are what end a hung step. Restart all
processes with the same flags: they resume from the latest complete step. The
RFC's next steps add a driver that fences a failed attempt and restarts it
from a committed checkpoint.

## Diagnosis

- `scripts/perf_capture.sh PID OUT [--seconds S] [--sched]` captures Linux
  perf on one live process: counters, cycle samples with call stacks and their
  report, and with `--sched` the scheduler's view. Run it on the host with the
  host PID of a process in a container. Hosts with
  `kernel.perf_event_paranoid` above 2 allow it only to root or with
  `CAP_PERFMON`. Python 3.12 shows its own frames to perf when it runs with
  `-X perf`.
- `scripts/rocprof_run.sh OUT -- COMMAND` runs one process under rocprofv3,
  with kernels, memory copies, RCCL calls and ROCTx markers traced; in a run of
  several processes, start each process with it.

Both change step times: capture in runs of their own, and compare steps with a
run without them.

## Tests

`tests/test_multiprocess.py` runs two processes on CPU: the trainer in N, B
and C against a run of one process (B and C exactly, N within rounding), the
checkpoints of B, C and one process resumed in fresh processes in B, in N and
in one process, a step cut off in one stage, the RFC's test vector through
`mpmd.jit` lane by lane in B and C, and the step status. Its `gpu(2)` tests run
the trainer with one GPU per process, where the ROCm plugin makes the copies
between processes:

```bash
python -m pytest tests/test_multiprocess.py             # CPU
python -m pytest tests/test_multiprocess.py --gpus=2    # two GPUs
```

## Not yet

- A run across hosts, over TCP or RDMA from the containers
  ([multi-node notes](amd-jax-train-runbook/multi-node-notes.md)).
- A status replica on every device mesh from the compiled step, which would
  spare B its broadcast.
- MPMD programs do not use JAX's compilation cache, so every process compiles
  every start.
