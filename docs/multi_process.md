# Several processes

The trainer runs as several JAX processes that train as one run, one process
per host or per group of GPUs. Every process holds the same program, drives
its own devices and calls the program in the same order; JAX's distributed
runtime lets each see every other's devices. A step without a pipeline is one
`jax.jit` program over every device. A pipeline step is one Shardy MPMD
program, an IFRT IR program that each process runs on its own devices, with
the copies between device meshes going between processes where the meshes
lie in different ones. A driver runs the processes of a run as attempts and
restarts them from the last committed checkpoint when one fails, optionally
with each process under SeleneRT's native agent ([selene_rt.md](selene_rt.md)).
These are the first steps of
[the SeleneRT RFC](https://github.com/ROCm/jax-titan/issues/79).

What has run: two processes on CPU, in every layout below, against a run of
one process, and resumed from checkpoints in fresh processes
(`tests/test_multiprocess.py`); the driver's recovery drills, two processes on
CPU that lose one and end with the losses of a run without a fault
(`tests/test_recovery.py`). Their `gpu(2)` tests, with one GPU per process,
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
itself, or every step with `--checkpoint_keep=0`, as under the driver, which
deletes the ones a restart cannot need.

`--save_params` writes the parameters from one process, so it takes one
process; `--quantization=fp8_delayed`, which runs without a pipeline, saves
its state in the checkpoint of N.

## When a process fails

The coordination service ends every process when one stops sending heartbeats
for `--heartbeat_timeout_s`. A process stuck in a collective keeps sending
them, so `--step_timeout` (the step watchdog) and XLA's
`--xla_gpu_execution_terminate_timeout` are what end a hung step. Restart all
processes with the same flags: they resume from the latest complete step. The
driver does this itself.

## Restarts: the driver

`jax_titan.runtime.driver` starts every process of a run on its host, as an
attempt, and restarts the run from its last committed checkpoint when a
process fails:

```bash
python -m jax_titan.runtime.driver --run_dir=$RUN --num_processes=2 \
  --local_device_ids=0,1,2,3/4,5,6,7 --max_restarts=2 -- \
  --model=llama3.1-8b --pipeline_parallel=2 --data_parallel=4 --checkpoint_every=50 ...
```

The trainer's flags go after `--`; the driver sets each process's index,
devices, coordinator, checkpoint directory and run directory itself and
refuses them there. On CPU, `--transfers` gives each process a transfer
address.

- **Attempts.** Each attempt has a coordinator of its own and a checkpoint
  directory of its own, `RUN/attempts/<k>/checkpoints`, and restores the
  committed checkpoint, which may be another attempt's: the trainer reads it
  through `--restore_from` and `--restore_step` and never writes there. All
  attempts log to `RUN/trainer`, where `observability.ettr` reads them.
- **Records.** Each process sends the driver its records over a socket it
  inherits (`--events=fd:N`): it started, restored or initialized its state,
  compiled, checked an update's status, has the state of an update ready on
  its devices, saves a checkpoint, paused, ended. A record carries the run,
  attempt, plan digest, process and a number without gaps, and the driver
  fails the attempt on one from another plan, out of order or malformed. A
  process never waits for the driver: routine records replace one another
  while the socket is full (`jax_titan.runtime.events`).
- **Commits.** The driver alone writes `RUN/committed.json`, the checkpoint a
  restart restores, and replaces it whole. It moves it to each later step that
  the active attempt has written completely, never back, and never for an
  attempt it has revoked. It alone deletes checkpoints: once the active attempt
  has published, all but its latest `--keep` complete steps, and every earlier
  attempt's.
- **Faults.** A process that exits before the run ends, breaks the protocol or
  misses a deadline (`--deadline_startup_s`, `--deadline_step_s`,
  `--deadline_save_s`, `--deadline_drain_s`) fails the attempt. The driver
  revokes it, sends every process group SIGTERM and, after `--grace_s`, SIGKILL,
  confirms that no process of the attempt is left, and starts the next attempt,
  at most `--max_restarts` times. It stops without a restart when a process is
  left, and when it is interrupted. JAX's preemption service catches SIGTERM,
  so a trainer process ends at the SIGKILL.
- **Agents.** `--agent=PATH` runs each process under SeleneRT's agent, which
  enforces the deadlines on the process's host, stops the process and what it
  left, and reports its own faults ([selene_rt.md](selene_rt.md)).
- **Drills.** `--inject=KIND:RANK:STEP` makes one fault in the first attempt:
  `after_ready` pauses every process once the state after `STEP` updates is
  ready and the checkpoints saved before it are written (the trainer's
  `--pause_at_step`), and kills process `RANK`; `at_step`
  kills it when it reports update `STEP`; `while_saving` kills it while the
  checkpoint of `STEP` is written.

The driver writes `RUN/driver/decisions.jsonl`, the ordered record of what it
did (launch, publish, delete, inject, fault, fenced, complete), and
`RUN/driver/events.jsonl`, every record it accepted with the time it got it.
Each attempt's command lines and the reference it restored are in
`RUN/attempts/<k>/manifest.json`, and its processes' output beside it. At the
end, `RUN/driver/summary.json` has each recovery: the updates every process
held ready at the fault (`held`) and had checked (`checked`), the step
restored, the updates replayed (`held` minus it) and redone (`checked` minus
it), and the seconds from the fault to the processes' end, the relaunch, the
restore, the compiled step, the first update, the gap between updates and the
first new commit. In the CPU drill of a toy model with the default grace
period, the fault took 10 s to fence, all of it the grace period, and the next
attempt made its first update 5 s later.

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
`mpmd.jit` lane by lane in B and C, and the step status.

`tests/test_driver.py` checks the driver on its own, against processes,
checkpoints and a clock it fakes: commits, retention, stale and broken
records, every deadline, fencing, the restart budget, cancellation and the
injections; and the records' wire format and sender. `tests/test_recovery.py`
runs the driver with two trainer processes on CPU in B: a run without a fault,
and drills that kill a process after a ready state, at an update and while it
saves, each resumed exactly from the committed step; the first also under
agents, and an agent that stops a process for its deadline.
`tests/test_agent.py` tests the agent itself.

The `gpu(2)` tests of both files give each process one GPU, where the ROCm
plugin makes the copies between processes. There the drill's losses agree with
those of a run without a fault within 1e-6: XLA's GPU kernels differ between
runs in the last bit, also before the fault.

```bash
python -m pytest tests/test_multiprocess.py tests/test_driver.py tests/test_recovery.py \
  tests/test_agent.py
python -m pytest tests/test_multiprocess.py tests/test_recovery.py --gpus=2
```

## Not yet

- A run across hosts, over TCP or RDMA from the containers
  ([multi-node notes](amd-jax-train-runbook/multi-node-notes.md)); the driver
  starts processes on its own host only.
- A status replica on every device mesh from the compiled step, which would
  spare B its broadcast.
- MPMD programs do not use JAX's compilation cache, so every process compiles
  every start.
