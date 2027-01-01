# Multi-node training

A run over several nodes is several trainer processes, one per node, each
driving the GPUs of its node. The processes join through
`jax.distributed.initialize` before anything else, and the devices of all of
them make the run's devices, so the degrees of parallelism multiply to the
GPUs of all nodes. Both kinds of layout run this way:

- **No pipeline** (FSDP with no flag, `--data_parallel`, `--tensor_parallel`):
  the step is one `jax.jit` program over every device, and its collectives
  cross nodes through RCCL.
- **A pipeline** (`--pipeline_parallel`): device mesh `i` takes the `i`-th block
  of consecutive devices, and the devices are ordered by process, so with one
  device mesh per node each stage runs on a node of its own. Each process runs
  the fragments of its stages. The activations and boundary gradients that
  cross from one process's stage to another's go through JAX's cross-host
  transfers (`jax_cross_host_transfer_socket_address`), over TCP between the
  processes' `--transfer_address`; the data-parallel reduction inside a stage
  stays on its node's RCCL.

## Flags

| Flag | Meaning |
|---|---|
| `--num_processes=N` | Processes of the run, one per node |
| `--process_id=I` | This process's index, 0 to N - 1 |
| `--coordinator_address=HOST:PORT` | The coordinator on process 0's node, at an address every node reaches |
| `--transfer_address=HOST:PORT` | This process's address for a pipeline's cross-host transfers; a fixed free port (port 0 is advertised as given, so the other processes cannot connect) |

Every process gets the same other flags. Each process generates or reads the
whole batch of a step, the same in all of them, and places only its own
devices' slices. Process 0 writes the run directory's `env.json` and
`results.json`; each process writes its own step records (`--log_file`, or
`train.p<I>.jsonl` in `--run_dir`). A pipeline leaves the loss on its last
stage's devices, so the process that holds it shares it with the others
through the coordinator's key-value store, and every process prints and
records the same loss.

Not in a multi-process run: `--save_params`, which gathers the parameters in
one process, and `--checkpoint_dir` with a pipeline, since each stage's arrays
lie in one process and Orbax saves no such array in a multi-process run.
Checkpoints of the no-pipeline layouts work, and resume with another number of
processes.

On CPU, `--platform=cpu` splits its 8 devices between the processes and uses
Gloo for the collectives, which is how `tests/test_multi_process.py` runs two
processes on one host:

```bash
for i in 0 1; do
  python -m jax_titan.trainer.train --platform=cpu --model=llama3-test --data=synthetic \
    --seq_len=64 --microbatches=4 --microbatch_size=4 --steps=4 --pipeline_parallel=2 \
    --num_processes=2 --process_id=$i --coordinator_address=127.0.0.1:29500 \
    --transfer_address=127.0.0.1:2960$i --log_file=/tmp/p$i.jsonl &
done; wait
```

## With Slurm

`scripts/slurm_submit.sh -N 2` submits a job of two nodes. `slurm_job.sh` then
runs once on each node: some schedulers start the batch script on every node
and Slurm on the first only, so each copy takes its node by a lock on the
shared filesystem, and the first copy starts the missing ones with `srun
--overlap`. Each node starts its container, writes its address to
`${JAX_TITAN_ROOT}/logs/slurm/<JobID>.nodes/`, waits for the others, and runs
its trainer process with the four flags above. Node `I` of the sorted node list
is process `I`; each node's log is `<JobID>.nodes/<node>.out` and its step
records `<JobID>.p<I>.jsonl`.

A job of several nodes builds nothing, since two nodes would write the same
wheels and venv: run `slurm_submit.sh --setup-only` on one node first. The
cluster's network goes in the settings file of `JT_SITE_ENV`, which every node
sources:

```bash
JT_NET_IF=ens3                 # the interface the other nodes reach
JT_COORD_PORT=29500            # defaults
JT_TRANSFER_PORT=29501
JT_DOCKER_ARGS=(...)           # more `docker run` arguments: RDMA devices and libraries
JT_TRAIN_ENV=(NCCL_...=...)    # the trainer's environment: RCCL's network settings
```

The values for AMD's Spur cluster, whose container needs the host's verbs
libraries and `NCCL_NET=IB` for RCCL to use its RDMA NICs, are in the
`jax_titan_slurm` skill's reference (`.agents/skills/jax_titan_slurm/reference.md`).
Check the first run's log for `NCCL INFO Using network IB` before trusting its
step times: RCCL falls back to TCP sockets without an error.

## Results (2026-12-31, 2 x 8 MI355X)

Llama 3.1 8B on synthetic batches of 65,536 tokens per step (32 sequences of
2048), 20 steps, on AMD's Spur cluster: one or two nodes of 8 MI355X, the
ionic NICs at 400 Gb/s each, RCCL 2.30.7 of TheRock 10.1 over IB with GPU
Direct RDMA (`NCCL_NET=IB`, each NUMA node's four NICs merged into one device).
Step times are medians over steps 5-19. The records are in
`docs/results/2026-12-31/`.

| Layout | Nodes | Flags | Step | Tokens/s | MFU | Peak HBM |
|---|---:|---|---:|---:|---:|---:|
| FSDP 8 | 1 | `--microbatches=8 --microbatch_size=4` | 766 ms | 85.6k | 20.0% | 26 GiB |
| PP 2 x DP 4, zero-bubble H1 | 1 | `--pipeline_parallel=2 --data_parallel=4 --microbatches=4 --microbatch_size=8 --stage_layers=18,14` | 1,284 ms | 51.1k | 11.9% | 136 GiB |
| FSDP 16 | 2 | as FSDP 8 | 1,167 ms | 56.2k | 6.6% | 16 GiB |
| PP 2 x DP 8, a stage per node | 2 | `--pipeline_parallel=2 --data_parallel=8`, as above | 940 ms | 69.7k | 8.1% | 136 GiB |

- The same work on twice the GPUs: the pipeline gets 27% faster on two nodes,
  with one stage on each, while FSDP gets 52% slower, since every parameter
  all-gather and gradient reduce-scatter now crosses nodes and each device
  holds half the batch. On two nodes the pipeline is 19% faster than FSDP; on
  one node, FSDP 8 is still the fastest at this number of tokens.
- The pipeline's cross-node traffic is its activations and boundary gradients:
  4 microbatches of 8 x 2048 x 4096 in bfloat16, each way. Each stage's
  data-parallel reduction stays on its node. The ROCm plugin carried the
  cross-node transfers over RCCL (`via NET/IB/<n>/GDRDMA` in the log), not over
  the TCP transfer server of `--transfer_address`, which the CPU backend uses.
- Both processes of each two-node run recorded the same losses, and the four
  runs start from the same loss (12.590) and agree at step 3 within 0.0007,
  the spread of bfloat16 between layouts.
- Compiling took 70 s for FSDP 16 and 132-137 s for the two-node pipeline,
  whose first step also connects RCCL's queue pairs between the nodes.

### Twice the tokens on two nodes (2027-01-01)

The two-node runs again with 131,072 tokens per step (64 sequences of 2048),
so that each GPU does the work it does on one node. The one-node rows are those
of 2026-12-31 above, from the same wheels and container image. The records are
in `docs/results/2027-01-01/`.

| Layout | Nodes | Flags | Step | Tokens/s | Per GPU | MFU | Peak HBM |
|---|---:|---|---:|---:|---:|---:|---:|
| FSDP 8 | 1 | as above | 766 ms | 85.6k | 10.7k | 20.0% | 26 GiB |
| FSDP 16 | 2 | `--microbatches=8 --microbatch_size=8` | 1,537 ms | 85.3k | 5.3k | 9.9% | 23 GiB |
| PP 2 x DP 4 | 1 | as above | 1,284 ms | 51.1k | 6.4k | 11.9% | 136 GiB |
| PP 2 x DP 8, a stage per node | 2 | `--pipeline_parallel=2 --data_parallel=8 --microbatches=4 --microbatch_size=16 --stage_layers=18,14` | 1,373 ms | 95.5k | 6.0k | 11.1% | 136 GiB |

- On two nodes the pipeline keeps 93% of its throughput per GPU on one node
  (PP 2 x DP 4). FSDP 16 keeps 50% of FSDP 8's, and trains no more tokens per
  second than one node: its all-gathers and reduce-scatters of the parameters
  cross nodes, where an all-reduce reaches 43 GB/s of bus bandwidth, against
  436 GB/s within a node (the `jax_titan_slurm` skill's reference).
- The two-node pipeline trains 12% more tokens per second than FSDP 8 on one
  node, on twice the GPUs. On one node the pipeline reaches 60% of FSDP 8's
  throughput per GPU (6.4k against 10.7k tokens/s); how that loss divides
  between the idle time of 4 microbatches over 2 stages and the parameter copy
  that each device of a stage trains was not measured.
- Both processes of each run recorded the same losses. The two layouts agree
  within 0.0004 through step 8 and drift apart by up to 0.05 from step 9, as
  the learning rate reaches its peak (10 warmup steps) on random tokens and the
  gradient norms spike in both.
