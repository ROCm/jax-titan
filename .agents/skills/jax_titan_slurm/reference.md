# Two nodes on Spur: JAX and RCCL from the TheRock container

What two-node jobs established on the Spur v3 pool on 2026-12-31: 2 x 8
MI355X, one JAX process per node in the TheRock 10.1 container, with the
wheels of `slurm_submit.sh --setup-only`. The trainer runs this way with and
without a pipeline (`docs/multi_node.md`); a transfer probe measured the
traffic of each placement first.

## The job

`slurm_submit.sh -N 2` and `slurm_job.sh` do all of this; it is here for jobs
written by hand.

- **Spur starts the batch script on every node of the job.** Each copy works
  on its own node only, guarded by a lock on the shared home (`mkdir
  "$DIR/$(hostname -s).lock"` is atomic on NFS), and writes its own log: all
  copies write the job's one `-o` file and overwrite each other's lines.
- Every copy stays until every node reports done or failed: a precaution,
  since a copy that exits early might end the job on the other node.
- Untested on Spur, because the script always started on both nodes: if
  only one copy starts, `srun --jobid "$SLURM_JOB_ID" --overlap -w <node>
  -N1 -n1 env SLURM_JOB_NODELIST="$SLURM_JOB_NODELIST" <cmd>` reaches the
  other node. Pass the variables the command reads; the session may not
  inherit them.
- Both nodes must agree on which one is process 0: expand
  `SLURM_JOB_NODELIST` (for example `crsuse2-m2m-v3-[026,175]`) and sort it
  on each node.
- On a node, the hostname resolves to 127.0.0.1. The coordinator is node 0's
  `ens3` address: `ip -o -4 addr show ens3 | awk '{print $4}' | cut -d/ -f1`.
- Synchronize through files on the shared home, and run `ls <dir>` before
  each test: NFS caches attributes, so a file written on one node can stay
  invisible on the other for up to a minute. Image pulls took 2-3 min on a
  node that did not have the image, and nodes became ready up to 40 s apart.

## Settings for `slurm_submit.sh -N`

In the `JT_SITE_ENV` file, which each node sources, so the paths resolve
there:

```bash
JT_NET_IF=ens3
L=/usr/lib/x86_64-linux-gnu
VERBS=$(readlink -f $L/libibverbs.so.1)
JT_DOCKER_ARGS=(
  --device=/dev/infiniband --ulimit memlock=-1:-1
  -v "$VERBS:$L/libibverbs.so.1:ro" -v "$VERBS:$L/libibverbs.so:ro"
  -v "$(readlink -f $L/libnl-3.so.200):$L/libnl-3.so.200:ro"
  -v "$(readlink -f $L/libnl-route-3.so.200):$L/libnl-route-3.so.200:ro"
  -v "$(readlink -f $L/libibverbs/libionic-rdmav34.so):$L/libibverbs/libionic-rdmav34.so:ro"
  -v /etc/libibverbs.d/ionic.driver:/etc/libibverbs.d/ionic.driver:ro
)
JT_TRAIN_ENV=(
  NCCL_NET=IB NCCL_IB_HCA=ionic NCCL_CROSS_NIC=0 NCCL_IB_GID_INDEX=1 NCCL_DMABUF_ENABLE=1
  NCCL_NET_GDR_LEVEL=PHB NCCL_SOCKET_IFNAME=ens3 NCCL_IB_DISABLE=0 NCCL_NET_PLUGIN=none
  NCCL_IB_TC=96 NCCL_IB_FIFO_TC=184 NCCL_IB_QPS_PER_CONNECTION=4 NCCL_IB_USE_INLINE=1
  NCCL_GDR_FLUSH_DISABLE=1 NCCL_GDRCOPY_ENABLE=0 NCCL_IGNORE_CPU_AFFINITY=1 IONIC_LOCKFREE=all
  NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
)
```

With these, Llama 3.1 8B at 65,536 tokens per step took 1,167 ms per step as
FSDP 16 and 940 ms as PP 2 x DP 8 with a stage per node, against 766 ms for
FSDP 8 and 1,284 ms for PP 2 x DP 4 on one node (`docs/multi_node.md`). Each
node's log showed `Using network IB` and channels `via NET/IB/8/GDRDMA` and
`via NET/IB/9/GDRDMA`, the merged NICs of the two NUMA nodes.

## RDMA in the container

The TheRock image has no verbs stack: no `libibverbs`, no `libnl`, no
providers. The host (Ubuntu 24.04, rdma-core `2410mlnx54`) has one with the
ionic provider, and the image has the same glibc (2.39). Mount the host's
files read-only, resolving the real paths on each node:

```bash
L=/usr/lib/x86_64-linux-gnu
VERBS=$(readlink -f $L/libibverbs.so.1)
docker run ... --device=/dev/infiniband --ulimit memlock=-1:-1 \
  -v "$VERBS":$L/libibverbs.so.1:ro \
  -v "$VERBS":$L/libibverbs.so:ro \
  -v "$(readlink -f $L/libnl-3.so.200)":$L/libnl-3.so.200:ro \
  -v "$(readlink -f $L/libnl-route-3.so.200)":$L/libnl-route-3.so.200:ro \
  -v "$(readlink -f $L/libibverbs/libionic-rdmav34.so)":$L/libibverbs/libionic-rdmav34.so:ro \
  -v /etc/libibverbs.d/ionic.driver:/etc/libibverbs.d/ionic.driver:ro ...
```

With these mounts, `ibv_get_device_list` in the container lists `ionic_0` to
`ionic_7`, and `ibv_open_device` succeeds. RCCL also needs the unversioned
`libibverbs.so`. Without it, RCCL logs `Could not open libibverbs.so`.

## RCCL across nodes

**Set `NCCL_NET=IB`.** TheRock 10.1 ships RCCL 2.30.7
(`_rocm_sdk_devel/lib/librccl.so.1`). For ionic NICs (`RCCL: Detected 1 IB
devices, primary type: 2`) it routes the network through its IB-CAST
transport by default. IB-CAST needs ionic's direct-verbs library
(`libionic.so`, with `ionic_dv_pd_set_udma_mask`), which the container
lacks.

Without that library, the log shows `Failed to open libionic.so[.1]`, then
`net_ib_cast/init_tmp.cc:673 -> 3` and `Failed to initialize NET plugin
IB-CAST`. RCCL then goes straight to `Socket`, TCP over `ens3`, without
trying its classic IB transport. It still prints `NET/IB : Using
[0]ionic_0`, for its RMA proxy, so that line proves nothing.

`NCCL_NET=IB` selects the classic IB transport. With it and the mounts
above, both nodes logged `Using network IB`, channels `via
NET/IB/<n>/GDRDMA`, and `GPU Direct RDMA Enabled for HCA 0 'ionic_0'`
(job 489363). Making IB-CAST work instead, with the host's
`libionic.so.1.1.2410` mounted, is untested.

The settings, from the cluster's tested configuration plus `NCCL_NET=IB`:

```bash
export NCCL_NET=IB NCCL_IB_HCA=ionic_0      # or NCCL_IB_HCA=ionic NCCL_CROSS_NIC=0: see below
export NCCL_IB_GID_INDEX=1 NCCL_DMABUF_ENABLE=1 NCCL_NET_GDR_LEVEL=PHB
export NCCL_SOCKET_IFNAME=ens3 NCCL_IB_DISABLE=0 NCCL_NET_PLUGIN=none
export NCCL_IB_TC=96 NCCL_IB_FIFO_TC=184 NCCL_IB_QPS_PER_CONNECTION=4 NCCL_IB_USE_INLINE=1
export NCCL_GDR_FLUSH_DISABLE=1 NCCL_GDRCOPY_ENABLE=0 NCCL_IGNORE_CPU_AFFINITY=1 IONIC_LOCKFREE=all
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
```

**Gate before a long run.** Run one small cross-node transfer first and read
its log on both nodes. Go on only if both show `Using network IB` and
channels `via NET/IB/<n>/GDRDMA`. A fallback otherwise costs the whole run:
an all-reduce over TCP is about 30 times slower than on one node.

**Several NICs.** With `NCCL_IB_HCA=ionic`, RCCL merges each NUMA node's four
NICs into one virtual device: `[8] name=ionic_0+ionic_1+ionic_2+ionic_3
speed=1600000` and `[9]` for `ionic_4` to `ionic_7`. GPUs 0-3 all use
device 8. This merging is what was measured, not one NIC per GPU. A rail per
GPU, with merging turned off, is untested.

## Measured (2026-12-31, 8x MI355X per node)

**One node, RCCL over xGMI.** Five nodes (026, 028, 175, 186, 245) agreed within
0.2% on the all-reduces and 2.5% on the transfers.

| Transfer | Size per GPU | Time | Bandwidth |
|---|---:|---:|---|
| GPU i to GPU i+4, 4 pairs at once | 8 MiB | 0.18 ms | 46 GB/s per pair |
| same | 32 MiB | 0.57 ms | 58 GB/s per pair, 233 GB/s in all |
| same | 128 MiB | 2.15 ms | 62 GB/s per pair |
| same, both directions at once | 32 MiB | 0.59 ms | 451 GB/s in all |
| all-reduce over GPUs 0-3, float32 | 17.8 GB | 143 ms | 187 GB/s bus |
| the same on GPUs 4-7 at the same time | 17.8 GB | 143 ms | no slowdown |
| all-reduce over all 8 GPUs | 32.1 GB | 129 ms | 436 GB/s bus |

17.8 GB is stage 0's float32 gradients for Llama 3.1 8B split 18/14, and
32.1 GB is the whole model's. A 4-GPU all-reduce reaches 43% of the 8-GPU
bus bandwidth.

**Two nodes, RDMA with GPU Direct (`NCCL_NET=IB`).** Nodes 028 and 186, GPUs
0-3 on each.

| Transfer | Size per GPU | `ionic_0` only | NUMA-0 NICs merged |
|---|---:|---:|---:|
| host A GPU i to host B GPU i, 4 pairs at once | 8 MiB | 0.81 ms | 0.48 ms |
| same | 32 MiB | 3.19 ms (42 GB/s in all) | 1.78 ms (75 GB/s in all) |
| same | 128 MiB | 12.8 ms (42 GB/s) | 6.9 ms (78 GB/s) |
| same, both directions at once | 32 MiB | 3.30 ms (81 GB/s) | 2.78 ms (97 GB/s) |
| all-reduce, 2 GPUs on each host | 17.8 GB | 616 ms (43 GB/s bus) | 609 ms (44 GB/s bus) |
| two such all-reduces at once (GPUs 0-1 + 2-3 of each host) | 17.8 GB | 1,384 ms | 621 ms |
| all-reduce, 4 GPUs on each host | 32.1 GB | 1,590 ms (35 GB/s bus) | 1,297 ms (43 GB/s bus) |

- One NIC carries about 336 Gb/s of its 400.
- Merging four NICs gave 1.8 times that for transfers between pairs, about
  600 Gb/s of a nominal 1.6 Tb/s.
- Merging left a single all-reduce unchanged, but kept two concurrent ones
  from sharing a link: 621 ms instead of 1,384 ms.
- A stage's all-reduce across hosts takes 4.3 times as long as on one host,
  and 6.9 times less than over TCP.

**Two nodes, RCCL fell back to TCP over `ens3`.** Without `NCCL_NET=IB`. A
baseline, not RDMA.

| Transfer | Size per GPU | Time |
|---|---:|---:|
| host A GPU i to host B GPU i, 4 pairs at once | 32 MiB | 12.1-12.2 ms (11 GB/s in all) |
| same, both directions at once | 32 MiB | 12.6-18.6 ms |
| all-reduce, 2 GPUs on each host | 17.8 GB | 4.23-4.30 s (6.2-6.3 GB/s bus) |
| two such all-reduces at once | 17.8 GB | 4.68-4.77 s |
| all-reduce, 4 GPUs on each host | 32.1 GB | 8.6-10.4 s |
