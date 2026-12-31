#!/usr/bin/env bash
# Runs JAX-Titan's actor under AtomRL on one node, in two containers on the
# host's network that make one Ray cluster. AtomRL's image with the actor's
# module (docker/atomrl-rollout.Dockerfile) holds the Ray head, the driver and
# the rollout on the first ROLLOUT_GPUS GPUs; the JAX image
# (docker/atomrl.Dockerfile) joins with the next TRAINER_GPUS and the resource
# jax_trainer, which the actor of AtomRL's JaxTitan example asks for. Both
# containers mount this checkout and ATOM_SRC, the latter over the ATOM of
# AtomRL's image as AtomRL's examples do with --atom-src: the actor runs the
# driver's AtomRL, and AtomRL, which imports ATOM, the ATOM of its own commit.
# With --ipc=host they share the host's /dev/shm, where AtomRL's shared-folder
# weight sync writes. Run on the host:
#
#   scripts/atomrl_run.sh up      # the containers and the cluster
#   scripts/atomrl_run.sh smoke   # the actor from the driver, on a tiny random model
#   scripts/atomrl_run.sh train   # AtomRL's examples/GRPO/run_grpo.sh on CONFIG
#   scripts/atomrl_run.sh down
#
# ATOM_SRC is an ATOM checkout, with AtomRL in its atomrl directory, at the
# commit ATOMRL_COMMIT in jax_titan/rl/atomrl_worker.py names or one with the
# same trainer contract. train needs the
# DATA_ROOT that up mounted, with the data of the example, the model MODEL_PATH
# (its Qwen3-8B-Base by default) and MAXTEXT_CKPT, that model's MaxText
# checkpoint; STEPS and EXTRA_OVERRIDE go to run_grpo.sh, and down removes the
# folder of the weight sync. CPU=1 gives the containers no GPUs: Ray
# counts them all the same and the actor's JAX runs on as many CPU devices, for
# smoke. PORT_OFFSET moves the cluster's fixed ports, for a host that runs
# another cluster. JAX_XLA_FLAGS is the actor's XLA_FLAGS on GPUs, such as
# scripts/env.sh's JAX_TITAN_ROCM_XLA_FLAGS, which the MX recipes need.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
NAME=${NAME:-${USER}_atomrl_jax}
JAX_IMAGE=${JAX_IMAGE:-jax-titan-atomrl}
ROLLOUT_IMAGE=${ROLLOUT_IMAGE:-jax-titan-atomrl-rollout}
ROLLOUT_GPUS=${ROLLOUT_GPUS:-4}
TRAINER_GPUS=${TRAINER_GPUS:-4}
CPU=${CPU:-0}
NODE_IP=${NODE_IP:-$(hostname -I | awk '{print $1}')}
PORT_OFFSET=${PORT_OFFSET:-0}
RAY_PORT=$((6379 + PORT_OFFSET))
CONFIG=${CONFIG:-examples/JaxTitan/configs/grpo_qwen3_8b_base_jax_titan_vllm_tp4.yaml}
ROLLOUT=${NAME}_rollout
JAX=${NAME}_jax
# Where AtomRL's release image keeps ATOM and AtomRL (atom_mount and
# atomrl_mount in atomrl/examples/examples.yaml), as the JAX image does too.
ATOM_MOUNT=/opt/atomrl/ATOM
ROLLOUT_ATOMRL=${ATOM_MOUNT}/atomrl
# The folder of train's weight sync. The host's /dev/shm is shared by every
# container on the host's IPC namespace, so it is not the config's default.
WEIGHTS=/dev/shm/${NAME}_weights

trainer_gpus() {
  seq -s, "${ROLLOUT_GPUS}" $((ROLLOUT_GPUS + TRAINER_GPUS - 1))
}

up() {
  : "${ATOM_SRC:?an ATOM checkout}"
  local data_root=${DATA_ROOT:-} interface gpus=() common=() jax_env=()
  interface=$(ip -o -4 addr show | awk -v ip="${NODE_IP}" 'index($4, ip "/") == 1 {print $2; exit}')
  if [[ ${CPU} == 1 ]]; then
    jax_env=(-e JAX_PLATFORMS=cpu -e "XLA_FLAGS=--xla_force_host_platform_device_count=${TRAINER_GPUS}")
  else
    gpus=(--device=/dev/kfd --device=/dev/dri --group-add video
          --group-add "$(getent group render | cut -d: -f3)")
    if [[ -n ${JAX_XLA_FLAGS:-} ]]; then
      jax_env=(-e "XLA_FLAGS=${JAX_XLA_FLAGS}")
    fi
  fi
  # Ray's token authentication: one token for the nodes and drivers of the cluster.
  # The containers run as the host's user, who then owns what they write to DATA_ROOT
  # and ATOM_SRC, with a home in /tmp; they leave no bytecode in the checkouts.
  common=(-d --network=host --ipc=host --security-opt seccomp=unconfined --cap-add=SYS_PTRACE
          --user "$(id -u):$(id -g)" -e HOME=/tmp -e "USER=$(id -un)" -e "LOGNAME=$(id -un)"
          --label "atomrl_run.data_root=${data_root}" --label "atomrl_run.cpu=${CPU}"
          -e RAY_USAGE_STATS_ENABLED=0
          -e RAY_AUTH_MODE=token -e "RAY_AUTH_TOKEN=${RAY_AUTH_TOKEN:-$(openssl rand -hex 32)}"
          -e "NCCL_SOCKET_IFNAME=${interface:?no interface has ${NODE_IP}}"
          -e PYTHONDONTWRITEBYTECODE=1 -v "${REPO}:/opt/jax-titan:ro" -v "${ATOM_SRC}:${ATOM_MOUNT}")
  if [[ -n ${data_root} ]]; then
    common+=(-v "${data_root}:${data_root}" -e "DATA_ROOT=${data_root}")
  fi

  docker run --name "${ROLLOUT}" "${common[@]}" "${gpus[@]}" \
    "${ROLLOUT_IMAGE}" sleep infinity >/dev/null
  # Ray takes a node's GPUs from HIP_VISIBLE_DEVICES and gives each actor its
  # own; the actor moves them to CUDA_VISIBLE_DEVICES (jax_titan.rl.atomrl_worker).
  docker run --name "${JAX}" "${common[@]}" "${gpus[@]}" "${jax_env[@]}" \
    -e "HIP_VISIBLE_DEVICES=$(trainer_gpus)" "${JAX_IMAGE}" sleep infinity >/dev/null

  # The nodes of one cluster run the same Ray under the same Python.
  local versions='import ray, sys; print(ray.__version__, *sys.version_info[:2])' rollout jax
  rollout=$(docker exec "${ROLLOUT}" python3 -c "${versions}")
  jax=$(docker exec "${JAX}" python3 -c "${versions}")
  if [[ ${rollout} != "${jax}" ]]; then
    echo "Ray and Python differ: ${rollout} in ${ROLLOUT_IMAGE}, ${jax} in ${JAX_IMAGE}" >&2
    exit 1
  fi

  # The head through AtomRL's launcher, so that its raylet, and every rollout
  # worker, has the environment of AtomRL's own runs. The dashboard, which
  # takes jobs, listens on this host alone. The two nodes share the host's
  # ports: each has its own range of worker ports, above Ray's fixed ones.
  docker exec -e RAY_ROLE=head -e "NODE_IP=${NODE_IP}" -e "RAY_PORT=${RAY_PORT}" \
    -e "GPUS_PER_NODE=${ROLLOUT_GPUS}" -e "DATA_ROOT=${data_root:-/tmp/atomrl_run}" \
    -e "RAY_START_ARGS=--dashboard-host=127.0.0.1 --dashboard-port=$((8265 + PORT_OFFSET)) \
--ray-client-server-port=$((10001 + PORT_OFFSET)) \
--dashboard-agent-listen-port=$((52365 + PORT_OFFSET)) \
--min-worker-port=20000 --max-worker-port=24999" \
    "${ROLLOUT}" bash "${ROLLOUT_ATOMRL}/examples/GRPO/run_grpo.sh"
  docker exec "${JAX}" ray start --address="${NODE_IP}:${RAY_PORT}" --node-ip-address="${NODE_IP}" \
    --num-gpus="${TRAINER_GPUS}" --resources='{"jax_trainer": 1}' \
    --dashboard-agent-listen-port=$((53365 + PORT_OFFSET)) \
    --min-worker-port=25000 --max-worker-port=29999
  local _ status
  for _ in {1..30}; do
    if status=$(docker exec "${ROLLOUT}" ray status --address="${NODE_IP}:${RAY_PORT}" 2>/dev/null) &&
        [[ ${status} == *jax_trainer* ]]; then
      break
    fi
    sleep 2
  done
  docker exec "${ROLLOUT}" ray status --address="${NODE_IP}:${RAY_PORT}"
}

smoke() {
  local args=(--gpus "$(trainer_gpus)")
  if [[ ${CPU} == 1 ]]; then
    args+=(--cpu)
  fi
  docker exec "${ROLLOUT}" python3 /opt/jax-titan/scripts/atomrl_smoke.py "${args[@]}"
}

train() {
  : "${DATA_ROOT:?the data root of up}" "${MAXTEXT_CKPT:?the trainer MaxText checkpoint, .../0/items}"
  local mounted
  mounted=$(docker inspect -f '{{index .Config.Labels "atomrl_run.data_root"}}' "${ROLLOUT}")
  if [[ ${mounted} != "${DATA_ROOT}" ]]; then
    echo "up mounted DATA_ROOT='${mounted}'; run down, then up with DATA_ROOT=${DATA_ROOT}" >&2
    exit 1
  fi
  if [[ $(docker inspect -f '{{index .Config.Labels "atomrl_run.cpu"}}' "${ROLLOUT}") == 1 ]]; then
    echo "up ran with CPU=1, and vLLM needs GPUs; run down, then up without CPU=1" >&2
    exit 1
  fi
  local data=${DATA_ROOT}/data_cached/qwen3-8b-maxprompt1024 run
  local model=${MODEL_PATH:-${DATA_ROOT}/models/Qwen3-8B-Base}
  run=jax-titan-$(basename "${model,,}")-$(date +%Y%m%d-%H%M%S)
  # run_grpo.sh writes its log under DATA_ROOT/logs and the Hugging Face cache under
  # DATA_ROOT/hf_home, where runs as root may have left what the containers can't write.
  docker exec "${ROLLOUT}" mkdir -p "${DATA_ROOT}/logs" "${DATA_ROOT}/hf_home"
  local unwritable
  unwritable=$(docker exec "${ROLLOUT}" find "${DATA_ROOT}/logs" "${DATA_ROOT}/hf_home" \
                 ! -writable -print -quit 2>/dev/null || true)
  if [[ -n "${unwritable}" ]]; then
    echo "${unwritable} is not writable by $(id -un), as whom the containers run" >&2
    exit 1
  fi
  # The environment of the baseline's run (atomrl/examples/JaxTitan/examples.yaml).
  docker exec -e RAY_ROLE=driver -e MODE=longrun -e BACKEND=vllm -e "STEPS=${STEPS:-60}" \
    -e "CONFIG_OVERRIDE=${CONFIG}" -e "RUN_ID=${run}" -e "MAXTEXT_CKPT=${MAXTEXT_CKPT}" \
    -e "MODEL_PATH=${model}" -e "ATOMRL_SHARED_WEIGHTS=${WEIGHTS}" \
    -e "TRAIN_FILE=${data}/dapo-math-17k.filtered.parquet" \
    -e "VAL_FILE=${data}/aime-2024.filtered.parquet" \
    -e "CKPT_DIR=${DATA_ROOT}/ckpts/jax-titan/${run}" -e RESUME_OVERRIDE=false \
    -e WEIGHT_SYNC_BACKEND=shared_folder -e "WANDB_MODE=${WANDB_MODE:-disabled}" \
    -e "NCCL_DEBUG=${NCCL_DEBUG:-WARN}" \
    -e "EXTRA_OVERRIDE=cluster.ray_address=auto ${EXTRA_OVERRIDE:-}" \
    "${ROLLOUT}" bash "${ROLLOUT_ATOMRL}/examples/GRPO/run_grpo.sh"
}

down() {
  docker exec "${ROLLOUT}" rm -rf "${WEIGHTS}" >/dev/null 2>&1 || true
  docker rm -f "${ROLLOUT}" "${JAX}" >/dev/null 2>&1 || true
}

case "${1:-}" in
  up|smoke|train|down) "$1" ;;
  *) echo "usage: $0 up|smoke|train|down" >&2; exit 2 ;;
esac
