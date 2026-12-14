#!/usr/bin/env bash
# Builds the pinned MORI CCO runtime for JAX-Titan's one-process multi-GPU
# provider. Run scripts/setup_sources.sh first.
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
source "$REPO/scripts/env.sh"

MORI_SRC=${MORI_SRC:-$JAX_TITAN_ROOT/src/mori}
RDMA_CORE_SRC=${RDMA_CORE_SRC:-$JAX_TITAN_ROOT/src/rdma-core}
INCLUDE_ROOT=${MORI_RDMA_INCLUDE:-$JAX_TITAN_ROOT/mori-rdma/include}
LIB_ROOT=${MORI_SYSDEPS_LIB:-$JAX_TITAN_ROOT/mori-rdma/lib}
[[ -f $MORI_SRC/setup.py ]] || {
  echo "$MORI_SRC is missing; run scripts/setup_sources.sh" >&2
  exit 1
}
[[ -f $RDMA_CORE_SRC/libibverbs/verbs.h ]] || {
  echo "$RDMA_CORE_SRC is missing; run scripts/setup_sources.sh" >&2
  exit 1
}

mkdir -p "$INCLUDE_ROOT/infiniband" "$INCLUDE_ROOT/rdma" "$LIB_ROOT"
for header in "$RDMA_CORE_SRC"/libibverbs/*.h; do
  ln -sfn "$header" "$INCLUDE_ROOT/infiniband/$(basename "$header")"
done
for header in "$RDMA_CORE_SRC"/providers/mlx5/*.h; do
  ln -sfn "$header" "$INCLUDE_ROOT/infiniband/$(basename "$header")"
done
for header in "$RDMA_CORE_SRC"/kernel-headers/rdma/*.h; do
  ln -sfn "$header" "$INCLUDE_ROOT/rdma/$(basename "$header")"
done
ln -sfn "$RDMA_CORE_SRC/kernel-headers/rdma/ib_user_ioctl_verbs.h" \
  "$INCLUDE_ROOT/infiniband/ib_user_ioctl_verbs.h"
ln -sfn "$RDMA_CORE_SRC/kernel-headers/rdma/mlx5_user_ioctl_verbs.h" \
  "$INCLUDE_ROOT/infiniband/mlx5_user_ioctl_verbs.h"

export MORI_IBVERBS_INCLUDE=$INCLUDE_ROOT
export CPATH="$INCLUDE_ROOT${CPATH:+:$CPATH}"
export ROCM_PATH
ROCM_PATH=$(rocm-sdk path --root)
export HIP_PATH=$ROCM_PATH
SYSDEPS=$ROCM_PATH/lib/rocm_sysdeps
ln -sfn "$SYSDEPS/lib/librocm_sysdeps_numa.so.1" "$LIB_ROOT/libnuma.so"
ln -sfn "$SYSDEPS/lib/librocm_sysdeps_drm.so.2" "$LIB_ROOT/libdrm.so"
ln -sfn "$SYSDEPS/lib/librocm_sysdeps_drm_amdgpu.so.1" "$LIB_ROOT/libdrm_amdgpu.so"
export CMAKE_INCLUDE_PATH="$SYSDEPS/include${CMAKE_INCLUDE_PATH:+:$CMAKE_INCLUDE_PATH}"
export CMAKE_LIBRARY_PATH="$LIB_ROOT${CMAKE_LIBRARY_PATH:+:$CMAKE_LIBRARY_PATH}"
export LIBRARY_PATH="$LIB_ROOT${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LDFLAGS="-L$LIB_ROOT${LDFLAGS:+ $LDFLAGS}"
export MORI_GPU_ARCHS=${MORI_GPU_ARCHS:-gfx950}
export MORI_MULTITHREAD_SUPPORT=ON
export BUILD_CCO_SDMA=ON
export BUILD_EXAMPLES=OFF
export BUILD_BENCHMARK=OFF
export BUILD_TESTS=OFF
export BUILD_UMBP=OFF
export BUILD_TORCH_SYMM=OFF
export MORI_SKIP_PRECOMPILE=1
export MORI_PYBUILD_DIR=${MORI_PYBUILD_DIR:-build-jax-titan}

python -m pip install --no-deps --force-reinstall "$MORI_SRC"
python - <<'PY'
from mori.cco import Communicator
from mori.cco.device._build_flags import BUILD_CCO_SDMA

assert BUILD_CCO_SDMA
print(f"MORI CCO ready: {Communicator.__module__}, SDMA={BUILD_CCO_SDMA}")
PY
