#!/usr/bin/env bash
# Builds the jax, jaxlib, jax-rocm-plugin and jax-rocm-pjrt wheels from the trees
# of scripts/setup_sources.sh, following the "Building jax-ml/jax:main against
# openxla/xla:main" recipe on the ROCm/xla rocm-dev-infra branch. Run inside the
# TheRock container.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
JAX_TITAN_ROOT=${JAX_TITAN_ROOT:-$(dirname "${REPO}")/.jax_titan}
JAX_SRC=${JAX_SRC:-${JAX_TITAN_ROOT}/src/jax}
XLA_SRC=${XLA_SRC:-${JAX_TITAN_ROOT}/src/xla}
BAZEL_ROOT=${BAZEL_ROOT:-${JAX_TITAN_ROOT}/bazel}
AMDGPU_TARGETS=${AMDGPU_TARGETS:-gfx950}
WHEELS=${WHEELS:-jax,jaxlib,jax-rocm-plugin,jax-rocm-pjrt}
# Leave headroom on shared machines.
BAZEL_CPUS=${BAZEL_CPUS:-160}
ROCM_DISTRO_URL=${ROCM_DISTRO_URL:-https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-multiarch-10.0.0.tar.gz}
ROCM_DISTRO_HASH=${ROCM_DISTRO_HASH:-1c5e807875d26a2470ecc7323daa5b5b9009208a55c3290ac255a909cde15fc6}
# More Bazel options, space separated.
BAZEL_EXTRA=${BAZEL_EXTRA:-}
extra=()
for option in ${BAZEL_EXTRA}; do
  extra+=("--bazel_options=${option}")
done

cd "${JAX_SRC}"
mkdir -p dist

# ROCM_PATH must stay empty so Bazel uses the TheRock tarball. The wheels are
# versioned as a release with a local label, such as 0.12.2+jaxtitan: a released
# jax requires jaxlib at its own version, which JAX's default of .dev0+selfbuilt
# precedes, and the label tells the patched jaxlib from the one on PyPI.
python3 build/build.py build \
  --wheels="${WHEELS}" \
  --rocm_amdgpu_targets="${AMDGPU_TARGETS}" \
  --rocm_version=10 \
  --bazel_options=--override_module=xla="${XLA_SRC}" \
  --bazel_options=--repo_env=ML_WHEEL_TYPE=release \
  --bazel_options=--repo_env=ML_WHEEL_VERSION_SUFFIX=+jaxtitan \
  --bazel_options=--config=rocm_clang_hermetic \
  --bazel_options=--repo_env=ROCM_PATH= \
  --bazel_options=--repo_env=ROCM_DISTRO_URL="${ROCM_DISTRO_URL}" \
  --bazel_options=--repo_env=ROCM_DISTRO_HASH="${ROCM_DISTRO_HASH}" \
  --bazel_options=--repo_env=TF_ROCM_AMDGPU_TARGETS="${AMDGPU_TARGETS}" \
  --bazel_options=--local_resources=cpu="${BAZEL_CPUS}" \
  "${extra[@]}" \
  --bazel_startup_options="--bazelrc=build/rocm/rocm.bazelrc" \
  --bazel_startup_options="--output_user_root=${BAZEL_ROOT}"

ls -l dist/
