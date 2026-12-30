#!/usr/bin/env bash
# Builds the JAX-Titan, JAX, ROCm plugin and Shardy MPMD wheels into ${DIST} with their
# deploy_wheel targets. Run inside the TheRock container. Arguments are more
# Bazel options, such as --config=rocm_rbe_dev.
#
# Environment: JAX_TITAN_ROOT, DIST (default ${JAX_TITAN_ROOT}/dist), BAZEL_ROOT,
# BAZEL_CPUS.
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."
root=${JAX_TITAN_ROOT:-$(dirname "$PWD")/.jax_titan}
mkdir -p "${DIST:-$root/dist}"
# Absolute: bazel run starts in the target's runfiles.
dist=$(realpath "${DIST:-$root/dist}")
# Earlier wheels are read-only, and pip installs ${DIST}/<package>-*.whl.
rm -f "$dist"/*.whl

for target in //:deploy_jax_wheel //:deploy_jaxlib_wheel \
  @jax_module//jaxlib/tools:deploy_rocm_plugin_wheel \
  @jax_module//jaxlib/tools:deploy_rocm_pjrt_wheel \
  //:deploy_shardy_mpmd_wheel //:deploy_jax_titan_wheel; do
  # The CPU limit leaves headroom on shared machines.
  bazel --output_user_root="${BAZEL_ROOT:-$root/bazel}" run --config=rocm \
    --local_resources=cpu="${BAZEL_CPUS:-160}" "$@" "$target" -- "$dist"
done
