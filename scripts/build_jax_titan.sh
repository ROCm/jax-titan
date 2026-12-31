#!/usr/bin/env bash
# Builds the JAX-Titan, JAX, ROCm plugin and Shardy MPMD wheels into ${DIST} with their
# deploy_wheel targets, and the three packages that have no wheel beside them:
# MaxDiffusion's patched tree as maxdiffusion.tar.gz, and the sources of Tunix and
# AtomRL as tunix.tar.gz and atomrl.tar.gz, so that ${DIST} holds everything a pip environment needs. Run
# inside the TheRock container. Arguments are more Bazel options, such as
# --config=rocm_rbe_dev.
#
# Environment: JAX_TITAN_ROOT, DIST (default ${JAX_TITAN_ROOT}/dist), BAZEL_CPUS
# (the CPUs that local actions may use; default all).
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."
root=${JAX_TITAN_ROOT:-$(dirname "$PWD")/.jax_titan}
mkdir -p "${DIST:-$root/dist}"
# Absolute: bazel run starts in the target's runfiles.
dist=$(realpath "${DIST:-$root/dist}")
# Beside the earlier outputs, which stay until every target has built.
staging=$(mktemp -d "$dist/.build.XXXXXX")
trap 'rm -rf "$staging"' EXIT

TARGETS=(
    //:deploy_jax_wheel
    //:deploy_jaxlib_wheel
    @jax_module//jaxlib/tools:deploy_rocm_plugin_wheel
    @jax_module//jaxlib/tools:deploy_rocm_pjrt_wheel
    //:deploy_shardy_mpmd_wheel
    //:deploy_jax_titan_wheel
    //:deploy_maxdiffusion_tar
    //:deploy_tunix_tar
    //:deploy_atomrl_tar
)

options=(--config=rocm)
if [[ -n ${BAZEL_CPUS:-} ]]; then options+=("--local_resources=cpu=$BAZEL_CPUS"); fi

for target in "${TARGETS[@]}"; do
  bazel run "${options[@]}" \
    "$@" \
    "$target" \
    -- \
    "$staging"
done

# pip installs ${DIST}/<package>-*.whl, so no other version of them may stay.
rm -f "$dist"/{jax,jaxlib,jax_rocm10_plugin,jax_rocm10_pjrt,shardy_mpmd,jax_titan}-*.whl
mv -f "$staging"/* "$dist"/
