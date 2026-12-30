#!/usr/bin/env bash
# Builds the jax, jaxlib, jax-rocm-plugin and jax-rocm-pjrt wheels with this
# repository's Bazel build, so from the JAX and XLA of MODULE.bazel with its
# patches, and Shardy's MPMD package from the Shardy that XLA pins. Run inside
# the TheRock container. The wheels go to ${DIST}.
#
# Environment: JAX_TITAN_ROOT, DIST (default ${JAX_TITAN_ROOT}/dist), BAZEL_ROOT,
# BAZEL_CPUS, AMDGPU_TARGETS, WHEELS (jax,jaxlib,jax-rocm-plugin,jax-rocm-pjrt,
# shardy-mpmd), and BAZEL_EXTRA: more Bazel options, space separated, such as
# --config=rocm_rbe_dev or --override_module=xla=/path/to/xla.
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
JAX_TITAN_ROOT=${JAX_TITAN_ROOT:-$(dirname "${REPO}")/.jax_titan}
DIST=${DIST:-${JAX_TITAN_ROOT}/dist}
BAZEL_ROOT=${BAZEL_ROOT:-${JAX_TITAN_ROOT}/bazel}
AMDGPU_TARGETS=${AMDGPU_TARGETS:-gfx950}
WHEELS=${WHEELS:-jax,jaxlib,jax-rocm-plugin,jax-rocm-pjrt,shardy-mpmd}
# Leave headroom on shared machines.
BAZEL_CPUS=${BAZEL_CPUS:-160}
read -ra extra <<<"${BAZEL_EXTRA:-}"

declare -A TARGETS=(
  [jax]=@jax_module//:jax_wheel
  [jaxlib]=@jax_module//jaxlib/tools:jaxlib_wheel
  [jax-rocm-plugin]=@jax_module//jaxlib/tools:jax_rocm_plugin_wheel
  [jax-rocm-pjrt]=@jax_module//jaxlib/tools:jax_rocm_pjrt_wheel
  [shardy-mpmd]=@shardy_mpmd//:wheel
)
targets=()
for wheel in ${WHEELS//,/ }; do
  targets+=("${TARGETS[$wheel]:?unknown wheel $wheel}")
done

cd "${REPO}"
mkdir -p "${DIST}"
bazel=(bazel "--output_user_root=${BAZEL_ROOT}")
options=(--config=rocm "--repo_env=TF_ROCM_AMDGPU_TARGETS=${AMDGPU_TARGETS}" "${extra[@]}")
# The file a label names, in the repository Bazel fetched.
source_file() { "${bazel[@]}" query "${options[@]}" --output=location "$1" | sed 's/:[0-9]*:[0-9]*:.*//'; }

"${bazel[@]}" build "${options[@]}" "--local_resources=cpu=${BAZEL_CPUS}" \
  --remote_download_outputs=toplevel "${targets[@]}"
for target in "${targets[@]}"; do
  out=$("${bazel[@]}" cquery "${options[@]}" --output=files "$target" | grep '\.whl$')
  name=$(basename "$out")
  rm -f "${DIST}/${name%%-*}"-*.whl
  install -m 644 "$out" "${DIST}/"
done
install -m 644 "$(source_file @jax_module//:LICENSE)" "${DIST}/LICENSE.jax"
SHARDY_REV=$(sed -n 's/.*SHARDY_COMMIT = "\([0-9a-f]*\)".*/\1/p' \
  "$(source_file @xla//third_party/shardy:workspace.bzl)")

# What the wheels were built from, for scripts/publish_ci_wheels.sh.
cat > "${DIST}/revisions.env" <<EOF
JAX_REV=$(sed -n 's/^JAX_COMMIT = "\([0-9a-f]*\)"$/\1/p' MODULE.bazel)
XLA_REV=$(sed -n 's/.*strip_prefix = "xla-\([0-9a-f]*\)",$/\1/p' MODULE.bazel)
SHARDY_REV=${SHARDY_REV}
EOF

ls -l "${DIST}"
