#!/usr/bin/env bash
# Creates the jax, xla, shardy, Triton, MORI and rdma-core source trees in
# ${JAX_TITAN_ROOT}/src at the tested revisions and applies the patches from
# third_party/patches, as in docs/getting_started.md section 2. Git only, so it
# runs on the login node. A tree that exists is left as it is.
#
# Source trees become detached worktrees of existing checkouts when their
# *_REPO variables name them, so no checkout of yours changes; otherwise they
# are cloned.
#
# Environment: JAX_TITAN_ROOT, JAX_REPO, XLA_REPO, TRITON_REPO,
# MORI_REPO, RDMA_CORE_REPO, and their corresponding *_REV variables.
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
WORKSPACE=$(dirname "$REPO")
JAX_TITAN_ROOT=${JAX_TITAN_ROOT:-$WORKSPACE/.jax_titan}
PATCHES=$REPO/third_party/patches
SRC=$JAX_TITAN_ROOT/src
# Tested revisions (docs/getting_started.md). XLA must be at or after dfca2c9.
JAX_REV=${JAX_REV:-6b39d495e5}
XLA_REV=${XLA_REV:-d23c30982a}
MORI_REV=${MORI_REV:-994a8c882d43bd741ac34054753274fb5994bc9f}
RDMA_CORE_REV=${RDMA_CORE_REV:-v48.0}
TRITON_REV=${TRITON_REV:-3b0c7f081a3fc8471cae4941d1c579f2348bcbca}
JAX_REPO=${JAX_REPO:-$WORKSPACE/jax}
XLA_REPO=${XLA_REPO:-$WORKSPACE/xla}
MORI_REPO=${MORI_REPO:-$WORKSPACE/mori}
RDMA_CORE_REPO=${RDMA_CORE_REPO:-$WORKSPACE/rdma-core}
TRITON_REPO=${TRITON_REPO:-$WORKSPACE/triton}
mkdir -p "$SRC" "$JAX_TITAN_ROOT/logs"

# tree NAME LOCAL_REPO URL REV: sets CREATED=true when it made the tree.
# Not called from an if condition, where set -e would not stop on a failure.
tree() {
  local name=$1 local_repo=$2 url=$3 rev=$4 dst=$SRC/$1
  CREATED=false
  if [[ -e $dst ]]; then
    echo "$name: $dst exists ($(git -C "$dst" rev-parse --short HEAD)), leaving it"
    return 0
  fi
  if git -C "$local_repo" rev-parse --git-dir >/dev/null 2>&1; then
    git -C "$local_repo" cat-file -e "$rev^{commit}" 2>/dev/null || git -C "$local_repo" fetch -q origin
    git -C "$local_repo" worktree add -q --detach "$dst" "$rev"
    echo "$name: worktree of $local_repo at $rev"
  else
    git clone -q --filter=blob:none "$url" "$dst"
    git -C "$dst" checkout -q "$rev"
    echo "$name: cloned $url at $rev"
  fi
  CREATED=true
}

# patch_tree DIR PATCH...
patch_tree() {
  local dir=$1 p
  shift
  for p in "$@"; do
    git -C "$dir" apply --check "$PATCHES/$p" || { echo "$p does not apply to $dir" >&2; exit 1; }
    git -C "$dir" apply "$PATCHES/$p"
    echo "  applied $p"
  done
}

# Initializes a customized submodule. Local development branches can supply the
# parent commit directly; a fresh clone falls back to the public base plus the
# checked-in patch when that commit has not been published upstream.
submodule_with_fallback() {
  local path=$1 base=$2
  shift 2
  local patches=("$@")
  if git -C "$REPO" submodule update --init "$path"; then
    echo "$path: checked out parent revision"
    return 0
  fi
  local applied=true
  for patch in "${patches[@]}"; do
    if ! git -C "$REPO/$path" apply --reverse --check \
      "$PATCHES/$patch" 2>/dev/null; then
      applied=false
      break
    fi
  done
  if $applied; then
    echo "$path: fallback patch already applied"
    return 0
  fi
  git -C "$REPO/$path" cat-file -e "$base^{commit}" 2>/dev/null ||
    git -C "$REPO/$path" fetch -q origin "$base"
  git -C "$REPO/$path" switch -q --detach "$base"
  for patch in "${patches[@]}"; do
    git -C "$REPO/$path" apply "$PATCHES/$patch"
  done
  echo "$path: public base $base with ${patches[*]}"
}

tree jax "$JAX_REPO" https://github.com/jax-ml/jax "$JAX_REV"
if $CREATED; then patch_tree "$SRC/jax" jaxlib-ifrt-ir-on-pjrt.patch; fi
tree xla "$XLA_REPO" https://github.com/openxla/xla "$XLA_REV"
tree mori "$MORI_REPO" https://github.com/ROCm/mori "$MORI_REV"
if $CREATED; then
  patch_tree "$SRC/mori" mori-local-rdma-headers.patch mori-gluon-cco.patch
fi
tree rdma-core "$RDMA_CORE_REPO" https://github.com/linux-rdma/rdma-core "$RDMA_CORE_REV"

# Shardy: the commit XLA pins, with the Shardy patches.
SHARDY_REV=$(sed -n 's/.*SHARDY_COMMIT = "\([0-9a-f]*\)".*/\1/p' "$SRC/xla/third_party/shardy/workspace.bzl")
[[ -n $SHARDY_REV ]] || { echo "no SHARDY_COMMIT in $SRC/xla/third_party/shardy/workspace.bzl" >&2; exit 1; }
tree shardy /nonexistent https://github.com/openxla/shardy "$SHARDY_REV"
if $CREATED; then
  patch_tree "$SRC/shardy" shardy-mpmd-oss-mlir-import.patch shardy-mpmd-parse-partitioning-options.patch
fi
tree triton "$TRITON_REPO" https://github.com/triton-lang/triton "$TRITON_REV"
if $CREATED; then
  patch_tree "$SRC/triton" triton-mfma-schedule-transposed-lds.patch \
    triton-mfma-schedule-permutation.patch \
    triton-mfma-row-major-lds.patch
fi
submodule_with_fallback third_party/gfx950-gluon-tutorials \
  32418e5af4214c8bcd5343eda02574fab5148edf gluon-native-layout-wgrad.patch
submodule_with_fallback third_party/jax-triton \
  0020412f3e69e9a6e57a56e416e4a58e38f5fc70 \
  jax-triton-extern-libs.patch jax-triton-gluon-language-stages.patch
echo "sources ready in $SRC"
