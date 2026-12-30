#!/usr/bin/env bash
# Publishes the wheels of scripts/build_jax_titan.sh, in ${DIST}, as a draft
# GitHub release: jax, jaxlib, the two ROCm plugin wheels and Shardy's MPMD
# package. Run it after a new build. It writes the checksums to
# .github/ci-wheels.sha256; then publish the draft (docs/ci.md). Needs gh, logged in with write access.
#
# Environment: JAX_TITAN_ROOT, DIST (default ${JAX_TITAN_ROOT}/dist), REPOSITORY
# (default ROCm/jax-titan), TAG (default jax-wheels-<build date>-<jax commit>;
# set it to publish one build twice).
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
JAX_TITAN_ROOT=${JAX_TITAN_ROOT:-$(dirname "$REPO")/.jax_titan}
REPOSITORY=${REPOSITORY:-ROCm/jax-titan}
DIST=${DIST:-$JAX_TITAN_ROOT/dist}
# What the wheels were built from: run this from the checkout that built them.
JAX_REV=$(sed -n 's/^JAX_COMMIT = "\([0-9a-f]*\)"$/\1/p' "$REPO/MODULE.bazel")
XLA_REV=$(sed -n 's/.*strip_prefix = "xla-\([0-9a-f]*\)",$/\1/p' "$REPO/MODULE.bazel")
shardy_bzl=$(cd "$REPO" && bazel query --output=location @xla//third_party/shardy:workspace.bzl)
SHARDY_REV=$(sed -n 's/.*SHARDY_COMMIT = "\([0-9a-f]*\)".*/\1/p' "${shardy_bzl%%:*}")

jaxlib=$(ls "$DIST"/jaxlib-*.whl)
built=$(date -r "$jaxlib" +%F)
tag=${TAG:-jax-wheels-$built-${JAX_REV:0:7}}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/wheels"
cp "$DIST"/*.whl "$work/wheels/"
# This release is of JAX, not of JAX-Titan.
rm -f "$work"/wheels/jax_titan-*.whl
# The ROCm plugin wheels carry no copy of their license; the release does.
jax_license=$(cd "$REPO" && bazel query --output=location @jax_module//:LICENSE)
cp "${jax_license%%:*}" "$work/LICENSE"
(cd "$work" && sha256sum wheels/*.whl) > "$REPO/.github/ci-wheels.sha256"

cat > "$work/notes.md" <<EOF
JAX wheels that JAX-Titan builds. This is not a release of JAX-Titan.

Built on $built with \`scripts/build_jax_titan.sh\` from \`MODULE.bazel\`:

| Wheel | Built from |
|---|---|
| \`jax\`, \`jaxlib\`, \`jax_rocm10_plugin\`, \`jax_rocm10_pjrt\` | ROCm/jax \`${JAX_REV:0:10}\` with \`third_party/patches/jaxlib-*.patch\`, against ROCm/xla \`${XLA_REV:0:10}\`, which pins the Shardy below |
| \`shardy_mpmd\` | \`shardy/integrations/python/jax/mpmd\` of openxla/shardy \`${SHARDY_REV:0:10}\` |

\`jaxlib\` runs on CPU. The two \`jax_rocm10\` wheels add AMD GPUs: they contain no ROCm libraries and need ROCm 10 from TheRock.

The wheels contain code of JAX, which that patch modifies, XLA and Shardy, under the Apache License 2.0: the file \`LICENSE\` of this release.

\`\`\`
$(cat "$REPO/.github/ci-wheels.sha256")
\`\`\`
EOF

# A pre-release, so that GitHub never shows it as JAX-Titan's latest release.
gh release create "$tag" --repo "$REPOSITORY" --draft --prerelease \
  --title "JAX wheels for CI (jax ${JAX_REV:0:10}, xla ${XLA_REV:0:10}, shardy ${SHARDY_REV:0:10})" \
  --notes-file "$work/notes.md" "$work"/wheels/*.whl "$work/LICENSE"
cat "$REPO/.github/ci-wheels.sha256"
echo "Review the draft, then: gh release edit $tag --repo $REPOSITORY --draft=false"
