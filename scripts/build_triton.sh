#!/usr/bin/env bash
# Builds the gfx950 tutorial Triton revision whose opt-in MFMA scheduler the
# JAX-Titan intra-wave Gluon kernels require.
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
source "$REPO/scripts/env.sh"
TRITON_SRC=${TRITON_SRC:-$JAX_TITAN_ROOT/src/triton}
[[ -f $TRITON_SRC/setup.py ]] || {
  echo "$TRITON_SRC is missing; run scripts/setup_sources.sh" >&2
  exit 1
}
TRITON_EXT_ENABLED=${TRITON_EXT_ENABLED:-0} \
  python -m pip install --no-deps -e "$TRITON_SRC"
python - <<'PY'
import inspect
from triton.backends.amd.compiler import HIPBackend

if "add_mfma_schedule_pass" not in inspect.getsource(HIPBackend.make_llir):
  raise RuntimeError("the installed Triton does not contain the gfx950 MFMA scheduler")
print("Triton gfx950 MFMA scheduler ready")
PY
