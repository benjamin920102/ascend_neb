#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$(realpath "$0")")"
source ./cann_env.sh
neb_source_cann
# Reset cached discovery if CANN has changed; allow explicit overrides via env.
root=${NEB_CANN_ROOT:-$(dirname "$CANN_ENV")}
args=(-S . -B build -DCMAKE_BUILD_TYPE=Release "-DCMAKE_ASC_ARCHITECTURES=${ASC_ARCH:-dav-2201}" "-DNEB_CANN_ROOT=$root" -U NEB_ACL_INCLUDE_DIR -U NEB_ACL_LIBRARY)
if [[ -n ${NEB_ACL_INCLUDE_DIR:-} ]]; then args+=("-DNEB_ACL_INCLUDE_DIR=$NEB_ACL_INCLUDE_DIR"); fi
if [[ -n ${NEB_ACL_LIBRARY:-} ]]; then args+=("-DNEB_ACL_LIBRARY=$NEB_ACL_LIBRARY"); fi
cmake "${args[@]}" "$@"
cmake --build build --parallel "${JOBS:-8}"
# Check the dynamic loader, without starting the application or touching the NPU.
if command -v ldd >/dev/null 2>&1; then
  report=$(ldd -r build/libneb_kep1_aic_batch.so 2>&1) || { printf "%s\n" "$report" >&2; exit 1; }
  if grep -Eiq "undefined symbol|not found" <<< "$report"; then
    printf "%s\n" "$report" >&2
    echo "[Build] Unresolved CANN runtime dependency. Check SDK version and library paths." >&2
    exit 1
  fi
fi
lib=build/libneb_kep1_aic_batch.so
if [[ ! -s $lib ]]; then
  echo "Build did not produce $lib" >&2
  exit 1
fi
printf '[Build] %s\n' "$PWD/$lib"
