#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=${PYTHON:-python3}
if [[ ${1:-} == --help || ${1:-} == -h || $# == 0 ]]; then
    exec "$python" -u neb_asc.py --help
fi
source ./cann_env.sh
if [[ -s build/libneb_kep1_aic_batch.so ]]; then
    neb_source_cann
else
    bash build.sh
    neb_source_cann
fi
exec "$python" -u neb_asc.py "$@"
