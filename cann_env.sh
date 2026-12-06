#!/usr/bin/env bash
# Source this helper from the build or launch shell.
neb_source_cann() {
  local p
  if [[ -n ${CANN_ENV:-} ]]; then
    if [[ ! -f $CANN_ENV ]]; then
      echo "CANN_ENV does not exist: $CANN_ENV" >&2
      return 1
    fi
  else
    for p in "${ASCEND_HOME_PATH:-/nonexistent}/set_env.sh" \
      "${ASCEND_TOOLKIT_HOME:-/nonexistent}/set_env.sh" \
      "${ASCEND_HOME_PATH:-/nonexistent}/../set_env.sh" \
      "$HOME/Ascend/cann-9.0.0/set_env.sh" \
      "$HOME/Ascend/ascend-toolkit/set_env.sh" \
      /opt/atomgit/Ascend/cann-9.0.0/set_env.sh \
      /opt/atomgit/Ascend/ascend-toolkit/set_env.sh \
      /home/developer/Ascend/cann-9.0.0/set_env.sh \
      /usr/local/Ascend/cann-9.2.1/set_env.sh \
      /usr/local/Ascend/cann/set_env.sh \
      /usr/local/Ascend/cann-9.0.0/set_env.sh \
      /usr/local/Ascend/ascend-toolkit/set_env.sh \
      /usr/local/Ascend/ascend-toolkit/latest/set_env.sh; do
      if [[ -f $p ]]; then CANN_ENV=$p; break; fi
    done
  fi
  if [[ ! -f ${CANN_ENV:-} ]]; then
    echo 'Cannot find CANN set_env.sh. Set CANN_ENV to its actual absolute path.' >&2
    return 1
  fi
  CANN_ENV=$(realpath "$CANN_ENV") || return 1
  export CANN_ENV
  echo "[CANN] $CANN_ENV"
  source "$CANN_ENV"
}
