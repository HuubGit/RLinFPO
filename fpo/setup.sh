#!/usr/bin/env bash
# From any working directory. Environments live outside tracked code.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "Install uv first." >&2; exit 1; }
case "${1:-}" in
  dev|pickcube)
    env_dir=.venv-check
    lock=requirements/fpo-dev.lock
    if [[ "$1" == pickcube ]]; then
      env_dir=.venv-local
      lock=requirements/fpo-pickcube.lock
    fi
    if [[ ! -x "$env_dir/bin/python" ]]; then
      uv --no-config venv --python 3.12 "$env_dir"
    fi
    uv --no-config pip install --python "$env_dir/bin/python" -r "$lock"
    uv --no-config pip install --python "$env_dir/bin/python" --no-deps --no-build-isolation -e .
    uv --no-config pip check --python "$env_dir/bin/python"
    "$env_dir/bin/python" -m pytest -q tests/unit_tests/test_fpo.py
    ;;
  pi05)
    shift
    # Use upstream OpenPI transformer patches, simulator assets and tokenizer.
    bash requirements/install.sh --no-root --venv .venv-pi05 --python 3.11.14 --no-flash-attn embodied --model openpi --env libero "$@"
    .venv-pi05/bin/python -c 'import openpi, libero, torch; from rlinf.workers.actor.fsdp_fpo_policy_worker import EmbodiedFPOActor; print(torch.__version__)'
    ;;
  *) echo "Usage: bash fpo/setup.sh dev|pickcube|pi05" >&2; exit 2 ;;
esac
