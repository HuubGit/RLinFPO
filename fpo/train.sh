#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
export RAY_USAGE_STATS_ENABLED=0
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

suite=
case "$1" in
  pi05)
    shift
    suite=spatial
    case "${1:-}" in
      spatial|object|goal|long|10|all) suite="$1"; shift ;;
      ""|*=*|-*) ;;
      *) echo "Unknown LIBERO suite: $1" >&2; exit 2 ;;
    esac
    if [[ "$suite" == all ]]; then
      export REPO_PATH="$PWD" EMBODIED_PATH="$PWD/examples/embodiment"
      export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
      export ROBOT_PLATFORM=LIBERO LIBERO_TYPE=standard
      source examples/embodiment/sim_env.sh
      setup_sim_env
      case " $* " in
        *" --dry-run "*|*" --help "*)
          if [[ -x .venv-pi05/bin/python ]]; then source .venv-pi05/bin/activate
          elif [[ -x .venv-check/bin/python ]]; then source .venv-check/bin/activate
          fi ;;
        *) source .venv-pi05/bin/activate ;;
      esac
      exec python3 examples/embodiment/run_fpo_suites.py "$@"
    fi
    if [[ "$suite" == long ]]; then suite=10; fi
    cfg="libero_${suite}_fpo_openpi_pi05"
    if [[ ! -d "$PI05_LIBERO_PATH" ]]; then
      echo "Set PI05_LIBERO_PATH to your RLinf-Pi05-LIBERO-SFT checkpoint directory." >&2
      exit 1
    fi
    export PI05_LIBERO_PATH="$(cd "$PI05_LIBERO_PATH" && pwd)"
    source .venv-pi05/bin/activate
    ;;
  pickcube)
    shift
    cfg=maniskill_fpo_mlp
    source .venv-local/bin/activate
    ;;
  *) echo "Usage: bash fpo/train.sh pi05 [spatial|object|goal|long|all] [overrides...] or pickcube [overrides...]" >&2; exit 2 ;;
esac
bash -o pipefail examples/embodiment/run_embodiment.sh "$cfg" "$@"
