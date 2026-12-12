#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
case "$1" in
  pi05)
    env_dir=.venv-pi05
    cfg=libero_spatial_fpo_openpi_pi05
    if [[ ! -d "$PI05_LIBERO_PATH" ]]; then
      echo "Set PI05_LIBERO_PATH to your RLinf-Pi05-LIBERO-SFT checkpoint directory." >&2
      exit 1
    fi
    export PI05_LIBERO_PATH="$(cd "$PI05_LIBERO_PATH" && pwd)"
    ;;
  pickcube)
    env_dir=.venv-local
    cfg=maniskill_fpo_mlp
    ;;
  *) echo "Usage: bash fpo/train.sh pickcube|pi05 [Hydra overrides...]" >&2; exit 2 ;;
esac
shift
source "$env_dir/bin/activate"
export RAY_USAGE_STATS_ENABLED=0
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
bash -o pipefail examples/embodiment/run_embodiment.sh "$cfg" "$@"
