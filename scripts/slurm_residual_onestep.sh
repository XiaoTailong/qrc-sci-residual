#!/usr/bin/env bash
#SBATCH --job-name=qrc-residual
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --gres=gpu:1
#SBATCH --array=0-6%7
#SBATCH --output=outputs/slurm/residual_onestep-%A_%a.out
#SBATCH --error=outputs/slurm/residual_onestep-%A_%a.err

SLURM_METHOD_NAME=residual_onestep
resolve_method_common() {
  local candidate
  if [[ -n "${QRC_SCI_DIR:-}" && -f "$QRC_SCI_DIR/scripts/slurm_method_common.sh" ]]; then
    echo "$QRC_SCI_DIR/scripts/slurm_method_common.sh"
    return 0
  fi
  if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    for candidate in \
      "$SLURM_SUBMIT_DIR/scripts/slurm_method_common.sh" \
      "$SLURM_SUBMIT_DIR/qrc_sci_residual/scripts/slurm_method_common.sh"
    do
      if [[ -f "$candidate" ]]; then
        echo "$candidate"
        return 0
      fi
    done
  fi
  for candidate in \
    "$(pwd)/scripts/slurm_method_common.sh" \
    "$(pwd)/qrc_sci_residual/scripts/slurm_method_common.sh"
  do
    if [[ -f "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

METHOD_COMMON="$(resolve_method_common)" || {
  echo "Could not locate slurm_method_common.sh. Submit from qrc_sci_residual/ or set QRC_SCI_DIR=/path/to/qrc_sci_residual." >&2
  exit 2
}
source "$METHOD_COMMON"
