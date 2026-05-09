#!/usr/bin/env bash
# Quick server sanity check before launching long sweeps.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/server_env.sh"

server_print_config
server_check_python_dependencies

"$PY" -m compileall "$QRC_SCI_DIR/src/qrc_sci_residual" "$QRC_SCI_DIR/scripts"

"$PY" - <<'PYCODE'
from qrc_sci_residual.config import smoke_config
from qrc_sci_residual.pipeline import run_single_experiment

cfg = smoke_config()
for method in ("baseline", "gms_rfc", "esn_10"):
    result = run_single_experiment(
        dataset="ising_nonintegrable",
        method=method,
        seed=0,
        config=cfg,
    )
    print(
        f"{method}: mean_nmse={result.test_metrics['mean_nmse']:.6g}, "
        f"n_tau={len(result.test_metrics['nmse'])}"
    )
PYCODE

echo "Server smoke check completed."
