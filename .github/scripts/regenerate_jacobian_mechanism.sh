#!/usr/bin/env bash
# Regenerates dodecane_lu_qss with CEPTR's symbolic Jacobian, which the
# Jacobian test checks (uv as in the CEPTR tests, ceptr.yml, with the job's
# Python). Run from the checkout.
set -euo pipefail
MECH=${PWD}/Mechanisms/dodecane_lu_qss
PYTHON=$(command -v python3)
uv=$(.github/scripts/install_uv.sh "${PYTHON}")
export UV_PYTHON=${PYTHON} UV_PYTHON_DOWNLOADS=never
cd Support/ceptr
# --no-dev: qssa and convert need none of the dev group (pytest, ipython, ruff)
"${uv}" sync --locked --no-dev
"${uv}" run --no-dev qssa -f "${MECH}/skeletal.yaml" -n "${MECH}/non_qssa_list.yaml"
"${uv}" run --no-dev convert -f "${MECH}/qssa.yaml" \
  --qss_format_input "${MECH}/qssa_input_non_optimized.toml" --qss_symbolic_jacobian
