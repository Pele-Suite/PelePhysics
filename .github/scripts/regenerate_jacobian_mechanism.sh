#!/usr/bin/env bash
# Regenerates dodecane_lu_qss with CEPTR's symbolic Jacobian, which the
# Jacobian test checks (Poetry as in the CEPTR tests, ceptr.yml). Run from the checkout.
set -euo pipefail
MECH=${PWD}/Mechanisms/dodecane_lu_qss
cd Support/ceptr
pipx install poetry==1.4.2
poetry install
poetry run qssa -f "${MECH}/skeletal.yaml" -n "${MECH}/non_qssa_list.yaml"
poetry run convert -f "${MECH}/qssa.yaml" \
  --qss_format_input "${MECH}/qssa_input_non_optimized.toml" --qss_symbolic_jacobian
