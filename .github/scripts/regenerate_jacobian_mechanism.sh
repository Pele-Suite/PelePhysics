#!/usr/bin/env bash
# Regenerates dodecane_lu_qss with CEPTR's symbolic Jacobian, which the
# Jacobian test checks (uv as in the CEPTR tests, ceptr.yml, with the job's
# Python). Run from the checkout.
set -euo pipefail
MECH=${PWD}/Mechanisms/dodecane_lu_qss
cd Support/ceptr
# The oldest uv that [tool.uv] required-version (>=X.Y.Z) allows
required=$(python3 -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['tool']['uv']['required-version'])")
pipx install "uv==${required#>=}"
export UV_PYTHON=python3
uv sync --locked
uv run qssa -f "${MECH}/skeletal.yaml" -n "${MECH}/non_qssa_list.yaml"
uv run convert -f "${MECH}/qssa.yaml" \
  --qss_format_input "${MECH}/qssa_input_non_optimized.toml" --qss_symbolic_jacobian
