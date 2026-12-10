#!/usr/bin/env bash
# Regenerates dodecane_lu_qss with CEPTR's symbolic Jacobian, which the
# Jacobian test checks (uv as in the CEPTR tests, ceptr.yml, with the job's
# Python, 3.13 or newer). Run from the checkout.
set -euo pipefail
MECH=${PWD}/Mechanisms/dodecane_lu_qss
cd Support/ceptr
PYTHON=$(command -v python3)
# The oldest uv that [tool.uv] required-version (>=X.Y.Z) allows, exactly
# (--force: replace a uv that pipx already has, of another version)
required=$("${PYTHON}" -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['tool']['uv']['required-version'])")
pipx install --force --python "${PYTHON}" "uv==${required#>=}"
uv="$(pipx environment --value PIPX_BIN_DIR)/uv"
version=$("${uv}" --version | cut -d' ' -f2)
if [ "${version}" != "${required#>=}" ]; then
  echo "regenerate_jacobian_mechanism: uv ${version}, not ${required#>=}" >&2
  exit 1
fi
export UV_PYTHON=${PYTHON} UV_PYTHON_DOWNLOADS=never
"${uv}" sync --locked
"${uv}" run qssa -f "${MECH}/skeletal.yaml" -n "${MECH}/non_qssa_list.yaml"
"${uv}" run convert -f "${MECH}/qssa.yaml" \
  --qss_format_input "${MECH}/qssa_input_non_optimized.toml" --qss_symbolic_jacobian
