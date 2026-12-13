#!/usr/bin/env bash
# Installs, with pipx (on the runner images), exactly the oldest uv that
# CEPTR's [tool.uv] required-version (">=X.Y.Z") allows, so CI checks that it
# still works: if a newer uv wrote a uv.lock this uv cannot read,
# `uv sync --locked` fails, so raise required-version in the same change.
# Used by the setup-uv action and regenerate_jacobian_mechanism.sh.
#
#   install_uv.sh <python>   install with that Python; print uv's path
set -euo pipefail
python=$1
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${here}/retry.sh"
required=$("${python}" -c "import sys, tomllib; print(tomllib.load(open(sys.argv[1], 'rb'))['tool']['uv']['required-version'])" \
  "${here}/../../Support/ceptr/pyproject.toml")
if [[ ! "${required}" =~ ^\>=[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "install_uv: expected [tool.uv] required-version = \">=X.Y.Z\", got \"${required}\"" >&2
  exit 1
fi
want=${required#>=}
# --force: replace a uv that pipx already has, of another version. Its
# output, retry's warnings included, to stderr: stdout is uv's path.
retry 3 "pipx install uv" pipx install --force --python "${python}" "uv==${want}" >&2
uv="$(pipx environment --value PIPX_BIN_DIR)/uv"
got=$("${uv}" --version | cut -d' ' -f2)
if [ "${got}" != "${want}" ]; then
  echo "install_uv: installed uv ${got}, not ${want}" >&2
  exit 1
fi
echo "${uv}"
