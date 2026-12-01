#!/usr/bin/env bash

# The oneAPI compiler: AMReX's dependencies_dpcpp.sh (the latest release in
# Intel's apt repository, as AMReX's own SYCL CI), plus the environment for
# the CI job's later steps. Also used by PeleC and PeleLMeX through their
# PelePhysics submodule, from the AMReX in PelePhysics' Submodules/amrex.

set -eu -o pipefail

AMREX_DEPS=$(dirname "${BASH_SOURCE[0]}")/../../../Submodules/amrex/.github/workflows/dependencies
"${AMREX_DEPS}/dependencies_dpcpp.sh"

# bash sources BASH_ENV at the start of every non-interactive shell.
# setvars.sh exits non-zero on harmless conditions, hence the || true.
if [ -n "${GITHUB_ENV:-}" ]; then
  echo 'source /opt/intel/oneapi/setvars.sh > /dev/null || true' | sudo tee /opt/intel/oneapi/ci-env.sh > /dev/null
  echo "BASH_ENV=/opt/intel/oneapi/ci-env.sh" >> "${GITHUB_ENV}"
fi
