#!/usr/bin/env bash

# The CUDA toolkit: AMReX's dependencies_nvcc_2404.sh, without MPI and
# cuFFT (no Pele GPU build uses them), plus cuSOLVER and cuBLAS (the CVODE
# GPU solvers) and the environment for the CI job's later steps. Also used by PeleC and PeleLMeX through their PelePhysics
# submodule, from the AMReX in PelePhysics' Submodules/amrex.

set -eu -o pipefail

CUDA_VERSION=12.6

source "$(dirname "${BASH_SOURCE[0]}")/amrex_deps.sh"
AMREX_DEPS=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../Submodules/amrex/.github/workflows/dependencies" && pwd)
# AMReX's scripts download keys into the current directory: not the checkout.
cd "$(mktemp -d)"
amrex_deps_without 'libopenmpi-dev|openmpi-bin|libcufft-dev-.*' \
  "${AMREX_DEPS}/dependencies_nvcc_2404.sh" "${CUDA_VERSION}"
sudo apt-get install -y --no-install-recommends \
    libcusolver-dev-${CUDA_VERSION/./-} \
    libcublas-dev-${CUDA_VERSION/./-}
sudo apt-get clean

CUDA_HOME=/usr/local/cuda-${CUDA_VERSION}
"${CUDA_HOME}/bin/nvcc" --version

# Make the toolkit available to the CI job's later steps
if [ -n "${GITHUB_ENV:-}" ]; then
  echo "CUDA_HOME=${CUDA_HOME}" >> "${GITHUB_ENV}"
  echo "LD_LIBRARY_PATH=${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" >> "${GITHUB_ENV}"
  echo "${CUDA_HOME}/bin" >> "${GITHUB_PATH}"
fi
