#!/usr/bin/env bash

# ROCm on a plain ubuntu-24.04 runner: AMReX's dependencies_hip.sh, the
# script and version AMReX's own HIP CI uses, without MPI, rocFFT and the
# tracer and profiler (no Pele GPU build uses them; gfortran stays, as
# hip.mak links libgfortran), plus the environment for the CI job's later
# steps. Also used by PeleC and PeleLMeX through their
# PelePhysics submodule, from the AMReX in PelePhysics' Submodules/amrex.
#
# On ROCm 7, rocsparse depends on rocblas, which depends on hipblaslt (a
# ~1.5 GB download, ~4.8 GB installed): the install takes a few minutes and
# about 10 GB of disk, so AMReX's ubuntu_free_disk_space.sh runs first.

set -eu -o pipefail

ROCM_VERSION=7.2.4

source "$(dirname "${BASH_SOURCE[0]}")/amrex_deps.sh"
AMREX_DEPS=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../Submodules/amrex/.github/workflows/dependencies" && pwd)
# AMReX's scripts download keys into the current directory: not the checkout.
cd "$(mktemp -d)"
"${AMREX_DEPS}/ubuntu_free_disk_space.sh"
amrex_deps_without 'libopenmpi-dev|openmpi-bin|rocfft-dev.*|roctracer-dev.*|rocprofiler-dev.*' \
  "${AMREX_DEPS}/dependencies_hip.sh" "${ROCM_VERSION}"
sudo apt-get clean

# AMReX's script puts ROCm on PATH in /etc/profile.d/rocm.sh. Add ROCM_PATH
# (the MAGMA HIP build reads it) there, and both for the CI job's later
# steps (each GITHUB_PATH entry is prepended, so llvm/bin goes last to come
# first, as in rocm.sh).
echo 'export ROCM_PATH=/opt/rocm' | sudo tee -a /etc/profile.d/rocm.sh > /dev/null
if [ -n "${GITHUB_ENV:-}" ]; then
  echo "ROCM_PATH=/opt/rocm" >> "${GITHUB_ENV}"
  printf '%s\n' /opt/rocm/bin /opt/rocm/llvm/bin >> "${GITHUB_PATH}"
fi
