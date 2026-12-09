#!/usr/bin/env bash

# ROCm on a plain ubuntu-24.04 runner: AMReX's dependencies_hip.sh, the
# script and version AMReX's own HIP CI uses, with only the ROCm packages
# the Pele builds use, plus the environment for the CI job's later steps.
# Also used by PeleC and PeleLMeX through their PelePhysics submodule, from
# the AMReX in PelePhysics' Submodules/amrex.
#
# Left out of AMReX's list: MPI, rocFFT, the tracer and profiler, and the
# rocm-dev meta-package, which brings rocBLAS, hipBLASLt, rocm-gdb, OpenCL,
# openmp-extras, hipify and the HIP samples. In its place: the compiler
# (hipcc, and rocm-llvm, which also has the flang AMReX's script checks
# for), HIP's headers and CMake package (hip-dev), and the device
# libraries. gfortran stays, as hip.mak links libgfortran. rocsparse, which
# AMReX's linear solvers use, still depends on rocBLAS and hipBLASLt (~1.6 GB
# of the ~2.7 GB download).
#
# The runner has ~90 GB free and ROCm takes ~9 GB, so AMReX's
# ubuntu_free_disk_space.sh, which took 4-14 minutes, does not run.

set -eu -o pipefail

ROCM_VERSION=7.2.4

source "$(dirname "${BASH_SOURCE[0]}")/amrex_deps.sh"
AMREX_DEPS=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../Submodules/amrex/.github/workflows/dependencies" && pwd)
# AMReX's scripts download keys into the current directory: not the checkout.
cd "$(mktemp -d)"
V=${ROCM_VERSION}
AMREX_DEPS_ADD="hipcc${V} hip-dev${V} rocm-llvm${V} rocm-device-libs${V}" \
  amrex_deps_without 'libopenmpi-dev|openmpi-bin|rocm-dev.*|rocfft-dev.*|roctracer-dev.*|rocprofiler-dev.*' \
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
