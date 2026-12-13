#!/usr/bin/env bash
# SUNDIALS (make TPL) and one AMReX library (2D, gcc, no MPI) for
# PelePhysics' GNUmake builds, which link it (USE_AMREX_LIB=TRUE). Run from
# the checkout.
set -euo pipefail
home=${PWD}
make -C Testing/Exec/Soot TPL COMP=gnu
cd Submodules/amrex
./configure --dim=2 --comp=gnu --with-mpi=no --enable-particle=yes \
  --with-fortran=no --enable-linear-solver=yes --enable-linear-solver-incflo=no \
  --enable-linear-solver-em=no --enable-fortran-api=no --prefix=./
make -j "$(nproc)" COMP=gnu USE_CCACHE=TRUE USE_SUNDIALS=TRUE \
  SUNDIALS_HOME="$(echo "${home}"/ThirdParty/INSTALL/*/)"
make install
