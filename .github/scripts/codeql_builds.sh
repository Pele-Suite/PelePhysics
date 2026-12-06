#!/usr/bin/env bash
# The builds that CI's Lint-codeql job analyses, for one AMReX library
# configuration (2d, or 3d-eb): between them they compile all of Source,
# with each EOS, transport model, reactor, soot, spray and radiation, and
# the EB and 3D code that PeleC and PeleLMeX use (but PeleLMRad.H's EB
# code, below). Run from the PelePhysics
# directory, after building that AMReX library (see ci.yml). Not built: the
# KLU and MAGMA paths (no CI builds KLU, and MAGMA needs a GPU backend) and
# the mechanisms, left out of the analysis until the CEPTR overhaul.
set -eo pipefail

build() {
  (cd "Testing/Exec/$1" && shift &&
   make -j "$(nproc)" COMP=gnu USE_AMREX_LIB=TRUE "$@" && make realclean)
}

case "$1" in
  2d)
    build UtilityUnitTest
    for TYPE in Constant Simple Sutherland; do
      build TranEval Eos_Model=Fuego Chemistry_Model=air Transport_Model=${TYPE}
    done
    build TranEval Eos_Model=Fuego Chemistry_Model=LiDryer Transport_Model=Simple USE_LCT_TRANSPORT=FALSE
    build TranEval Eos_Model=Manifold Chemistry_Model=Null Transport_Model=Manifold
    build EosEval Eos_Model=GammaLaw Chemistry_Model=Null Transport_Model=Constant
    build EosEval Eos_Model=Soave-Redlich-Kwong Chemistry_Model=LiDryer Transport_Model=Simple
    build ReactEval Eos_Model=Fuego Chemistry_Model=drm19
    build IgnitionDelay Eos_Model=Manifold Transport_Model=Manifold Manifold_Dim=1 Chemistry_Model=Null
    for NMOM in 3 6; do
      build Soot NUM_SOOT_MOMENTS=${NMOM}
    done
    build Spray
    for TEST in RadProps RadCoupling POneSingle POneSingleAF POneMultiAF; do
      build Radiation TEST=${TEST} USE_SUNDIALS=TRUE
    done
    ;;
  3d-eb)
    # 3D also compiles TurbForcing (Testing/Exec/Make.PelePhysics)
    build UtilityUnitTest DIM=3 USE_EB=TRUE
    build Spray DIM=3 USE_EB=TRUE
    # Not RadCoupling: the test constructs PeleRad::Radiation without the EB
    # arguments, so PeleLMRad.H's EB code is not compiled here
    for TEST in POneMulti POneSingleEB POneMultiEB; do
      build Radiation DIM=3 USE_EB=TRUE TEST=${TEST} USE_SUNDIALS=TRUE
    done
    build Jacobian USE_EB=TRUE
    build PMFReader USE_EB=TRUE
    ;;
  *)
    echo "usage: $0 2d|3d-eb" >&2
    exit 1
    ;;
esac
