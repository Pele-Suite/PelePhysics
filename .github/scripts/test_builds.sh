#!/usr/bin/env bash
# The GNUmake test builds that between them compile all of Source, with each
# EOS, transport model, reactor, soot, spray and radiation, and the EB and 3D
# code that PeleC and PeleLMeX use, for one configuration (2d, or 3d-eb). Not
# built: the KLU and MAGMA paths (no CI builds KLU, and MAGMA needs a GPU
# backend) and the mechanisms, left out until the CEPTR overhaul. Run from
# the PelePhysics directory:
#
#   test_builds.sh compile CONFIG
#       Compile each build, against the AMReX library of CONFIG (CI's
#       Lint-codeql, which builds that library first; see ci.yml).
#   test_builds.sh commands CONFIG DIR
#       Add each build's compile commands to DIR/compile_commands.json,
#       without compiling (pele_clang_tidy.py gnumake), for clang-tidy (CI's
#       Lint-clang-tidy). Needs the SUNDIALS of `make TPL COMP=llvm
#       DEBUG=TRUE`.
set -eo pipefail

usage() {
  echo "usage: $0 compile 2d|3d-eb, or $0 commands 2d|3d-eb DIR" >&2
  exit 1
}

MODE=$1
CONFIG=$2
case "${MODE}" in
  compile) ;;
  commands)
    [[ -n "$3" ]] || usage
    mkdir -p "$3"
    DIR=$(cd "$3" && pwd)
    TIDY=$(pwd)/Support/clang-tidy/pele_clang_tidy.py
    ;;
  *) usage ;;
esac

FLAGS=()
build() {
  local test=$1
  shift
  (
    cd "Testing/Exec/${test}"
    if [[ "${MODE}" == compile ]]; then
      # -O0 after AMReX's -O3: the optimisation costs compile time and adds
      # nothing to what CodeQL extracts
      make -j "$(nproc)" COMP=gnu USE_AMREX_LIB=TRUE XTRA_CXXFLAGS=-O0 "${FLAGS[@]}" "$@"
      make realclean
    else
      # As Support/clang-tidy/build.cmake for the CMake builds: clang, Debug
      # (the code that NDEBUG removes) and -dD (macro definitions in the hash
      # of a unit). The build trees are kept: the units include the headers
      # generated there.
      python3 "${TIDY}" gnumake --build-dir "${DIR}" COMP=llvm DEBUG=TRUE XTRA_CXXFLAGS=-dD "${FLAGS[@]}" "$@"
    fi
  )
}

case "${CONFIG}" in
  2d)
    FLAGS=(DIM=2)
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
    FLAGS=(DIM=3 USE_EB=TRUE)
    build UtilityUnitTest
    build Spray
    # Not RadCoupling: the test constructs PeleRad::Radiation without the EB
    # arguments, so PeleLMRad.H's EB code is not compiled here
    for TEST in POneMulti POneSingleEB POneMultiEB; do
      build Radiation TEST=${TEST} USE_SUNDIALS=TRUE
    done
    # Not for CodeQL (compile): Jacobian exercises the mechanism's code
    # (dodecane_lu_qss), which is not analysed, and compiling it under CodeQL
    # takes most of the job (~11 minutes, and its queries); its own main.cpp
    # is checked by clang-tidy (commands)
    if [[ "${MODE}" == commands ]]; then
      build Jacobian
    fi
    build PMFReader
    ;;
  *) usage ;;
esac
