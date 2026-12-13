# SUNDIALS as the Pele codes build it: CVODE and ARKODE, in PELE_PRECISION,
# with PELE_ENABLE_CUDA, PELE_ENABLE_HIP or PELE_ENABLE_SYCL, and nothing
# else (no examples, tests or example installs). Shared by PelePhysics,
# PeleC and PeleLMeX: include it before add_subdirectory of PelePhysics'
# Submodules/sundials. SUNDIALS 7.7's option names; the old ones
# (BUILD_ARKODE, EXAMPLES_ENABLE_C, ...) are deprecated. With 7.9 the
# example install must be off: it is on by default and makes a test_install
# target, as AMReX does.
#
# CMP0077: these variables set SUNDIALS' options.
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
set(SUNDIALS_PRECISION "${PELE_PRECISION}" CACHE STRING "Floating point precision" FORCE)
set(SUNDIALS_INDEX_SIZE 32)
set(SUNDIALS_ENABLE_ARKODE ON)
set(SUNDIALS_ENABLE_CVODE ON)
set(SUNDIALS_ENABLE_CVODES OFF)
set(SUNDIALS_ENABLE_IDA OFF)
set(SUNDIALS_ENABLE_IDAS OFF)
set(SUNDIALS_ENABLE_KINSOL OFF)
set(SUNDIALS_ENABLE_C_EXAMPLES OFF)
set(SUNDIALS_ENABLE_CXX_EXAMPLES OFF)
set(SUNDIALS_ENABLE_EXAMPLES_INSTALL OFF)
set(BUILD_TESTING OFF)
set(SUNDIALS_ENABLE_CUDA ${PELE_ENABLE_CUDA})
set(SUNDIALS_ENABLE_HIP ${PELE_ENABLE_HIP})
set(SUNDIALS_ENABLE_SYCL ${PELE_ENABLE_SYCL})
if(PELE_ENABLE_CUDA)
  set(SUNDIALS_ENABLE_CUDA_EXAMPLES OFF)
  set(SUNDIALS_ENABLE_SUNMATRIX_CUSPARSE ON)
  set(SUNDIALS_ENABLE_SUNLINSOL_CUSOLVERSP ON)
endif()
