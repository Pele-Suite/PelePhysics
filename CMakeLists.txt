# PelePhysics' own tests (Testing/Exec), built with AMReX and SUNDIALS from
# the submodules and run with ctest:
#
#   cmake -S . -B build [-DPELE_DIM=3 -DPELE_ENABLE_EB=ON ...]
#   cmake --build build --parallel
#   ctest --test-dir build --output-on-failure
#
# PeleC and PeleLMeX do not build this file: they build PelePhysics from
# their own CMake (Support/cmake/PelePhysicsLib.cmake can do it for them).
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(PelePhysics LANGUAGES C CXX)

set(PELE_DIM "2" CACHE STRING "Number of physical dimensions (2 or 3)")
set(PELE_PRECISION "DOUBLE" CACHE STRING "Floating point precision SINGLE or DOUBLE")
option(PELE_ENABLE_EB "Enable Embedded Boundary" OFF)
option(PELE_ENABLE_MPI "Enable MPI" OFF)
option(PELE_ENABLE_CUDA "Enable CUDA" OFF)
option(PELE_ENABLE_HIP "Enable HIP" OFF)
option(PELE_ENABLE_SYCL "Enable SyCL" OFF)
option(PELE_ENABLE_TINY_PROFILE "Enable tiny profiler in AMReX" OFF)
option(PELE_ENABLE_FPE_TRAP_FOR_TESTS "Enable FPE trapping in tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE INTERNAL "")

if(NOT PELE_DIM MATCHES "^(2|3)$")
  message(FATAL_ERROR "PELE_DIM is 2 or 3")
endif()
if(PELE_ENABLE_CUDA)
  # Before enable_language, which sets the compiler's default
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70)
  endif()
  enable_language(CUDA)
elseif(PELE_ENABLE_HIP)
  enable_language(HIP)
endif()

# AMReX, as PeleLMeX sets it up, with particles (spray) and linear solvers
# (radiation).
set(USE_XSDK_DEFAULTS OFF)
set(AMReX_SPACEDIM "${PELE_DIM}" CACHE STRING "Number of physical dimensions" FORCE)
set(AMReX_PRECISION "${PELE_PRECISION}" CACHE STRING "Floating point precision" FORCE)
set(AMReX_MPI ${PELE_ENABLE_MPI})
set(AMReX_OMP OFF)
set(AMReX_EB ${PELE_ENABLE_EB})
set(AMReX_PARTICLES ON)
set(AMReX_LINEAR_SOLVERS ON)
set(AMReX_LINEAR_SOLVERS_INCFLO OFF)
set(AMReX_LINEAR_SOLVERS_EM OFF)
set(AMReX_SUNDIALS OFF)
set(AMReX_FORTRAN OFF)
set(AMReX_FORTRAN_INTERFACES OFF)
set(AMReX_PLOTFILE_TOOLS OFF)
set(AMReX_TINY_PROFILE ${PELE_ENABLE_TINY_PROFILE})
set(AMReX_FPE OFF)
set(AMReX_INSTALL OFF)
if(PELE_ENABLE_CUDA)
  set(AMReX_GPU_BACKEND CUDA CACHE STRING "AMReX GPU type" FORCE)
elseif(PELE_ENABLE_HIP)
  set(AMReX_GPU_BACKEND HIP CACHE STRING "AMReX GPU type" FORCE)
elseif(PELE_ENABLE_SYCL)
  set(AMReX_GPU_BACKEND SYCL CACHE STRING "AMReX GPU type" FORCE)
else()
  set(AMReX_GPU_BACKEND NONE CACHE STRING "AMReX GPU type" FORCE)
endif()
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/Submodules/amrex/Tools/CMake)
add_subdirectory(Submodules/amrex)

# SUNDIALS, as PeleLMeX sets it up: CVODE and ARKODE. CMP0077: these
# variables set its options (BUILD_TESTING among them).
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
set(BUILD_SHARED_LIBS OFF)
set(SUNDIALS_ENABLE_CUDA ${PELE_ENABLE_CUDA})
set(SUNDIALS_ENABLE_HIP ${PELE_ENABLE_HIP})
set(SUNDIALS_ENABLE_SYCL ${PELE_ENABLE_SYCL})
if(PELE_ENABLE_CUDA)
  set(SUNDIALS_ENABLE_CUDA_EXAMPLES OFF)
  set(SUNDIALS_ENABLE_SUNMATRIX_CUSPARSE ON)
  set(SUNDIALS_ENABLE_SUNLINSOL_CUSOLVERSP ON)
endif()
add_subdirectory(Submodules/sundials)

# The third-party libraries the tests link, as one target: CI's CodeQL job
# builds them before its analysis, which then sees only PelePhysics' compiles.
add_custom_target(pele-third-party)
foreach(lib AMReX::amrex sundials_cvode sundials_arkode)
  get_target_property(target ${lib} ALIASED_TARGET)
  add_dependencies(pele-third-party ${target})
endforeach()

if(PELE_ENABLE_MPI)
  find_package(MPI REQUIRED CXX)
endif()

include(Support/cmake/PelePhysicsLib.cmake)
include(Support/testing/PeleTesting.cmake)
enable_testing()
add_subdirectory(Testing/Exec)
