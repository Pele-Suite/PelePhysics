# PelePhysics as a CMake library, built from the same sources as the GNU make
# build: each package's Make.package lists them (its CEXE_sources lines), so
# a file added there is in both builds. PelePhysics' own CMake build
# (CMakeLists.txt) uses it; PeleC and PeleLMeX can, in place of their
# BuildPelePhysicsLib.cmake.
#
#   include(<PelePhysics>/Support/cmake/PelePhysicsLib.cmake)
#   pele_physics_lib(<target>
#     EOS <Fuego|GammaLaw|Soave-Redlich-Kwong|Manifold>
#     CHEMISTRY <mechanism>      a directory of Mechanisms (Null for none)
#     TRANSPORT <Constant|Simple|Sutherland|Manifold>
#     [LCT]                      Simple's multicomponent conductivity models
#                                (PELE_TRANSPORT_LCT, USE_LCT_TRANSPORT)
#     [MANIFOLD_DIM <n>]         Manifold EOS: the manifold's dimension (2)
#     [MANIFOLD_TYPE <Table|Network>] Manifold EOS: fixed at compile time
#                                (default: chosen at run time; SYCL: Table)
#     [SOOT_MOMENTS <3|6>]       with the soot model
#     [SPRAY_FUEL_NUM <n>]       with the spray model
#     [RADIATION]                with the radiation headers
#     [DEFINITIONS ...])         more compile definitions (e.g. MOD_REACTOR)
#
# makes the OBJECT library <target>. Its compile definitions are PUBLIC: they
# change PelePhysics' headers (EosParams.H with spray, say), so the code that
# includes them must have them too. It links AMReX::amrex and SUNDIALS
# (sundials_cvode, sundials_arkode), which must be targets already, AMReX
# added with add_subdirectory. When AMReX is built without SUNDIALS, its
# SUNDIALS interface (from AMReX_SOURCE_DIR) is compiled in here, and the
# code sets up the SUNDIALS context (amrex::sundials::Initialize). The
# dimension (AMReX built for one) and the GPU backend are AMReX's. A source a
# Make.package lists that is the code's own (Spray's
# SprayParticlesInitInsert.cpp) is left out.

# The sources Make.package files list that each code provides itself. TODO:
# list them in the codes' Make.package files instead, and drop them here.
set(PELE_PHYSICS_CODE_SOURCES SprayParticlesInitInsert.cpp)

# The sources a Make.package lists (CEXE_sources), as paths in its directory,
# but for the code's own (PELE_PHYSICS_CODE_SOURCES).
function(_pele_make_package out dir)
  set(mp ${dir}/Make.package)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${mp})
  file(STRINGS ${mp} lines REGEX "^[ \t]*CEXE_sources[ \t]*\\+?=")
  set(srcs "")
  foreach(line IN LISTS lines)
    string(REGEX REPLACE "^[ \t]*CEXE_sources[ \t]*\\+?=[ \t]*" "" line "${line}")
    string(REGEX REPLACE "[ \t]+" ";" files "${line}")
    foreach(f IN LISTS files)
      if(NOT f)
        continue()
      elseif(EXISTS ${dir}/${f})
        list(APPEND srcs ${dir}/${f})
      elseif(NOT f IN_LIST PELE_PHYSICS_CODE_SOURCES)
        message(FATAL_ERROR "${mp} lists ${f}, which is not there")
      endif()
    endforeach()
  endforeach()
  set(${out} ${srcs} PARENT_SCOPE)
endfunction()

function(pele_physics_lib target)
  set(flags LCT RADIATION)
  set(one EOS CHEMISTRY TRANSPORT MANIFOLD_DIM MANIFOLD_TYPE SOOT_MOMENTS SPRAY_FUEL_NUM)
  set(multi DEFINITIONS)
  cmake_parse_arguments(P "${flags}" "${one}" "${multi}" ${ARGN})
  if(P_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "pele_physics_lib(${target}): unknown arguments ${P_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT P_EOS OR NOT P_CHEMISTRY OR NOT P_TRANSPORT)
    message(FATAL_ERROR "pele_physics_lib(${target}): EOS, CHEMISTRY and TRANSPORT are required")
  endif()

  get_filename_component(pp ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../.. ABSOLUTE)
  set(src ${pp}/Source)
  set(mech ${pp}/Mechanisms/${P_CHEMISTRY})
  if(NOT EXISTS ${mech}/mechanism.cpp)
    message(FATAL_ERROR "pele_physics_lib(${target}): no mechanism ${mech}/mechanism.cpp")
  endif()
  if(P_EOS STREQUAL "GammaLaw" AND NOT P_CHEMISTRY STREQUAL "Null")
    message(FATAL_ERROR "pele_physics_lib(${target}): EOS GammaLaw needs CHEMISTRY Null")
  endif()

  # As Make.PelePhysics: the utilities, the reactors, transport, the
  # mechanism, and the models asked for.
  set(packages Reactions Transport)
  foreach(u Diagnostics Filter PMF PltFileManager TurbInflow BlackBoxFunction Utilities MeshMap)
    list(APPEND packages Utility/${u})
  endforeach()
  if(AMReX_SPACEDIM EQUAL 3)
    # It asserts AMREX_SPACEDIM == 3.
    list(APPEND packages Utility/TurbForcing)
  endif()
  set(defs ${P_DEFINITIONS})

  if(P_EOS STREQUAL "Fuego")
    list(APPEND defs USE_FUEGO_EOS)
  elseif(P_EOS STREQUAL "GammaLaw")
    list(APPEND defs USE_GAMMALAW_EOS)
  elseif(P_EOS STREQUAL "Soave-Redlich-Kwong")
    list(APPEND defs USE_SRK_EOS)
  elseif(P_EOS STREQUAL "Manifold")
    if(NOT P_MANIFOLD_DIM)
      set(P_MANIFOLD_DIM 2)
    endif()
    if(AMReX_GPU_BACKEND STREQUAL "SYCL")
      # Table only: the run-time choice needs virtual functions.
      set(P_MANIFOLD_TYPE Table)
    endif()
    if(NOT P_MANIFOLD_TYPE)
      set(type 0)
    elseif(P_MANIFOLD_TYPE STREQUAL "Table")
      set(type 1)
    elseif(P_MANIFOLD_TYPE STREQUAL "Network")
      set(type 2)
    else()
      message(FATAL_ERROR "pele_physics_lib(${target}): MANIFOLD_TYPE is Table or Network")
    endif()
    list(APPEND defs USE_MANIFOLD_EOS MANIFOLD_DIM=${P_MANIFOLD_DIM} MANIFOLD_EOS_TYPE=${type})
  else()
    message(FATAL_ERROR "pele_physics_lib(${target}): EOS is Fuego, GammaLaw, Soave-Redlich-Kwong or Manifold")
  endif()

  if(P_TRANSPORT MATCHES "^(Constant|Simple|Sutherland|Manifold)$")
    string(TOUPPER ${P_TRANSPORT} t)
    list(APPEND defs USE_${t}_TRANSPORT)
  else()
    message(FATAL_ERROR "pele_physics_lib(${target}): TRANSPORT is Constant, Simple, Sutherland or Manifold")
  endif()
  if(P_LCT)
    list(APPEND defs PELE_TRANSPORT_LCT)
  endif()

  if(P_SOOT_MOMENTS)
    if(NOT P_SOOT_MOMENTS MATCHES "^(3|6)$")
      message(FATAL_ERROR "pele_physics_lib(${target}): SOOT_MOMENTS is 3 or 6")
    endif()
    list(APPEND packages Soot)
    list(APPEND defs PELE_USE_SOOT NUM_SOOT_MOMENTS=${P_SOOT_MOMENTS})
  endif()
  if(P_SPRAY_FUEL_NUM)
    if(NOT P_SPRAY_FUEL_NUM GREATER 0)
      message(FATAL_ERROR "pele_physics_lib(${target}): SPRAY_FUEL_NUM must be greater than 0")
    endif()
    list(APPEND packages Spray Spray/Distribution Spray/BreakupSplash)
    list(APPEND defs PELE_USE_SPRAY SPRAY_FUEL_NUM=${P_SPRAY_FUEL_NUM})
  endif()
  if(P_RADIATION)
    list(APPEND packages Radiation)
    list(APPEND defs PELE_USE_RADIATION)
  endif()

  add_library(${target} OBJECT)
  set(dirs ${src} ${src}/Eos ${pp}/Mechanisms)
  foreach(p IN LISTS packages)
    _pele_make_package(s ${src}/${p})
    target_sources(${target} PRIVATE ${s})
    list(APPEND dirs ${src}/${p})
  endforeach()
  target_sources(${target} PRIVATE ${mech}/mechanism.cpp)
  target_include_directories(${target} PUBLIC ${dirs})
  # SYSTEM: the generated mechanisms are not held to the warning flags.
  target_include_directories(${target} SYSTEM PUBLIC ${mech})
  target_compile_definitions(${target} PUBLIC ${defs})

  # AMReX's SUNDIALS interface, which the reactors use, unless AMReX has it.
  if(NOT AMReX_SUNDIALS)
    set(amrex_sundials ${AMReX_SOURCE_DIR}/Src/Extern/SUNDIALS)
    if(NOT EXISTS ${amrex_sundials}/AMReX_Sundials_Core.cpp)
      message(FATAL_ERROR "pele_physics_lib(${target}): AMReX's sources not found (AMReX_SOURCE_DIR)")
    endif()
    target_sources(${target} PRIVATE
      ${amrex_sundials}/AMReX_Sundials_Core.cpp
      ${amrex_sundials}/AMReX_NVector_MultiFab.cpp
      ${amrex_sundials}/AMReX_SUNMemory.cpp)
    target_include_directories(${target} SYSTEM PUBLIC ${amrex_sundials})
  endif()

  target_link_libraries(${target} PUBLIC sundials_arkode sundials_cvode AMReX::amrex)
  if(AMReX_GPU_BACKEND STREQUAL "CUDA")
    target_link_libraries(${target} PUBLIC sundials_nveccuda sundials_sunlinsolcusolversp
                                           sundials_sunmatrixcusparse)
    setup_target_for_cuda_compilation(${target})
    # The mechanisms' constants in the instructions, not in the optimizer's
    # constant bank, which the large mechanisms' kernels overflow (nvlink:
    # "uses too much data for compiler-generated constants"); as
    # Make.PelePhysics, PeleC and PeleLMeX build
    target_compile_options(${target} PUBLIC
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--disable-optimizer-constants>")
  elseif(AMReX_GPU_BACKEND STREQUAL "HIP")
    target_link_libraries(${target} PUBLIC sundials_nvechip)
  elseif(AMReX_GPU_BACKEND STREQUAL "SYCL")
    target_link_libraries(${target} PUBLIC sundials_nvecsycl)
  endif()
endfunction()
