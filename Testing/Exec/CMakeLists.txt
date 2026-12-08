# PelePhysics' unit tests: each test directory's executable, built against
# a PelePhysics library (pele_physics_lib) per model combination, and run on
# its inputs. A test passes when its executable exits with 0 (the
# executables check their own results), or, for IgnitionDelay, when its
# Python check passes.
#
# The target pele-covering-set builds a covering set of the executables:
# every source of PelePhysics and of the tests, and every value of each
# compile-time option (EOS, transport, LCT, manifold, soot, spray,
# radiation), at least once, rather than every combination. CI's GPU builds
# (compile only) and CodeQL build it; a new option value or test needs an
# executable in it (pele_cover).

# The executable <exe> of the test directory <dir>: the sources its
# Make.package lists, and any more given, against the library <lib>.
function(pele_test_exe exe dir lib)
  _pele_make_package(srcs ${CMAKE_CURRENT_SOURCE_DIR}/${dir})
  add_executable(${exe} ${srcs} ${ARGN})
  set_target_properties(${exe} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${dir} PELE_TEST_DIR ${dir})
  # The test's headers, and TestCheck.H
  target_include_directories(${exe} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/${dir}
                                            ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${exe} PRIVATE ${lib})
  if(PELE_ENABLE_CUDA)
    setup_target_for_cuda_compilation(${exe})
  endif()
endfunction()

# The test <name>: <exe> on <input> of its test directory, then run-time
# options, in <dir>/runs/<name>: a directory of its own (tests of one
# executable can run at once), three levels below this one, as the inputs
# are below PelePhysics, so that their ../../../Support/... paths reach
# Support (linked here).
function(pele_test_run name exe input)
  get_target_property(dir ${exe} PELE_TEST_DIR)
  set(run ${CMAKE_CURRENT_BINARY_DIR}/${dir}/runs/${name})
  file(MAKE_DIRECTORY ${run})
  pele_add_test(NAME ${name} COMMAND $<TARGET_FILE:${exe}>
                INPUT ${CMAKE_CURRENT_SOURCE_DIR}/${dir}/${input} ARGS ${ARGN}
                WORKING_DIRECTORY ${run} LABELS unit)
endfunction()
# IgnitionDelay's scripts
find_package(Python3 COMPONENTS Interpreter REQUIRED)

# The IgnitionDelay test <name>: exec_ignDelay.sh's estimate and refinement
# with <exe> on inputs/inputs.0d_<case>, then check_ignDelay.py with the
# expected delay and tolerance given (default: its own). Skipped (exit code
# 77) without numpy, but in CI.
function(pele_ignition_test name exe case)
  get_target_property(dir ${exe} PELE_TEST_DIR)
  set(run ${CMAKE_CURRENT_BINARY_DIR}/${dir}/runs/${name})
  file(MAKE_DIRECTORY ${run})
  set(src ${CMAKE_CURRENT_SOURCE_DIR}/${dir})
  _pele_fpe_options(fpe)
  _pele_sh(options ${fpe})
  _pele_sh(check ${ARGN})
  set(py ${Python3_EXECUTABLE})
  set(cmd "if ! ${py} -c 'import numpy' 2>/dev/null; then echo '${name}: no numpy'; [ -n \"$CI\" ] && exit 1; exit 77; fi && set -o pipefail && (PYTHON=${py} bash ${src}/exec_ignDelay.sh ${case} $<TARGET_FILE:${exe}> ${options} && ${py} ${src}/check_ignDelay.py ${check}) 2>&1 | tee ${name}.log")
  _pele_register(${name} "${cmd}" ${run} 1 unit ${run}/${name}.log 7200 "" FALSE FALSE)
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()
_pele_link(${CMAKE_CURRENT_SOURCE_DIR}/../../Support ${CMAKE_CURRENT_BINARY_DIR}/Support)

# Adds executables to pele-covering-set (made at the end, with Radiation's).
function(pele_cover)
  set_property(GLOBAL APPEND PROPERTY PELE_COVERING_SET ${ARGN})
endfunction()

# UtilityUnitTest (with TurbForcing in 3D)
pele_physics_lib(pp_gammalaw EOS GammaLaw CHEMISTRY Null TRANSPORT Constant
                 DEFINITIONS MOD_REACTOR)
pele_test_exe(UtilityUnitTest UtilityUnitTest pp_gammalaw)
pele_test_run(UtilityUnitTest UtilityUnitTest input)
pele_cover(UtilityUnitTest)

if(PELE_DIM EQUAL 2)
  # TranEval: each transport model, with the LCT conductivity models compiled
  # in (TranEval's GNUmakefile), and Simple with LiDryer, with and without
  # them.
  foreach(t Constant Simple Sutherland)
    pele_physics_lib(pp_tran_${t} EOS Fuego CHEMISTRY air TRANSPORT ${t}
                     LCT DEFINITIONS MOD_REACTOR)
    pele_test_exe(TranEval-${t} TranEval pp_tran_${t})
    pele_test_run(TranEval.${t} TranEval-${t} inputs.2d_${t})
  endforeach()
  pele_physics_lib(pp_tran_LiDryer EOS Fuego CHEMISTRY LiDryer TRANSPORT Simple
                   LCT DEFINITIONS MOD_REACTOR)
  pele_test_exe(TranEval-LiDryer TranEval pp_tran_LiDryer)
  # Also ReactEval's LiDryer build: ReactEval has no LCT.
  pele_physics_lib(pp_LiDryer_Simple EOS Fuego CHEMISTRY LiDryer TRANSPORT Simple
                   DEFINITIONS MOD_REACTOR)
  pele_test_exe(TranEval-LiDryer-noLCT TranEval pp_LiDryer_Simple)
  pele_test_run(TranEval.LiDryer-noLCT TranEval-LiDryer-noLCT inputs.2d_Simple)
  pele_test_run(TranEval.LiDryer-noLCT.Matrix TranEval-LiDryer-noLCT inputs.2d_Simple_Matrix)
  # Constant transport is in pp_gammalaw's, and Simple's in the LiDryer ones
  pele_cover(TranEval-Sutherland TranEval-LiDryer TranEval-LiDryer-noLCT)
  # Simple's matrix diffusion and LCT conductivity, with air and LiDryer
  foreach(x Simple LiDryer)
    set(n TranEval.${x})
    set(exe TranEval-${x})
    pele_test_run(${n}.Matrix ${exe} inputs.2d_Simple_Matrix)
    pele_test_run(${n}.Matrix_niter1 ${exe} inputs.2d_Simple_Matrix
                  transport.matrix_diffusion_niter=1)
    pele_test_run(${n}.Matrix_niter30 ${exe} inputs.2d_Simple_Matrix
                  transport.matrix_diffusion_niter=30 tran_eval.matrix_ref_tol=1.e-6)
    foreach(lct lct1 lct3)
      pele_test_run(${n}.LCT_${lct} ${exe} inputs.2d_Simple_LCT
                    transport.conductivity_model=${lct})
      pele_test_run(${n}.LCT_${lct}_niter30 ${exe} inputs.2d_Simple_LCT
                    transport.conductivity_model=${lct} transport.conductivity_niter=30
                    tran_eval.lct_ref_tol=1.e-6)
    endforeach()
  endforeach()

  # EosEval: each EOS
  pele_physics_lib(pp_eos_Fuego EOS Fuego CHEMISTRY LiDryer TRANSPORT Constant
                   DEFINITIONS MOD_REACTOR)
  pele_physics_lib(pp_eos_SRK EOS Soave-Redlich-Kwong CHEMISTRY LiDryer TRANSPORT Simple
                   DEFINITIONS MOD_REACTOR)
  pele_test_exe(EosEval-Fuego EosEval pp_eos_Fuego)
  pele_test_exe(EosEval-SRK EosEval pp_eos_SRK)
  pele_test_exe(EosEval-GammaLaw EosEval pp_gammalaw)
  foreach(eos Fuego SRK GammaLaw)
    pele_test_run(EosEval.${eos} EosEval-${eos} inputs.2d)
  endforeach()
  pele_cover(EosEval-SRK EosEval-GammaLaw)

  # Manifold EOS and transport: not built with SYCL (as in CI)
  if(NOT PELE_ENABLE_SYCL)
    pele_physics_lib(pp_tran_Manifold EOS Manifold CHEMISTRY Null TRANSPORT Manifold
                     LCT DEFINITIONS MOD_REACTOR)
    pele_test_exe(TranEval-Manifold TranEval pp_tran_Manifold)
    pele_test_run(TranEval.Manifold TranEval-Manifold inputs.2d_Manifold)
    pele_test_run(TranEval.Manifold.Network TranEval-Manifold inputs.2d_Network)
    pele_physics_lib(pp_eos_Manifold EOS Manifold CHEMISTRY Null TRANSPORT Constant
                     DEFINITIONS MOD_REACTOR)
    pele_test_exe(EosEval-Manifold EosEval pp_eos_Manifold)
    pele_test_run(EosEval.Manifold.Table EosEval-Manifold inputs.2d.table2d)
    pele_test_run(EosEval.Manifold.Network EosEval-Manifold inputs.2d.network)
    pele_cover(TranEval-Manifold)
  endif()

  # ReactEval: each reactor, on both data layouts, with drm19 and LiDryer
  pele_physics_lib(pp_drm19_Simple EOS Fuego CHEMISTRY drm19 TRANSPORT Simple
                   DEFINITIONS MOD_REACTOR)
  foreach(mech drm19 LiDryer)
    pele_test_exe(ReactEval-${mech} ReactEval pp_${mech}_Simple)
    set(extra "")
    if(mech STREQUAL "LiDryer")
      set(extra fuel_name=H2)
    endif()
    foreach(reactor Cvode Arkode RK64)
      foreach(layout Array4 1dArray)
        pele_test_run(ReactEval.${mech}.${reactor}.${layout} ReactEval-${mech}
                      inputs.3d_${layout} ${extra} ode.dt=1.e-05 ode.ndt=100
                      chem_integrator=Reactor${reactor})
      endforeach()
    endforeach()
  endforeach()
  pele_cover(ReactEval-LiDryer)

  # IgnitionDelay: a 0D reactor's ignition delay, estimated, refined and
  # checked by its Python scripts (with numpy), for dodecane_lu and a 1D
  # manifold (not with SYCL, as above)
  pele_physics_lib(pp_ign_dodecane EOS Fuego CHEMISTRY dodecane_lu TRANSPORT Simple
                   DEFINITIONS MOD_REACTOR)
  pele_test_exe(IgnitionDelay-dodecane IgnitionDelay pp_ign_dodecane)
  pele_ignition_test(IgnitionDelay.dodecane IgnitionDelay-dodecane firstpass)
  if(NOT PELE_ENABLE_SYCL)
    pele_physics_lib(pp_ign_manifold EOS Manifold CHEMISTRY Null TRANSPORT Manifold
                     MANIFOLD_DIM 1 DEFINITIONS MOD_REACTOR)
    pele_test_exe(IgnitionDelay-Manifold IgnitionDelay pp_ign_manifold)
    pele_ignition_test(IgnitionDelay.Manifold IgnitionDelay-Manifold manifold 0.0766 10)
    pele_cover(IgnitionDelay-Manifold)
  endif()

  # Soot: both moment counts
  foreach(nmom 3 6)
    pele_physics_lib(pp_soot${nmom} EOS Fuego CHEMISTRY SootReaction TRANSPORT Constant
                     SOOT_MOMENTS ${nmom})
    pele_test_exe(Soot-${nmom} Soot pp_soot${nmom})
    pele_test_run(Soot.${nmom} Soot-${nmom} inputs)
    pele_cover(Soot-${nmom})
  endforeach()
endif()

if(PELE_DIM EQUAL 3)
  pele_physics_lib(pp_pmf EOS Fuego CHEMISTRY drm19 TRANSPORT Simple)
  pele_test_exe(PMFReader PMFReader pp_pmf)
  pele_test_run(PMFReader PMFReader inputs.3d
                pmf.datafile=${CMAKE_CURRENT_SOURCE_DIR}/PMFReader/drm19_pmf.dat)
  pele_cover(PMFReader)
endif()

# Jacobian: the analytical Jacobian of dodecane_lu_qss against finite
# differences. Its main needs only the mechanism, so it is built from the
# two, on the host (a check of what CEPTR generates; CI regenerates the
# mechanism first, with --qss_symbolic_jacobian). Not in pele-covering-set:
# its mechanism is one of the largest, and CodeQL leaves the mechanisms out.
if(AMReX_GPU_BACKEND STREQUAL "NONE")
  set(mech ${CMAKE_CURRENT_SOURCE_DIR}/../../Mechanisms/dodecane_lu_qss)
  add_executable(Jacobian Jacobian/main.cpp ${mech}/mechanism.cpp)
  set_target_properties(Jacobian PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/Jacobian)
  target_include_directories(Jacobian SYSTEM PRIVATE ${mech})
  target_link_libraries(Jacobian PRIVATE AMReX::amrex)
  pele_add_test(NAME Jacobian COMMAND $<TARGET_FILE:Jacobian>
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/Jacobian LABELS unit)
endif()

# Spray: the test's own SprayParticlesInitInsert.cpp, which Spray's
# Make.package names and each code provides
pele_physics_lib(pp_spray EOS Fuego CHEMISTRY heptane_3sp TRANSPORT Simple SPRAY_FUEL_NUM 1)
pele_test_exe(Spray Spray pp_spray ${CMAKE_CURRENT_SOURCE_DIR}/Spray/SprayParticlesInitInsert.cpp)
pele_cover(Spray)
# Run in 2D without EB only, built in every build: its inputs are 2D, and
# with EB SprayParticleContainer needs an EB factory (updateParticles), which
# the test's MultiFabs do not have
if(PELE_DIM EQUAL 2 AND NOT PELE_ENABLE_EB)
  pele_test_run(Spray Spray inputs)
endif()

add_subdirectory(Radiation)

# The covering set (see the top), with Radiation's tests
get_property(covering GLOBAL PROPERTY PELE_COVERING_SET)
add_custom_target(pele-covering-set)
add_dependencies(pele-covering-set ${covering})
