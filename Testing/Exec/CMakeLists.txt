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
# executable in it (pele_cover). A test's mechanism-specific code (#ifdef
# <species>_ID) is covered only for the mechanisms in the set; left out:
# IgnitionDelay's Fuego build (dodecane_lu, a large mechanism), and with SYCL
# all of IgnitionDelay (Manifold only), and Jacobian.

# Support, which the inputs' ../../../Support/... paths reach from the run
# directories (_pele_run_dir); and Python, for IgnitionDelay's scripts
_pele_link(${CMAKE_CURRENT_SOURCE_DIR}/../../Support ${CMAKE_CURRENT_BINARY_DIR}/Support)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

# The areas of PelePhysics an executable of the test directory <dir> checks,
# in <out>: Source's directories (and manifold, for the Manifold models), the
# labels of its tests, by which CI's summary groups them (ctest -L <area>
# runs one).
function(_pele_test_areas out exe dir)
  set(areas_UtilityUnitTest utility)
  set(areas_PMFReader utility)
  set(areas_TurbInflow utility)
  set(areas_TranEval transport)
  set(areas_EosEval eos)
  set(areas_ReactEval reactions)
  set(areas_IgnitionDelay reactions)
  set(areas_Soot soot)
  set(areas_Spray spray)
  if(NOT DEFINED areas_${dir})
    message(FATAL_ERROR "_pele_test_areas: no areas for the test directory ${dir}")
  endif()
  set(areas ${areas_${dir}})
  if(exe MATCHES "Manifold")
    list(APPEND areas manifold)
  endif()
  set(${out} ${areas} PARENT_SCOPE)
endfunction()

# The executable <exe> of the test directory <dir>: the sources its
# Make.package lists, and any more given, against the library <lib>.
function(pele_test_exe exe dir lib)
  _pele_make_package(srcs ${CMAKE_CURRENT_SOURCE_DIR}/${dir})
  add_executable(${exe} ${srcs} ${ARGN})
  _pele_test_areas(areas ${exe} ${dir})
  set_target_properties(${exe} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${dir} PELE_TEST_DIR ${dir}
    PELE_TEST_AREAS "${areas}")
  # The test's headers, and TestCheck.H
  target_include_directories(${exe} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/${dir}
                                            ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${exe} PRIVATE ${lib})
  if(PELE_ENABLE_CUDA)
    setup_target_for_cuda_compilation(${exe})
  endif()
endfunction()

# The run directory of the test <name> of <exe>, in <out>: <dir>/runs/<name>,
# a directory of its own (tests of one executable can run at once), three
# levels below this one, as the inputs are below PelePhysics.
function(_pele_run_dir out exe name)
  get_target_property(dir ${exe} PELE_TEST_DIR)
  set(run ${CMAKE_CURRENT_BINARY_DIR}/${dir}/runs/${name})
  file(MAKE_DIRECTORY ${run})
  set(${out} ${run} PARENT_SCOPE)
endfunction()

# The test <name>: <exe> on <input> of its test directory, then run-time
# options; RANKS <n> runs it on n MPI ranks (default PELE_NP).
function(pele_test_run name exe input)
  cmake_parse_arguments(R "" "RANKS" "" ${ARGN})
  _pele_run_dir(run ${exe} ${name})
  get_target_property(dir ${exe} PELE_TEST_DIR)
  get_target_property(areas ${exe} PELE_TEST_AREAS)
  pele_add_test(NAME ${name} COMMAND $<TARGET_FILE:${exe}>
                INPUT ${CMAKE_CURRENT_SOURCE_DIR}/${dir}/${input} ARGS ${R_UNPARSED_ARGUMENTS}
                RANKS "${R_RANKS}" WORKING_DIRECTORY ${run} LABELS unit ${areas})
endfunction()

# The IgnitionDelay test <name>: exec_ignDelay.sh with <exe> on
# inputs/inputs.0d_<case>, its delay checked against <expected> within
# <factor> times its uncertainty (check_ignDelay.py). One rank: the script
# runs the executable. Skipped without numpy (the script's exit code 77).
function(pele_ignition_test name exe case expected factor)
  _pele_run_dir(run ${exe} ${name})
  get_target_property(areas ${exe} PELE_TEST_AREAS)
  pele_add_test(NAME ${name} COMMAND "bash ${CMAKE_CURRENT_SOURCE_DIR}/IgnitionDelay/exec_ignDelay.sh"
                ARGS --check ${expected} ${factor} ${case} $<TARGET_FILE:${exe}>
                RANKS 1 WORKING_DIRECTORY ${run} LABELS unit ${areas})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT PYTHON=${Python3_EXECUTABLE})
endfunction()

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
  # Constant transport is in pp_gammalaw's, and Simple's without LCT in
  # ReactEval-drm19's
  pele_cover(TranEval-Sutherland TranEval-LiDryer)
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
    pele_cover(TranEval-Manifold EosEval-Manifold)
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
  # drm19: ReactEval's CH4 fuel (#ifdef CH4_ID)
  pele_cover(ReactEval-drm19)
  # C3MechLite: PLOG at the runtime pressure (summed expressions, negative A,
  # three-body PLOG), in the covering set so that the GPU builds compile it,
  # and run on the CPU with its analytical Jacobian, which has the rates'
  # dependence on the concentrations through the pressure: in full
  # (denseAJ_direct) and simplified as the preconditioner.
  pele_physics_lib(pp_C3MechLite_Simple EOS Fuego CHEMISTRY C3MechLite
                   TRANSPORT Simple DEFINITIONS MOD_REACTOR)
  pele_test_exe(ReactEval-C3MechLite ReactEval pp_C3MechLite_Simple)
  pele_cover(ReactEval-C3MechLite)
  if(AMReX_GPU_BACKEND STREQUAL "NONE")
    set(c3_cvode chem_integrator=ReactorCvode ode.dt=1.e-05 ode.ndt=10)
    pele_test_run(ReactEval.C3MechLite.Cvode.precGMRES ReactEval-C3MechLite
                  inputs.3d_Array4 ${c3_cvode} cvode.solve_type=precGMRES
                  cvode.precond_type=dense_simplified_AJacobian)
    pele_test_run(ReactEval.C3MechLite.Cvode.denseAJ_direct ReactEval-C3MechLite
                  inputs.3d_Array4 ${c3_cvode} cvode.solve_type=denseAJ_direct)
  endif()
  # Alzueta2023_LMRR: LMR-R (linear-Burke) rates, ReactEval's H2 fuel, in the
  # covering set; on the CPU with the analytical Jacobian at constant volume
  # (e reactor) and at constant pressure (h reactor, consP = 1), and the
  # simplified one as the preconditioner.
  pele_physics_lib(pp_Alzueta2023_LMRR_Simple EOS Fuego CHEMISTRY
                   Alzueta2023_LMRR TRANSPORT Simple DEFINITIONS MOD_REACTOR)
  pele_test_exe(ReactEval-Alzueta2023_LMRR ReactEval
                pp_Alzueta2023_LMRR_Simple)
  pele_cover(ReactEval-Alzueta2023_LMRR)
  if(AMReX_GPU_BACKEND STREQUAL "NONE")
    set(lmrr_cvode chem_integrator=ReactorCvode ode.dt=1.e-05 ode.ndt=10
                   fuel_name=H2)
    pele_test_run(ReactEval.Alzueta2023_LMRR.Cvode.denseAJ_direct
                  ReactEval-Alzueta2023_LMRR inputs.3d_Array4 ${lmrr_cvode}
                  cvode.solve_type=denseAJ_direct)
    pele_test_run(ReactEval.Alzueta2023_LMRR.Cvode.denseAJ_direct.h
                  ReactEval-Alzueta2023_LMRR inputs.3d_Array4 ${lmrr_cvode}
                  cvode.solve_type=denseAJ_direct ode.reactor_type=2)
    pele_test_run(ReactEval.Alzueta2023_LMRR.Cvode.precGMRES
                  ReactEval-Alzueta2023_LMRR inputs.3d_Array4 ${lmrr_cvode}
                  cvode.solve_type=precGMRES
                  cvode.precond_type=dense_simplified_AJacobian)
  endif()
  # The reactors' run-time options, with drm19. Smoke tests: ReactEval checks
  # no result, so a run fails only on an abort, an FPE trap, or (in the
  # checked build) a sanitizer's or AMReX's report. 10 steps each: an option
  # takes effect on the first.
  set(re ReactEval.drm19)
  set(cvode chem_integrator=ReactorCvode ode.dt=1.e-05 ode.ndt=10)
  # CVODE's CPU-only linear solvers and preconditioner (YCOrder; the GPU
  # builds have GMRES): not KLU's (not built here), nor custom_direct and
  # custom_simplified_AJacobian (no mechanism has their sgjsolve)
  if(AMReX_GPU_BACKEND STREQUAL "NONE")
    foreach(solve fixed_point dense_direct denseAJ_direct)
      pele_test_run(${re}.Cvode.${solve} ReactEval-drm19 inputs.3d_Array4 ${cvode}
                    cvode.solve_type=${solve})
    endforeach()
    pele_test_run(${re}.Cvode.precGMRES ReactEval-drm19 inputs.3d_Array4 ${cvode}
                  cvode.solve_type=precGMRES
                  cvode.precond_type=dense_simplified_AJacobian)
  endif()
  # Enthalpy (reactor_type 2); typical values, with 48-cell batches of the
  # 128-cell boxes (on CPUs; a GPU takes a box at once), so each box's last
  # batch is padded
  pele_test_run(${re}.Cvode.Enthalpy ReactEval-drm19 inputs.3d_Array4 ${cvode}
                ode.reactor_type=2)
  pele_test_run(${re}.Cvode.TypVals ReactEval-drm19 inputs.3d_1dArray ${cvode}
                ode.ode_ncells=48 ode.use_typ_vals=1 "ode.typ_vals=1.e-7 3.e-9 1.e-8 3.e-5 7.e-8 1.e-6 1.e-7 5.e-9 1.e-9 9.e-7 6.e-6 1.e-6 1.7e-8 1.9e-8 7.4e-7 6.7e-9 3.5e-7 1.6e-8 1.3e-8 1.e-4 1.8e-33 2300")
  # BDF: each scheme (3, with the SGS preconditioner, is the default), no
  # preconditioner (its GMRES restarts, which drove T out of range before the
  # restart fix), Gauss-Jacobi, and enthalpy
  set(bdf chem_integrator=ReactorBDF ode.dt=1.e-05 ode.ndt=10)
  foreach(scheme 0 1 2 3)
    pele_test_run(${re}.BDF.scheme${scheme} ReactEval-drm19 inputs.3d_Array4 ${bdf}
                  ode.bdf_scheme=${scheme})
  endforeach()
  foreach(precond 0 1)
    pele_test_run(${re}.BDF.precond${precond} ReactEval-drm19 inputs.3d_Array4 ${bdf}
                  ode.bdf_gmres_precond=${precond})
  endforeach()
  pele_test_run(${re}.BDF.Enthalpy ReactEval-drm19 inputs.3d_Array4 ${bdf}
                ode.reactor_type=2)
  # ARKODE's ARKStep (ERKStep is its default), and ERKStep with a method of
  # each order but the default's (40), on both layouts for one
  set(arkode chem_integrator=ReactorArkode ode.dt=1.e-05 ode.ndt=10)
  pele_test_run(${re}.Arkode.ARKStep ReactEval-drm19 inputs.3d_Array4 ${arkode}
                ode.use_erkstep=0)
  foreach(method 20 30 31 41)
    pele_test_run(${re}.Arkode.method${method} ReactEval-drm19 inputs.3d_Array4
                  ${arkode} ode.rk_method=${method})
  endforeach()
  pele_test_run(${re}.Arkode.method41.1dArray ReactEval-drm19 inputs.3d_1dArray
                ${arkode} ode.rk_method=41)
  # The null reactor
  pele_test_run(${re}.Null ReactEval-drm19 inputs.3d_Array4
                chem_integrator=ReactorNull ode.dt=1.e-05 ode.ndt=10)

  # IgnitionDelay: a 0D reactor's ignition delay, estimated, refined and
  # checked by its Python scripts (with numpy), for dodecane_lu and a 1D
  # manifold (not with SYCL, as above)
  pele_physics_lib(pp_ign_dodecane EOS Fuego CHEMISTRY dodecane_lu TRANSPORT Simple
                   DEFINITIONS MOD_REACTOR)
  pele_test_exe(IgnitionDelay-dodecane IgnitionDelay pp_ign_dodecane)
  pele_ignition_test(IgnitionDelay.dodecane IgnitionDelay-dodecane firstpass 0.0763 10)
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

  # TurbInflow: a turbulence file made from a plotfile by the
  # TurbInflowGenerator (its periodic_plt mode, compiled in), read back. The
  # generator is serial: TurbInflow.Generate writes the file on one rank and
  # checks it there, then TurbInflow reads it on PELE_NP ranks.
  set(tig ${CMAKE_CURRENT_SOURCE_DIR}/../../Support/TurbInflowGenerator)
  pele_test_exe(TurbInflow TurbInflow pp_gammalaw ${tig}/periodic_plt.cpp ${tig}/Utilities.cpp)
  target_include_directories(TurbInflow PRIVATE ${tig})
  pele_test_run(TurbInflow.Generate TurbInflow inputs test.generate=1 RANKS 1)
  _pele_run_dir(tig_run TurbInflow TurbInflow.Generate)
  pele_test_run(TurbInflow TurbInflow inputs test.turb_dir=${tig_run}/TurbGen)
  set_tests_properties(TurbInflow.Generate PROPERTIES FIXTURES_SETUP turbinflow_file)
  set_tests_properties(TurbInflow PROPERTIES FIXTURES_REQUIRED turbinflow_file)
  pele_cover(TurbInflow)
endif()

# Jacobian: dodecane_lu_qss's analytical Jacobian against finite
# differences, a check of what CEPTR generates (CI regenerates the mechanism
# first, with --qss_symbolic_jacobian). Its main needs only the mechanism,
# so it is built from the two, on the host, in 2D. Not in pele-covering-set:
# its mechanism is one of the largest, and CodeQL leaves the mechanisms out.
if(PELE_DIM EQUAL 2 AND AMReX_GPU_BACKEND STREQUAL "NONE")
  set(mech ${CMAKE_CURRENT_SOURCE_DIR}/../../Mechanisms/dodecane_lu_qss)
  add_executable(Jacobian Jacobian/main.cpp ${mech}/mechanism.cpp)
  set_target_properties(Jacobian PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/Jacobian PELE_TEST_DIR Jacobian
    PELE_TEST_AREAS ceptr)
  target_include_directories(Jacobian SYSTEM PRIVATE ${mech})
  target_link_libraries(Jacobian PRIVATE AMReX::amrex)
  _pele_run_dir(run Jacobian Jacobian)
  pele_add_test(NAME Jacobian COMMAND $<TARGET_FILE:Jacobian> WORKING_DIRECTORY ${run}
                LABELS unit ceptr)
endif()

# Spray: the test's own SprayParticlesInitInsert.cpp, which Spray's
# Make.package names and each code provides
pele_physics_lib(pp_spray EOS Fuego CHEMISTRY heptane_3sp TRANSPORT Simple SPRAY_FUEL_NUM 1)
pele_test_exe(Spray Spray pp_spray ${CMAKE_CURRENT_SOURCE_DIR}/Spray/SprayParticlesInitInsert.cpp)
pele_cover(Spray)
# Run in 2D without EB only, built in every build: its inputs are 2D, and
# with EB SprayParticleContainer needs an EB factory (updateParticles), which
# the test's MultiFabs do not have. On one rank: the test aborts on more
if(PELE_DIM EQUAL 2 AND NOT PELE_ENABLE_EB)
  pele_test_run(Spray Spray inputs RANKS 1)
endif()

add_subdirectory(Radiation)

# The covering set (see the top), with Radiation's tests
get_property(covering GLOBAL PROPERTY PELE_COVERING_SET)
add_custom_target(pele-covering-set)
add_dependencies(pele-covering-set ${covering})
# Its executables and their areas, one "<exe> <area>..." per line, for CI's
# summary of the GPU builds (Support/testing/ci_summary.py built)
set(lines "")
foreach(exe IN LISTS covering)
  get_target_property(areas ${exe} PELE_TEST_AREAS)
  list(JOIN areas " " areas)
  string(APPEND lines "${exe} ${areas}\n")
endforeach()
file(WRITE ${PROJECT_BINARY_DIR}/pele-covering-set.txt "${lines}")

# The covering set in two parts of about the same CodeQL time each,
# pele-covering-set-1 and -2, for CI's 2D CodeQL analysis, which runs as two
# jobs. The executables of one PelePhysics library (pele_physics_lib, an
# OBJECT library) go in the same part, so that no source compiles in both.
# A part's time is estimated from its sources, a source of a library with
# Simple transport counting three times, and with its LCT models six: in
# CI, CodeQL took about that much longer per source on those
# (USE_SIMPLE_TRANSPORT, PELE_TRANSPORT_LCT) than on the others.
set(groups "")
foreach(exe IN LISTS covering)
  set(group ${exe})
  get_target_property(linked ${exe} LINK_LIBRARIES)
  foreach(lib IN LISTS linked)
    if(TARGET ${lib})
      get_target_property(type ${lib} TYPE)
      if(type STREQUAL "OBJECT_LIBRARY")
        set(group ${lib})
        break()
      endif()
    endif()
  endforeach()
  if(NOT group IN_LIST groups)
    list(APPEND groups ${group})
    set(exes_${group} "")
    set(size_${group} 0)
    if(NOT group STREQUAL exe)
      get_target_property(srcs ${group} SOURCES)
      list(LENGTH srcs size_${group})
    endif()
  endif()
  list(APPEND exes_${group} ${exe})
  get_target_property(srcs ${exe} SOURCES)
  list(LENGTH srcs n)
  math(EXPR size_${group} "${size_${group}} + ${n}")
endforeach()
foreach(group IN LISTS groups)
  get_target_property(defs ${group} COMPILE_DEFINITIONS)
  if("USE_SIMPLE_TRANSPORT" IN_LIST defs)
    math(EXPR size_${group} "3 * ${size_${group}}")
  endif()
  if("PELE_TRANSPORT_LCT" IN_LIST defs)
    math(EXPR size_${group} "2 * ${size_${group}}")
  endif()
endforeach()
# Each group, largest first, into the part with the smaller estimate so far
set(by_size "")
foreach(group IN LISTS groups)
  list(APPEND by_size "${size_${group}}:${group}")
endforeach()
list(SORT by_size COMPARE NATURAL ORDER DESCENDING)
set(part_1 "")
set(part_2 "")
set(size_1 0)
set(size_2 0)
foreach(entry IN LISTS by_size)
  string(REGEX REPLACE "^[0-9]+:" "" group ${entry})
  set(part 1)
  if(size_2 LESS size_1)
    set(part 2)
  endif()
  list(APPEND part_${part} ${exes_${group}})
  math(EXPR size_${part} "${size_${part}} + ${size_${group}}")
endforeach()
foreach(part 1 2)
  add_custom_target(pele-covering-set-${part})
  # Part 2 is empty if there is only one group
  if(part_${part})
    add_dependencies(pele-covering-set-${part} ${part_${part}})
  endif()
endforeach()
