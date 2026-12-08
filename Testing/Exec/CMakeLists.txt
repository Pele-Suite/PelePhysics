# PelePhysics' unit tests: each test directory's executable, built against
# a PelePhysics library (pele_physics_lib) per model combination, and run on
# its inputs. A test passes when its executable exits with 0 (the
# executables check their own results). 2D: the builds and runs of CI's
# make loops (ci.yml); 3D: those of the 3d-eb test builds
# (.github/scripts/test_builds.sh) that have an input to run.
#
# Not here yet: IgnitionDelay (a script and a Python check) and Jacobian
# (it needs the CEPTR-generated mechanism first).

set(PELE_TESTS_SRC ${CMAKE_CURRENT_SOURCE_DIR})
set(PELE_SUPPORT ${CMAKE_CURRENT_SOURCE_DIR}/../../Support)
# Manifold models are not built with SYCL (as in CI).
set(PELE_TEST_MANIFOLD ON)
if(PELE_ENABLE_SYCL)
  set(PELE_TEST_MANIFOLD OFF)
endif()

# The executable <exe> of the test directory <dir>: the sources its
# Make.package lists, and any more given, against the library <lib>.
function(pele_test_exe exe dir lib)
  _pele_make_package(srcs ${PELE_TESTS_SRC}/${dir})
  add_executable(${exe} ${srcs} ${ARGN})
  set_target_properties(${exe} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${dir})
  # The test's headers, and TestCheck.H
  target_include_directories(${exe} PRIVATE ${PELE_TESTS_SRC}/${dir} ${PELE_TESTS_SRC})
  target_link_libraries(${exe} PRIVATE ${lib})
  if(PELE_ENABLE_CUDA)
    setup_target_for_cuda_compilation(${exe})
  endif()
endfunction()

# The test <name>: <exe> on <input> of <dir>, then run-time options, in a
# directory of its own (tests of one executable can run at once).
function(pele_test_run name exe dir input)
  set(run ${CMAKE_CURRENT_BINARY_DIR}/${dir}/runs/${name})
  file(MAKE_DIRECTORY ${run})
  pele_add_test(NAME ${name} COMMAND $<TARGET_FILE:${exe}>
                INPUT ${PELE_TESTS_SRC}/${dir}/${input} ARGS ${ARGN}
                WORKING_DIRECTORY ${run} LABELS unit)
endfunction()

# The manifold tables and networks, which the inputs name relative to the
# test directory.
set(CMLM ${PELE_SUPPORT}/CMLM)

if(PELE_DIM EQUAL 2)
  pele_physics_lib(pp_gammalaw EOS GammaLaw CHEMISTRY Null TRANSPORT Constant
                   DEFINITIONS MOD_REACTOR)

  # UtilityUnitTest
  pele_test_exe(UtilityUnitTest UtilityUnitTest pp_gammalaw)
  pele_test_run(UtilityUnitTest UtilityUnitTest UtilityUnitTest input
                test.table.filename=${CMLM}/peletable_2dim_10grid)

  # TranEval: each transport model, with the LCT conductivity models compiled
  # in (TranEval's GNUmakefile), and Simple with LiDryer, with and without
  # them.
  set(tran Constant Simple Sutherland)
  if(PELE_TEST_MANIFOLD)
    list(APPEND tran Manifold)
  endif()
  foreach(t IN LISTS tran)
    if(t STREQUAL "Manifold")
      pele_physics_lib(pp_tran_${t} EOS Manifold CHEMISTRY Null TRANSPORT Manifold
                       LCT DEFINITIONS MOD_REACTOR)
    else()
      pele_physics_lib(pp_tran_${t} EOS Fuego CHEMISTRY air TRANSPORT ${t}
                       LCT DEFINITIONS MOD_REACTOR)
    endif()
    pele_test_exe(TranEval-${t} TranEval pp_tran_${t})
  endforeach()
  pele_physics_lib(pp_tran_LiDryer EOS Fuego CHEMISTRY LiDryer TRANSPORT Simple
                   LCT DEFINITIONS MOD_REACTOR)
  pele_test_exe(TranEval-LiDryer TranEval pp_tran_LiDryer)
  # Also ReactEval's LiDryer build: ReactEval has no LCT.
  pele_physics_lib(pp_LiDryer_Simple EOS Fuego CHEMISTRY LiDryer TRANSPORT Simple
                   DEFINITIONS MOD_REACTOR)
  pele_test_exe(TranEval-LiDryer-noLCT TranEval pp_LiDryer_Simple)

  pele_test_run(TranEval.Constant TranEval-Constant TranEval inputs.2d_Constant)
  pele_test_run(TranEval.Sutherland TranEval-Sutherland TranEval inputs.2d_Sutherland)
  pele_test_run(TranEval.Simple TranEval-Simple TranEval inputs.2d_Simple)
  # Simple's matrix diffusion and LCT conductivity, with air and LiDryer
  foreach(exe Simple LiDryer)
    set(n TranEval.${exe})
    set(x TranEval-${exe})
    pele_test_run(${n}.Matrix ${x} TranEval inputs.2d_Simple_Matrix)
    pele_test_run(${n}.Matrix_niter1 ${x} TranEval inputs.2d_Simple_Matrix
                  transport.matrix_diffusion_niter=1)
    pele_test_run(${n}.Matrix_niter30 ${x} TranEval inputs.2d_Simple_Matrix
                  transport.matrix_diffusion_niter=30 tran_eval.matrix_ref_tol=1.e-6)
    foreach(lct lct1 lct3)
      pele_test_run(${n}.LCT_${lct} ${x} TranEval inputs.2d_Simple_LCT
                    transport.conductivity_model=${lct})
      pele_test_run(${n}.LCT_${lct}_niter30 ${x} TranEval inputs.2d_Simple_LCT
                    transport.conductivity_model=${lct} transport.conductivity_niter=30
                    tran_eval.lct_ref_tol=1.e-6)
    endforeach()
  endforeach()
  pele_test_run(TranEval.LiDryer-noLCT TranEval-LiDryer-noLCT TranEval inputs.2d_Simple)
  pele_test_run(TranEval.LiDryer-noLCT.Matrix TranEval-LiDryer-noLCT TranEval
                inputs.2d_Simple_Matrix)
  if(PELE_TEST_MANIFOLD)
    pele_test_run(TranEval.Manifold TranEval-Manifold TranEval inputs.2d_Manifold
                  manifold_transport.table.filename=${CMLM}/peletable_trans_2dim_10grid
                  manifold.network.filename=${CMLM}/fgm_net.pnn
                  manifold.network.info_filename=${CMLM}/fgm_net_info.txt)
    pele_test_run(TranEval.Manifold.Network TranEval-Manifold TranEval inputs.2d_Network
                  manifold.network.filename=${CMLM}/fgm_net.pnn
                  manifold.network.info_filename=${CMLM}/fgm_net_info.txt)
  endif()

  # EosEval: each EOS
  pele_physics_lib(pp_eos_Fuego EOS Fuego CHEMISTRY LiDryer TRANSPORT Constant
                   DEFINITIONS MOD_REACTOR)
  pele_physics_lib(pp_eos_SRK EOS Soave-Redlich-Kwong CHEMISTRY LiDryer TRANSPORT Simple
                   DEFINITIONS MOD_REACTOR)
  pele_test_exe(EosEval-Fuego EosEval pp_eos_Fuego)
  pele_test_exe(EosEval-GammaLaw EosEval pp_gammalaw)
  pele_test_exe(EosEval-SRK EosEval pp_eos_SRK)
  pele_test_run(EosEval.Fuego EosEval-Fuego EosEval inputs.2d)
  pele_test_run(EosEval.GammaLaw EosEval-GammaLaw EosEval inputs.2d)
  pele_test_run(EosEval.SRK EosEval-SRK EosEval inputs.2d)
  if(PELE_TEST_MANIFOLD)
    pele_physics_lib(pp_eos_Manifold EOS Manifold CHEMISTRY Null TRANSPORT Constant
                     DEFINITIONS MOD_REACTOR)
    pele_test_exe(EosEval-Manifold EosEval pp_eos_Manifold)
    pele_test_run(EosEval.Manifold.Table EosEval-Manifold EosEval inputs.2d.table2d
                  manifold.table.filename=${CMLM}/peletable_2dim_10grid)
    pele_test_run(EosEval.Manifold.Network EosEval-Manifold EosEval inputs.2d.network
                  manifold.network.filename=${CMLM}/fgm_net.pnn
                  manifold.network.info_filename=${CMLM}/fgm_net_info.txt)
  endif()

  # ReactEval: each reactor, on both data layouts, with drm19 and LiDryer
  pele_physics_lib(pp_drm19_Simple EOS Fuego CHEMISTRY drm19 TRANSPORT Simple
                   DEFINITIONS MOD_REACTOR)
  pele_test_exe(ReactEval-drm19 ReactEval pp_drm19_Simple)
  pele_test_exe(ReactEval-LiDryer ReactEval pp_LiDryer_Simple)
  foreach(mech drm19 LiDryer)
    set(extra "")
    if(mech STREQUAL "LiDryer")
      set(extra fuel_name=H2)
    endif()
    foreach(reactor Cvode Arkode RK64)
      foreach(layout Array4 1dArray)
        pele_test_run(ReactEval.${mech}.${reactor}.${layout} ReactEval-${mech} ReactEval
                      inputs.3d_${layout} ${extra} ode.dt=1.e-05 ode.ndt=100
                      chem_integrator=Reactor${reactor})
      endforeach()
    endforeach()
  endforeach()

  # Soot: both moment counts
  foreach(nmom 3 6)
    pele_physics_lib(pp_soot${nmom} EOS Fuego CHEMISTRY SootReaction TRANSPORT Constant
                     SOOT_MOMENTS ${nmom})
    pele_test_exe(Soot-${nmom} Soot pp_soot${nmom})
    pele_test_run(Soot.${nmom} Soot-${nmom} Soot inputs)
  endforeach()
endif()

if(PELE_DIM EQUAL 3)
  # UtilityUnitTest, with TurbForcing (3D only)
  pele_physics_lib(pp_gammalaw EOS GammaLaw CHEMISTRY Null TRANSPORT Constant
                   DEFINITIONS MOD_REACTOR)
  pele_test_exe(UtilityUnitTest UtilityUnitTest pp_gammalaw)
  pele_test_run(UtilityUnitTest UtilityUnitTest UtilityUnitTest input
                test.table.filename=${CMLM}/peletable_2dim_10grid)

  pele_physics_lib(pp_pmf EOS Fuego CHEMISTRY drm19 TRANSPORT Simple)
  pele_test_exe(PMFReader PMFReader pp_pmf)
  pele_test_run(PMFReader PMFReader PMFReader inputs.3d
                pmf.datafile=${PELE_TESTS_SRC}/PMFReader/drm19_pmf.dat)
endif()

# Spray: the test's own SprayParticlesInitInsert.cpp, which Spray's
# Make.package names and each code provides
pele_physics_lib(pp_spray EOS Fuego CHEMISTRY heptane_3sp TRANSPORT Simple SPRAY_FUEL_NUM 1)
pele_test_exe(Spray Spray pp_spray ${PELE_TESTS_SRC}/Spray/SprayParticlesInitInsert.cpp)
# Run in 2D without EB only, built in every build: its inputs are 2D, and
# with EB SprayParticleContainer needs an EB factory (updateParticles), which
# the test's MultiFabs do not have
if(PELE_DIM EQUAL 2 AND NOT PELE_ENABLE_EB)
  pele_test_run(Spray Spray Spray inputs)
endif()

add_subdirectory(Radiation)
