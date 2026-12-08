# Tests for the Pele codes and PelePhysics, shared by PeleC and PeleLMeX
# through their PelePhysics submodule.
#
# pele_add_test runs one executable on one input: the executable's exit code
# is the check (e.g. a pele::testing::Checker in it). PelePhysics' tests use
# it, and the codes' unit tests can. Nothing to set up first.
#
#   include(${PELE_PHYSICS_HOME}/Support/testing/PeleTesting.cmake)
#   pele_add_test(NAME POneSingle COMMAND $<TARGET_FILE:POneSingle.exe>
#                 INPUT ${CMAKE_CURRENT_SOURCE_DIR}/inputs/inputs.tstPOneSingle)
#
# pele_add_case runs a code's case (a time-stepping run of PeleC or PeleLMeX)
# and checks the run. A code describes how its runs are driven once
# (pele_testing_setup) and then lists its cases; the checks on each case come
# from its CHECKS.
#
#   include(${PELE_PHYSICS_HOME}/Support/testing/PeleTesting.cmake)
#   pele_testing_setup(MAX_STEP_KEY amr.max_step ...)
#   pele_add_case(NAME covo-2d EXE_DIR PeriodicCases
#                 CHECKS conservation bounds DOMAIN closed)
#
# Every case runs its input (Exec/<EXEC_GROUP>/<EXE_DIR>/<NAME>.inp) with
# the executable <PROJECT_NAME>-<EXE_DIR> for STEPS steps, on PELE_NP ranks,
# saving or comparing gold plot files as PELE_SAVE_GOLDS and
# PELE_ENABLE_FCOMPARE_FOR_TESTS say. Checks (pele_checks.py next to this
# file, or fcompare):
#
#   conservation  closed domain: volume integrals of the conserved fields
#                 (QUANTITIES) constant; open domain: PeleLMeX's budgets
#                 closed (from its temporals, which have the boundary fluxes)
#   bounds        BOUNDS_FIELDS finite at every step, temperature and density
#                 positive, mass fractions in [0, 1]
#   value         summary columns within the case's VALUES file (an MMS
#                 error below a tolerance, an integral inside a band)
#   restart       a run restarted at RESTART_STEP matches an unbroken one
#                 exactly
#   ranks         a run on one rank matches the PELE_NP-rank run to RANKS_TOL
#                 (default 1e-10), except RANKS_IGNORE: the box layouts
#                 differ, as AMReX splits boxes among ranks
#   order         observed order of accuracy over RESOLUTIONS (ORDER_*)
#   script        CHECK_SCRIPT (in the case's directory) passes
#
# The numbers come from PelePhysics' DiagSummary, which both codes write the
# same way: each case's run gets a DiagSummary (pele_summary.csv, every
# step) with the integrals, extrema and norms its checks need, added to the
# diagnostics its input already has. restart and ranks compare plot files
# with fcompare (PELE_TESTING_FCOMPARE, or AMReX's, built if the code
# doesn't), and the two runs' summaries too.

# Every test runs with FPE traps when PELE_ENABLE_FPE_TRAP_FOR_TESTS is on
# (not on macOS), and under MPI when PELE_ENABLE_MPI is on: on PELE_NP ranks
# (4, or 2 with a GPU) unless the test says otherwise.

# The ranks a test runs on, and the MPI launch for them ("" without MPI).
function(_pele_ranks out_np out_mpi ranks)
  if(NOT PELE_ENABLE_MPI)
    set(${out_np} 1 PARENT_SCOPE)
    set(${out_mpi} "" PARENT_SCOPE)
    return()
  endif()
  if(NOT ranks)
    if(PELE_ENABLE_CUDA OR PELE_ENABLE_HIP OR PELE_ENABLE_SYCL)
      set(ranks 2)
    else()
      set(ranks 4)
    endif()
  endif()
  set(${out_np} ${ranks} PARENT_SCOPE)
  set(${out_mpi} "${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}" PARENT_SCOPE)
endfunction()

# AMReX's run-time options for FPE traps, as a list.
function(_pele_fpe_options out)
  if(PELE_ENABLE_FPE_TRAP_FOR_TESTS AND NOT APPLE)
    set(${out} amrex.signal_handling=1 amrex.fpe_trap_invalid=1 amrex.fpe_trap_zero=1
               amrex.fpe_trap_overflow=1 PARENT_SCOPE)
  else()
    set(${out} amrex.signal_handling=0 PARENT_SCOPE)
  endif()
endfunction()

# Registers a test: bash runs cmd in dir.
function(_pele_register name cmd dir np labels logs timeout cost no_ci will_fail)
  if(no_ci)
    list(APPEND labels no-ci)
  endif()
  list(REMOVE_DUPLICATES labels)
  add_test(NAME ${name} COMMAND bash -c "${cmd}")
  set_tests_properties(${name} PROPERTIES
    TIMEOUT ${timeout} PROCESSORS ${np} WORKING_DIRECTORY ${dir}
    LABELS "${labels}" ATTACHED_FILES "${logs}")
  if(cost)
    set_tests_properties(${name} PROPERTIES COST ${cost})
  endif()
  if(will_fail)
    set_tests_properties(${name} PROPERTIES WILL_FAIL TRUE)
  endif()
endfunction()

# pele_add_test(NAME <name> COMMAND <executable>
#   [INPUT <file>]        the inputs file, first argument (an absolute path,
#                         or relative to WORKING_DIRECTORY)
#   [ARGS ...]            run-time options after it
#   [RANKS <n>]           MPI ranks (default PELE_NP)
#   [WORKING_DIRECTORY <dir>] (default the current binary directory)
#   [LABELS ...] [COST <s>] [TIMEOUT <s>] (default 7200) [NO_CI] [WILL_FAIL])
# COMMAND may be a generator expression ($<TARGET_FILE:...>). Its output is
# kept in <dir>/<NAME>.log.
function(pele_add_test)
  set(flags NO_CI WILL_FAIL)
  set(one NAME COMMAND INPUT RANKS WORKING_DIRECTORY COST TIMEOUT)
  set(multi ARGS LABELS)
  cmake_parse_arguments(T "${flags}" "${one}" "${multi}" ${ARGN})
  if(NOT T_NAME OR NOT T_COMMAND)
    message(FATAL_ERROR "pele_add_test: NAME and COMMAND are required")
  endif()
  if(T_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "pele_add_test(${T_NAME}): unknown arguments ${T_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT T_WORKING_DIRECTORY)
    set(T_WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  endif()
  if(NOT T_TIMEOUT)
    set(T_TIMEOUT 7200)
  endif()
  _pele_ranks(np mpi "${T_RANKS}")
  _pele_fpe_options(fpe)
  string(REPLACE ";" " " args "${T_INPUT};${T_ARGS};${fpe}")
  string(STRIP "${args}" args)
  set(cmd "set -o pipefail && ${mpi} ${T_COMMAND} ${MPIEXEC_POSTFLAGS} ${args} 2>&1 | tee ${T_NAME}.log")
  _pele_register(${T_NAME} "${cmd}" ${T_WORKING_DIRECTORY} ${np} "${T_LABELS}"
                 ${T_WORKING_DIRECTORY}/${T_NAME}.log ${T_TIMEOUT} "${T_COST}" ${T_NO_CI} ${T_WILL_FAIL})
endfunction()

# The code's adapter. Options:
#   MAX_STEP_KEY          the run-time key for the number of steps
#   STEPS                 steps per run (default 10)
#   RUNTIME_OPTIONS       run-time options for every run
#   PLOT_OPTIONS          options that write a plot file every step count of
#                         <STEPS> named <prefix><5 digits>: @PREFIX@ and
#                         @INT@ are replaced
#   NO_PLOT_OPTIONS       options that turn plot files off
#   CHECKPOINT_OPTIONS    options that write a checkpoint at step @STEP@,
#                         named chk<5 digits>
#   RESTART_OPTIONS       options that restart from @CHECKPOINT@
#   DIAG_PREFIX           the prefix of the code's diagnostics keys (pelec,
#                         peleLM): <prefix>.diagnostics
#   CONSERVED             closed domains: the fields whose volume integral is
#                         conserved, the default QUANTITIES (e.g. density
#                         rho_E for PeleC, density for PeleLMeX)
#   BOUNDS_FIELDS         the fields the bounds check takes the extrema of
#                         (e.g. density Temp "Y(*)"; "(*)" is every species,
#                         quoted, or CMake splits it at the parentheses)
#   OPEN_BUDGET_OPTIONS   open domains: options that write the budgets with
#                         boundary fluxes every step (PeleLMeX's temporals);
#                         none: the code cannot check an open domain
#   NCELL_KEY             the run-time key for the cells per direction
#   RANKS_IGNORE          variables the ranks check does not compare, as they
#                         depend on the box layout (e.g. a pressure's constant,
#                         or reaction rates set by the integrator's tolerance:
#                         "I_R(*)", quoted)
#   ORDER_SOURCE          summary (default: norms of error fields, ORDER_VARS,
#                         in <n>/pele_summary.csv) or fcompare (first against
#                         last plot file, for a problem that returns to its
#                         initial state)
function(pele_testing_setup)
  set(one MAX_STEP_KEY STEPS DIAG_PREFIX NCELL_KEY ORDER_SOURCE)
  set(multi RUNTIME_OPTIONS PLOT_OPTIONS NO_PLOT_OPTIONS CHECKPOINT_OPTIONS RESTART_OPTIONS
            CONSERVED BOUNDS_FIELDS OPEN_BUDGET_OPTIONS RANKS_IGNORE)
  cmake_parse_arguments(PTS "" "${one}" "${multi}" ${ARGN})
  if(NOT PTS_MAX_STEP_KEY)
    message(FATAL_ERROR "pele_testing_setup: MAX_STEP_KEY is required")
  endif()
  if(NOT PTS_DIAG_PREFIX)
    message(FATAL_ERROR "pele_testing_setup: DIAG_PREFIX is required (pelec, peleLM)")
  endif()
  foreach(f IN LISTS PTS_BOUNDS_FIELDS PTS_CONSERVED PTS_RANKS_IGNORE)
    if(f MATCHES "^[()]$")
      message(FATAL_ERROR "pele_testing_setup: quote a field with parentheses (\"Y(*)\"): "
                          "CMake splits it into separate arguments")
    endif()
  endforeach()
  if(NOT PTS_CONSERVED)
    set(PTS_CONSERVED density)
  endif()
  if(NOT PTS_ORDER_SOURCE)
    set(PTS_ORDER_SOURCE summary)
  elseif(NOT PTS_ORDER_SOURCE MATCHES "^(summary|fcompare)$")
    message(FATAL_ERROR "pele_testing_setup: ORDER_SOURCE is summary or fcompare")
  endif()
  if(NOT PTS_STEPS)
    set(PTS_STEPS 10)
  endif()
  if(NOT PTS_NCELL_KEY)
    set(PTS_NCELL_KEY amr.n_cell)
  endif()
  foreach(v IN LISTS one multi)
    set(PELE_TESTING_${v} "${PTS_${v}}" PARENT_SCOPE)
  endforeach()
  set(PELE_TESTING_STEPS ${PTS_STEPS} PARENT_SCOPE)
  set(PELE_TESTING_NCELL_KEY ${PTS_NCELL_KEY} PARENT_SCOPE)
  set(PELE_TESTING_CONSERVED "${PTS_CONSERVED}" PARENT_SCOPE)
  set(PELE_TESTING_ORDER_SOURCE ${PTS_ORDER_SOURCE} PARENT_SCOPE)

  # Gold files, as both codes had them.
  if(PELE_ENABLE_FCOMPARE_FOR_TESTS)
    if(NOT EXISTS "${PELE_REFERENCE_GOLDS_DIRECTORY}")
      message(FATAL_ERROR "To compare with gold files, PELE_REFERENCE_GOLDS_DIRECTORY must be set and exist")
    endif()
    set(PELE_TESTING_GOLDS_IN
        ${PELE_REFERENCE_GOLDS_DIRECTORY}/${CMAKE_SYSTEM_NAME}/${CMAKE_CXX_COMPILER_ID}/${CMAKE_CXX_COMPILER_VERSION}
        PARENT_SCOPE)
  endif()
  if(PELE_SAVE_GOLDS)
    if(NOT EXISTS "${PELE_SAVED_GOLDS_DIRECTORY}")
      message(FATAL_ERROR "To save gold files, PELE_SAVED_GOLDS_DIRECTORY must be set and exist")
    endif()
    set(PELE_TESTING_GOLDS_OUT
        ${PELE_SAVED_GOLDS_DIRECTORY}/${CMAKE_SYSTEM_NAME}/${CMAKE_CXX_COMPILER_ID}/${CMAKE_CXX_COMPILER_VERSION}
        PARENT_SCOPE)
  endif()

  _pele_ranks(np mpi "")
  _pele_ranks(np1 mpi1 1)
  set(PELE_NP ${np} PARENT_SCOPE)
  set(PELE_TESTING_MPI "${mpi}" PARENT_SCOPE)
  set(PELE_TESTING_MPI1 "${mpi1}" PARENT_SCOPE)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  set(PELE_TESTING_PYTHON ${Python3_EXECUTABLE} PARENT_SCOPE)
endfunction()

# fcompare, for the checks that compare plot files: PELE_TESTING_FCOMPARE if
# set, else AMReX's fcompare target, which is added here (with the other
# plotfile tools) when the code didn't build them.
function(_pele_fcompare out)
  get_property(exe GLOBAL PROPERTY PELE_TESTING_FCOMPARE_EXE)
  if(NOT exe)
    if(PELE_TESTING_FCOMPARE)
      set(exe ${PELE_TESTING_FCOMPARE})
    else()
      if(NOT TARGET fcompare)
        if(NOT TARGET amrex)
          message(FATAL_ERROR "pele_testing: no AMReX target to build fcompare with: set PELE_TESTING_FCOMPARE")
        endif()
        get_target_property(amrex_src amrex SOURCE_DIR)
        if(NOT amrex_src OR NOT EXISTS ${amrex_src}/../Tools/Plotfile/fcompare.cpp)
          message(FATAL_ERROR "pele_testing: AMReX's plotfile tools not found: set PELE_TESTING_FCOMPARE")
        endif()
        add_subdirectory(${amrex_src}/../Tools/Plotfile ${CMAKE_BINARY_DIR}/pele_plotfile_tools)
      endif()
      set(exe $<TARGET_FILE:fcompare>)
    endif()
    set_property(GLOBAL PROPERTY PELE_TESTING_FCOMPARE_EXE ${exe})
  endif()
  set(${out} ${exe} PARENT_SCOPE)
endfunction()

# @KEY@ substitution in an adapter option list, as one string.
function(_pele_subst out template)
  set(s "${template}")
  string(REPLACE ";" " " s "${s}")
  set(i 2)
  while(i LESS ARGC)
    math(EXPR j "${i} + 1")
    string(REPLACE "@${ARGV${i}}@" "${ARGV${j}}" s "${s}")
    math(EXPR i "${i} + 2")
  endwhile()
  set(${out} "${s}" PARENT_SCOPE)
endfunction()

# The run-time options of the DiagSummary a run writes to <file>.csv every
# step: <prefix>.diagnostics is the case's own list (existing) plus
# pele_summary. Empty when no check needs a summary.
function(_pele_summary out file existing integrals extrema norms)
  set(s "")
  if(integrals OR extrema OR norms)
    set(p ${PELE_TESTING_DIAG_PREFIX})
    set(d ${p}.pele_summary)
    string(REPLACE ";" " " diags "${existing};pele_summary")
    string(STRIP "${diags}" diags)
    set(s "${p}.diagnostics='${diags}' ${d}.type=DiagSummary ${d}.int=1 ${d}.file=${file}")
    foreach(k integrals extrema norms)
      if(${k})
        list(REMOVE_DUPLICATES ${k})
        string(REPLACE ";" " " v "${${k}}")
        string(APPEND s " ${d}.${k}='${v}'")
      endif()
    endforeach()
  endif()
  set(${out} "${s}" PARENT_SCOPE)
endfunction()

# pele_add_case(NAME <name> EXE_DIR <dir>
#   [EXEC_GROUP RegTests] [INPUT <file>]  default <NAME>.inp
#   [CHECKS conservation bounds value restart ranks order script]
#   [DOMAIN closed|open] [QUANTITIES ...] [RTOL <x>] [ATOL <x>]
#                         QUANTITIES: closed, integrated fields (default the
#                         adapter's CONSERVED); open, PeleLMeX budgets (mass
#                         rhoh species, default mass)
#   [VALUES <file>]       the value check's file, in the case's directory
#                         (default <NAME>.values): lines of
#                         <column> <min> <max> [last|all], '-' for no bound
#   [RESTART_STEP <n>] [RANKS_TOL <x>]
#   [RESOLUTIONS <n>...] [ORDER_EXPECTED <p>] [ORDER_TOL <t>]
#   [ORDER_VARS ...]      the error fields (ORDER_SOURCE summary), or the
#                         variables checked (fcompare)
#   [ORDER_NORM L1|L2|Linf] (default L2)
#   [ORDER_PAIRS all|finest] the resolution pairs that must reach the order
#                         (default all; finest when the coarsest grids are
#                         not yet in the asymptotic range)
#   [ORDER_OPTIONS ...]   run-time options for the order runs
#   [CHECK_SCRIPT <file>] [OPTIONS ...]  extra run-time options
#   [EXTRA_FILES ...] [LABELS ...] [COST <s>] [NO_CI] [WILL_FAIL])
# A case whose input sets <prefix>.diagnostics keeps them: pele_summary is
# added to that list (set them in the input, not in OPTIONS).
function(pele_add_case)
  set(flags NO_CI WILL_FAIL)
  set(one NAME EXE_DIR EXEC_GROUP INPUT DOMAIN RTOL ATOL VALUES RESTART_STEP RANKS_TOL
          ORDER_EXPECTED ORDER_TOL ORDER_NORM ORDER_PAIRS CHECK_SCRIPT COST)
  set(multi CHECKS QUANTITIES RESOLUTIONS ORDER_VARS ORDER_OPTIONS OPTIONS EXTRA_FILES LABELS)
  cmake_parse_arguments(C "${flags}" "${one}" "${multi}" ${ARGN})
  if(NOT C_NAME OR NOT C_EXE_DIR)
    message(FATAL_ERROR "pele_add_case: NAME and EXE_DIR are required")
  endif()
  if(NOT C_EXEC_GROUP)
    set(C_EXEC_GROUP RegTests)
  endif()
  if(NOT C_INPUT)
    set(C_INPUT ${C_NAME}.inp)
  endif()
  if(NOT C_DOMAIN)
    set(C_DOMAIN closed)
  endif()
  if(NOT C_ORDER_NORM)
    set(C_ORDER_NORM L2)
  endif()
  foreach(check IN LISTS C_CHECKS)
    if(NOT check MATCHES "^(conservation|bounds|value|restart|ranks|order|script)$")
      message(FATAL_ERROR "pele_add_case(${C_NAME}): unknown check ${check}")
    endif()
  endforeach()
  list(LENGTH C_CHECKS nchecks)
  if("order" IN_LIST C_CHECKS AND nchecks GREATER 1)
    # The order runs replace the regression run the other checks read.
    message(FATAL_ERROR "pele_add_case(${C_NAME}): order is a case of its own: register the "
                        "other checks as another case on the same input")
  endif()
  set(src ${CMAKE_SOURCE_DIR}/Exec/${C_EXEC_GROUP}/${C_EXE_DIR})
  set(dir ${CMAKE_BINARY_DIR}/Exec/${C_EXEC_GROUP}/${C_EXE_DIR}/${C_NAME})
  set(exe ${CMAKE_BINARY_DIR}/Exec/${C_EXEC_GROUP}/${C_EXE_DIR}/${PROJECT_NAME}-${C_EXE_DIR})
  set(checks_py "${PELE_TESTING_PYTHON} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/pele_checks.py")
  set(N ${PELE_TESTING_STEPS})
  string(LENGTH "0000${N}" len)
  math(EXPR start "${len} - 5")
  string(SUBSTRING "0000${N}" ${start} 5 N5)

  # The case's files: its input, *.dat and *.py, and EXTRA_FILES (linked).
  file(MAKE_DIRECTORY ${dir})
  if(NOT EXISTS ${src}/${C_INPUT})
    message(FATAL_ERROR "pele_add_case(${C_NAME}): no input ${src}/${C_INPUT}")
  endif()
  # The diagnostics the input already has: pele_summary is added to them.
  set(existing "")
  file(STRINGS ${src}/${C_INPUT} dlines REGEX "^[ \t]*${PELE_TESTING_DIAG_PREFIX}\\.diagnostics[ \t]*=")
  foreach(l IN LISTS dlines)  # the last one wins, as in ParmParse
    string(REGEX REPLACE "#.*" "" l "${l}")
    string(REGEX REPLACE "^[^=]*=[ \t]*" "" l "${l}")
    string(STRIP "${l}" l)
    string(REGEX REPLACE "[ \t]+" ";" existing "${l}")
  endforeach()

  # The summary's fields, from the checks.
  set(integrals "")
  set(extrema "")
  set(norms "")
  if("conservation" IN_LIST C_CHECKS)
    if(C_DOMAIN STREQUAL "closed")
      if(NOT C_QUANTITIES)
        set(C_QUANTITIES ${PELE_TESTING_CONSERVED})
      endif()
      list(APPEND integrals ${C_QUANTITIES})
    else()
      if(NOT PELE_TESTING_OPEN_BUDGET_OPTIONS)
        message(FATAL_ERROR "pele_add_case(${C_NAME}): an open domain needs the adapter's OPEN_BUDGET_OPTIONS")
      endif()
      if(NOT C_QUANTITIES)
        set(C_QUANTITIES mass)
      endif()
    endif()
  endif()
  if("bounds" IN_LIST C_CHECKS)
    if(NOT PELE_TESTING_BOUNDS_FIELDS)
      message(FATAL_ERROR "pele_add_case(${C_NAME}): the bounds check needs the adapter's BOUNDS_FIELDS")
    endif()
    list(APPEND extrema ${PELE_TESTING_BOUNDS_FIELDS})
  endif()
  if("value" IN_LIST C_CHECKS)
    if(NOT C_VALUES)
      set(C_VALUES ${C_NAME}.values)
    endif()
    if(NOT EXISTS ${src}/${C_VALUES})
      message(FATAL_ERROR "pele_add_case(${C_NAME}): no values file ${src}/${C_VALUES}")
    endif()
    file(STRINGS ${src}/${C_VALUES} vlines)
    foreach(l IN LISTS vlines)
      string(REGEX REPLACE "#.*" "" l "${l}")
      string(STRIP "${l}" l)
      if(l STREQUAL "")
        continue()
      endif()
      string(REGEX MATCH "^[^ \t]+" col "${l}")
      if(col MATCHES "^int_(.+)$")
        list(APPEND integrals "${CMAKE_MATCH_1}")
      elseif(col MATCHES "^(min|max)_(.+)$")
        list(APPEND extrema "${CMAKE_MATCH_2}")
      elseif(col MATCHES "^(L1|L2|Linf)_(.+)$")
        list(APPEND norms "${CMAKE_MATCH_2}")
      else()
        message(FATAL_ERROR "pele_add_case(${C_NAME}): ${C_VALUES}: ${col} is not a summary column "
                            "(int_, min_, max_, L1_, L2_ or Linf_<field>)")
      endif()
    endforeach()
  endif()
  if("order" IN_LIST C_CHECKS AND PELE_TESTING_ORDER_SOURCE STREQUAL "summary")
    if(NOT C_ORDER_VARS)
      message(FATAL_ERROR "pele_add_case(${C_NAME}): the order check needs ORDER_VARS, the error fields")
    endif()
    list(APPEND norms ${C_ORDER_VARS})
  endif()
  _pele_summary(summary pele_summary "${existing}" "${integrals}" "${extrema}" "${norms}")

  file(GLOB case_files "${src}/*.dat" "${src}/*.py" "${src}/*.stl" "${src}/*.values")
  file(COPY ${src}/${C_INPUT} ${case_files} DESTINATION ${dir})
  # Every file a run may read, relative to the case's directory.
  set(run_files ${C_INPUT} ${C_EXTRA_FILES})
  foreach(f IN LISTS case_files)
    get_filename_component(f ${f} NAME)
    list(APPEND run_files ${f})
  endforeach()
  foreach(f IN LISTS C_EXTRA_FILES)
    if(NOT EXISTS ${src}/${f})
      message(FATAL_ERROR "pele_add_case(${C_NAME}): EXTRA_FILES entry ${src}/${f} not found")
    endif()
    get_filename_component(d ${dir}/${f} DIRECTORY)
    file(MAKE_DIRECTORY ${d})
    file(REMOVE_RECURSE ${dir}/${f})
    file(CREATE_LINK ${src}/${f} ${dir}/${f} SYMBOLIC RESULT rc)
    if(NOT IS_SYMLINK ${dir}/${f})
      file(COPY ${src}/${f} DESTINATION ${d})
    endif()
  endforeach()

  # Run-time options. The case's own OPTIONS last: ParmParse keeps the last.
  set(opts "${PELE_TESTING_RUNTIME_OPTIONS}")
  _pele_fpe_options(fpe)
  list(APPEND opts ${fpe})
  set(golds OFF)
  if(PELE_ENABLE_FCOMPARE_FOR_TESTS OR PELE_SAVE_GOLDS)
    set(golds ON)
  endif()
  set(fcompare "")
  if(PELE_ENABLE_FCOMPARE_FOR_TESTS OR "restart" IN_LIST C_CHECKS OR "ranks" IN_LIST C_CHECKS
     OR ("order" IN_LIST C_CHECKS AND PELE_TESTING_ORDER_SOURCE STREQUAL "fcompare"))
    _pele_fcompare(fcompare)
  endif()
  if(golds OR "restart" IN_LIST C_CHECKS OR "ranks" IN_LIST C_CHECKS)
    _pele_subst(plot "${PELE_TESTING_PLOT_OPTIONS}" PREFIX plt INT ${N})
  else()
    _pele_subst(plot "${PELE_TESTING_NO_PLOT_OPTIONS}")
  endif()
  if("conservation" IN_LIST C_CHECKS AND C_DOMAIN STREQUAL "open")
    list(APPEND opts ${PELE_TESTING_OPEN_BUDGET_OPTIONS})
  endif()
  string(REPLACE ";" " " opts "${opts}")
  string(REPLACE ";" " " case_opts "${C_OPTIONS}")
  # The case's OPTIONS last, but the summary after them: the diagnostics list
  # must keep pele_summary.
  set(run "${exe} ${MPIEXEC_POSTFLAGS} ${C_INPUT} ${PELE_TESTING_MAX_STEP_KEY}=${N} ${opts} ${plot} ${case_opts} ${summary}")
  set(cmd "set -o pipefail && rm -rf temporals plt* chk* one* rst* pele_summary*.csv && ${PELE_TESTING_MPI} ${run} 2>&1 | tee ${C_NAME}.log")
  set(logs ${dir}/${C_NAME}.log)

  # Gold files of the final plot file.
  if(PELE_SAVE_GOLDS)
    file(MAKE_DIRECTORY ${PELE_TESTING_GOLDS_OUT}/${C_EXE_DIR}/${C_NAME})
    string(APPEND cmd " && cp -R plt${N5} ${PELE_TESTING_GOLDS_OUT}/${C_EXE_DIR}/${C_NAME}/")
  endif()
  if(PELE_ENABLE_FCOMPARE_FOR_TESTS AND NOT C_NAME MATCHES "hdf5")
    set(tol "")
    if(PELE_ENABLE_CUDA)
      set(tol "-r 1e-12 --abs_tol 1.0e-12")
    endif()
    string(APPEND cmd " && ${PELE_TESTING_MPI} ${fcompare} ${tol} plt${N5} "
                      "${PELE_TESTING_GOLDS_IN}/${C_EXE_DIR}/${C_NAME}/plt${N5}")
  endif()

  set(labels regression ${C_LABELS})
  foreach(check IN LISTS C_CHECKS)
    if(check STREQUAL "conservation")
      if(C_DOMAIN STREQUAL "closed")
        set(from "--summary pele_summary.csv")
      else()
        set(from "--temporals temporals")
      endif()
      set(tolopts "")
      if(C_RTOL)
        string(APPEND tolopts " --rtol ${C_RTOL}")
      endif()
      if(C_ATOL)
        string(APPEND tolopts " --atol ${C_ATOL}")
      endif()
      string(REPLACE ";" " " q "${C_QUANTITIES}")
      string(APPEND cmd " && ${checks_py} conservation ${from} --domain ${C_DOMAIN} --quantities ${q}${tolopts}")
      list(APPEND labels verification)
    elseif(check STREQUAL "bounds")
      string(APPEND cmd " && ${checks_py} bounds --summary pele_summary.csv")
    elseif(check STREQUAL "value")
      string(APPEND cmd " && ${checks_py} value --summary pele_summary.csv --values ${C_VALUES}")
      list(APPEND labels verification)
    elseif(check STREQUAL "restart")
      if(NOT C_RESTART_STEP)
        message(FATAL_ERROR "pele_add_case(${C_NAME}): the restart check needs RESTART_STEP")
      endif()
      string(LENGTH "0000${C_RESTART_STEP}" len)
      math(EXPR start "${len} - 5")
      string(SUBSTRING "0000${C_RESTART_STEP}" ${start} 5 R5)
      _pele_subst(chk "${PELE_TESTING_CHECKPOINT_OPTIONS}" STEP ${C_RESTART_STEP})
      _pele_subst(noplot "${PELE_TESTING_NO_PLOT_OPTIONS}")
      _pele_subst(rst "${PELE_TESTING_RESTART_OPTIONS}" CHECKPOINT chk${R5})
      _pele_subst(rplot "${PELE_TESTING_PLOT_OPTIONS}" PREFIX rst INT ${N})
      # Its own summary file: the restarted run appends to it, and the
      # unbroken run's stays for the other checks.
      _pele_summary(rsum pele_summary_rst "${existing}" "${integrals}" "${extrema}" "${norms}")
      set(base "${exe} ${MPIEXEC_POSTFLAGS} ${C_INPUT} ${opts} ${case_opts} ${rsum}")
      string(APPEND cmd
        " && ${PELE_TESTING_MPI} ${base} ${PELE_TESTING_MAX_STEP_KEY}=${C_RESTART_STEP} ${noplot} ${chk} 2>&1 | tee ${C_NAME}.restart1.log"
        " && ${PELE_TESTING_MPI} ${base} ${PELE_TESTING_MAX_STEP_KEY}=${N} ${rst} ${rplot} 2>&1 | tee ${C_NAME}.restart2.log"
        " && ${checks_py} compare plt${N5} rst${N5} --fcompare ${fcompare}")
      if(summary)
        string(APPEND cmd " && ${checks_py} compare-summary pele_summary.csv pele_summary_rst.csv")
      endif()
      list(APPEND logs ${dir}/${C_NAME}.restart1.log ${dir}/${C_NAME}.restart2.log)
    elseif(check STREQUAL "ranks")
      if(PELE_NP GREATER 1)
        if(NOT C_RANKS_TOL)
          set(C_RANKS_TOL 1e-10)
        endif()
        _pele_subst(oplot "${PELE_TESTING_PLOT_OPTIONS}" PREFIX one INT ${N})
        set(ignore "")
        if(PELE_TESTING_RANKS_IGNORE)
          # Quoted for the shell: "I_R(*)" has parentheses.
          string(REPLACE ";" "' '" ignore " --ignore '${PELE_TESTING_RANKS_IGNORE}'")
        endif()
        _pele_summary(osum pele_summary_one "${existing}" "${integrals}" "${extrema}" "${norms}")
        string(APPEND cmd
          " && ${PELE_TESTING_MPI1} ${exe} ${MPIEXEC_POSTFLAGS} ${C_INPUT} ${PELE_TESTING_MAX_STEP_KEY}=${N} ${opts} ${oplot} ${case_opts} ${osum} 2>&1 | tee ${C_NAME}.ranks.log"
          " && ${checks_py} compare plt${N5} one${N5} --fcompare ${fcompare} --rtol ${C_RANKS_TOL}${ignore}")
        if(summary)
          string(APPEND cmd " && ${checks_py} compare-summary pele_summary.csv pele_summary_one.csv --rtol ${C_RANKS_TOL}${ignore}")
        endif()
        list(APPEND logs ${dir}/${C_NAME}.ranks.log)
      endif()
    elseif(check STREQUAL "script")
      if(NOT C_CHECK_SCRIPT)
        message(FATAL_ERROR "pele_add_case(${C_NAME}): the script check needs CHECK_SCRIPT")
      endif()
      string(APPEND cmd " && ${PELE_TESTING_PYTHON} -m pytest -q ${dir}/${C_CHECK_SCRIPT}")
      list(APPEND labels verification)
    endif()
  endforeach()

  # Order of accuracy: one run per resolution, in <n>/, instead of the
  # regression run.
  if("order" IN_LIST C_CHECKS)
    list(LENGTH C_RESOLUTIONS nres)
    if(nres LESS 2)
      message(FATAL_ERROR "pele_add_case(${C_NAME}): the order check needs two or more RESOLUTIONS")
    endif()
    string(REPLACE ";" " " order_opts "${C_ORDER_OPTIONS}")
    set(cmd "set -o pipefail")
    set(logs "")
    foreach(n IN LISTS C_RESOLUTIONS)
      set(cells "${n}")
      foreach(d RANGE 2 ${PELE_DIM})
        string(APPEND cells " ${n}")
      endforeach()
      # Each run in <n>/, with links to the case's files: relative paths in
      # the input (data files, an EB surface) work as in the case's directory.
      file(MAKE_DIRECTORY ${dir}/${n})
      foreach(f IN LISTS run_files)
        get_filename_component(d ${dir}/${n}/${f} DIRECTORY)
        file(MAKE_DIRECTORY ${d})
        file(REMOVE_RECURSE ${dir}/${n}/${f})
        file(CREATE_LINK ${dir}/${f} ${dir}/${n}/${f} SYMBOLIC COPY_ON_ERROR)
      endforeach()
      # fcompare: the run's last plot file (written at the end of the run).
      if(PELE_TESTING_ORDER_SOURCE STREQUAL "fcompare")
        _pele_subst(rplot "${PELE_TESTING_PLOT_OPTIONS}" PREFIX ../plt_${n}_ INT 100000000)
      else()
        _pele_subst(rplot "${PELE_TESTING_NO_PLOT_OPTIONS}")
      endif()
      # A rerun's outputs would be kept as *.old.*: remove them first.
      string(APPEND cmd " && (cd ${n} && rm -rf pele_summary.csv temporals plt* chk* ../plt_${n}_* && ${PELE_TESTING_MPI} ${exe} ${MPIEXEC_POSTFLAGS} ${C_INPUT} "
                        "${opts} ${PELE_TESTING_NCELL_KEY}='${cells}' ${rplot} ${order_opts} ${case_opts} ${summary} "
                        "> ${C_NAME}-${n}.log 2>&1)")
      list(APPEND logs ${dir}/${n}/${C_NAME}-${n}.log)
    endforeach()
    set(oopts " --norm ${C_ORDER_NORM}")
    if(C_ORDER_EXPECTED)
      string(APPEND oopts " --expected ${C_ORDER_EXPECTED}")
    endif()
    if(C_ORDER_TOL)
      string(APPEND oopts " --tol ${C_ORDER_TOL}")
    endif()
    if(C_ORDER_PAIRS)
      if(NOT C_ORDER_PAIRS MATCHES "^(all|finest)$")
        message(FATAL_ERROR "pele_add_case(${C_NAME}): ORDER_PAIRS is all or finest")
      endif()
      string(APPEND oopts " --pairs ${C_ORDER_PAIRS}")
    endif()
    if(C_ORDER_VARS)
      string(REPLACE ";" " " v "${C_ORDER_VARS}")
      string(APPEND oopts " --vars ${v}")
    endif()
    if(PELE_TESTING_ORDER_SOURCE STREQUAL "fcompare")
      string(REPLACE ";" " " r "${C_RESOLUTIONS}")
      string(APPEND cmd " && ${checks_py} order --fcompare ${fcompare} --plotfiles plt_{n}_ --resolutions ${r}${oopts}")
    else()
      string(REPLACE ";" " " r "${C_RESOLUTIONS}")
      string(APPEND cmd " && ${checks_py} order --summary-root . --resolutions ${r}${oopts}")
    endif()
    set(labels verification ${C_LABELS})
  endif()

  _pele_register(${C_NAME} "${cmd}" ${dir} ${PELE_NP} "${labels}" "${logs}" 18000 "${C_COST}"
                 ${C_NO_CI} ${C_WILL_FAIL})
endfunction()
