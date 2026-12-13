# Tests for the Pele codes and PelePhysics, shared by PeleC and PeleLMeX
# through their PelePhysics submodule.
#
# pele_add_test runs one executable on one input: the executable's exit code
# is the check (e.g. a pele::testing::Checker in it). PelePhysics' tests use
# it, and the codes' unit tests can. Nothing to set up first.
#
#   include(${CMAKE_SOURCE_DIR}/Submodules/PelePhysics/Support/testing/PeleTesting.cmake)
#   pele_add_test(NAME POneSingle COMMAND $<TARGET_FILE:POneSingle.exe>
#                 INPUT ${CMAKE_CURRENT_SOURCE_DIR}/inputs/inputs.tstPOneSingle)
#
# pele_add_case runs a code's case (a time-stepping run of PeleC or PeleLMeX)
# and checks the run. A code describes how its runs are driven once
# (pele_testing_setup) and then lists its cases; the checks on each case come
# from its CHECKS.
#
#   include(${CMAKE_SOURCE_DIR}/Submodules/PelePhysics/Support/testing/PeleTesting.cmake)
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

# Every test runs with FPE traps when PELE_ENABLE_FPE_TRAP_FOR_TESTS is on and
# AMReX is built for them (see pele_fpe_options; not on macOS), and under MPI
# when PELE_ENABLE_MPI is on: on PELE_NP ranks (4, or 2 with a GPU) unless the
# test says otherwise. In an OpenMP build (PELE_ENABLE_OPENMP, not a GPU
# one) with PELE_OMP_THREADS set, each rank runs that many threads
# (OMP_NUM_THREADS), PELE_NP is 4 / PELE_OMP_THREADS but at least 2 (so
# that the ranks check still compares 1 rank with several), and ctest counts
# ranks x threads processors; Open MPI's binding of ranks to cores is turned
# off, so that a rank's threads do not share one core (other MPIs: bind
# through MPIEXEC_PREFLAGS). Without PELE_OMP_THREADS, OpenMP builds run as
# the others do, with OMP_NUM_THREADS from the environment. In a checked build
# (Support/testing/checked.cmake, PELE_SANITIZERS) the sanitizers' run-time
# options are set: no leak check yet (AMReX, SUNDIALS and MPI keep memory to
# the end), and each UndefinedBehaviorSanitizer report with its stack; those
# in ASAN_OPTIONS and UBSAN_OPTIONS when ctest runs come after, and win. A
# WILL_FAIL test passes on any failure, a sanitizer's report included.

# PELE_SANITIZERS without the sanitizers in the flags: checked.cmake given to
# a build directory whose cache already had the flags
if(PELE_SANITIZERS AND NOT CMAKE_CXX_FLAGS MATCHES "-fsanitize=")
  message(FATAL_ERROR "PELE_SANITIZERS is on, but CMAKE_CXX_FLAGS has no "
    "-fsanitize: configure with Support/testing/checked.cmake in a new build "
    "directory, or with cmake --fresh")
endif()

# OpenMP threads per rank in the tests: PELE_OMP_THREADS in an OpenMP CPU
# build that sets it, else 0 (the test sets none).
set(PELE_OMP_THREADS "" CACHE STRING "OpenMP threads per MPI rank in the tests (OpenMP builds; empty: from the environment)")
if(PELE_ENABLE_OPENMP AND NOT PELE_OMP_THREADS STREQUAL ""
   AND NOT PELE_OMP_THREADS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "PELE_OMP_THREADS is a positive integer, not '${PELE_OMP_THREADS}'")
endif()
function(_pele_threads out)
  if(PELE_ENABLE_OPENMP AND NOT PELE_OMP_THREADS STREQUAL ""
     AND NOT (PELE_ENABLE_CUDA OR PELE_ENABLE_HIP OR PELE_ENABLE_SYCL))
    set(${out} ${PELE_OMP_THREADS} PARENT_SCOPE)
  else()
    set(${out} 0 PARENT_SCOPE)
  endif()
endfunction()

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
      # About 4 cores a test, ranks x threads, but 2 ranks at least: the
      # ranks check compares 1 rank with PELE_NP
      set(ranks 4)
      _pele_threads(threads)
      if(threads GREATER 0)
        math(EXPR ranks "4 / ${threads}")
        if(ranks LESS 2)
          set(ranks 2)
        endif()
      endif()
    endif()
  endif()
  set(${out_np} ${ranks} PARENT_SCOPE)
  set(${out_mpi} "${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}" PARENT_SCOPE)
endfunction()

# AMReX's run-time options for FPE traps, as a list: the traps when
# PELE_ENABLE_FPE_TRAP_FOR_TESTS is on and the code is built for them (not
# on macOS). Public, for a code's own tests; call it after adding AMReX.
#
# Optimized code may evaluate both sides of a guarded expression
# (b > 0 ? a/b : 0) in vector lanes whose results it then discards: GCC with
# -fno-trapping-math (AMReX's default in non-Debug GCC builds since AMReX
# 26.12) and Clang always. The FP exceptions that raises change no result,
# but traps report them, and no rewrite of the guard prevents it
# (AMReX-Codes/amrex#6309). AMReX built with AMReX_TESTING compiles for
# trapping instead (GCC without -fno-trapping-math, Clang's C++ with
# -ffp-exception-behavior=maytrap, not its C: SUNDIALS), and fills new
# FABs with signalling NaN, which the traps catch when read unset; CI's
# tests build it so. GCC Debug builds are safe as they are. Otherwise the
# tests run without traps, and configure says so once.
function(pele_fpe_options out)
  get_property(opts GLOBAL PROPERTY PELE_TESTING_FPE_OPTIONS)
  if(NOT opts)
    set(built OFF)
    if(TARGET amrex)
      # Built here: AMReX links Flags_FP_EXCEPTIONS exactly when built for
      # traps (AMReX_TESTING, or AMReX_FPE, which the Pele codes keep off)
      get_target_property(libs amrex LINK_LIBRARIES)
      if("${libs}" MATCHES "Flags_FP_EXCEPTIONS")
        set(built ON)
      elseif(AMReX_TESTING)
        message(FATAL_ERROR "pele_fpe_options: AMReX_TESTING is on, but amrex does not link "
          "Flags_FP_EXCEPTIONS: has AMReX changed how it builds for traps?")
      elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(built ON)
      endif()
    elseif(TARGET AMReX::amrex)
      # Installed: it exports AMReX_FPE, and its flags for trapping reach
      # the code's own sources with GCC only
      if(AMReX_FPE AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(built ON)
      endif()
    else()
      message(FATAL_ERROR "pele_fpe_options: call it after adding AMReX")
    endif()
    set(opts amrex.signal_handling=0)
    if(PELE_ENABLE_FPE_TRAP_FOR_TESTS AND NOT APPLE)
      if(built)
        set(opts amrex.signal_handling=1 amrex.fpe_trap_invalid=1 amrex.fpe_trap_zero=1
                 amrex.fpe_trap_overflow=1)
      else()
        message(STATUS "FPE traps in the tests: off, AMReX is not built for them "
          "(configure with -DAMReX_TESTING=ON)")
      endif()
    endif()
    set_property(GLOBAL PROPERTY PELE_TESTING_FPE_OPTIONS "${opts}")
  endif()
  set(${out} ${opts} PARENT_SCOPE)
endfunction()

# Registers a test: bash runs cmd in dir.
function(_pele_register name cmd dir np labels logs timeout cost no_ci will_fail)
  if(no_ci)
    list(APPEND labels no-ci)
  endif()
  list(REMOVE_DUPLICATES labels)
  add_test(NAME ${name} COMMAND bash -c "${cmd}")
  # ctest's processors: every rank's threads
  _pele_threads(threads)
  set(procs ${np})
  if(threads GREATER 0)
    math(EXPR procs "${np} * ${threads}")
  endif()
  set_tests_properties(${name} PROPERTIES
    TIMEOUT ${timeout} PROCESSORS ${procs} WORKING_DIRECTORY ${dir}
    LABELS "${labels}" ATTACHED_FILES "${logs}")
  if(threads GREATER 0)
    # The threads, and no binding of ranks to cores: Open MPI binds each of
    # 2 or fewer ranks to a core, where its threads would share that core
    # (OMPI_MCA_: Open MPI 4, PRTE_MCA_: Open MPI 5)
    set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT_MODIFICATION
                 OMP_NUM_THREADS=set:${threads}
                 OMPI_MCA_hwloc_base_binding_policy=set:none
                 PRTE_MCA_hwloc_default_binding_policy=set:none)
  endif()
  if(cost)
    set_tests_properties(${name} PROPERTIES COST ${cost})
  endif()
  if(will_fail)
    set_tests_properties(${name} PROPERTIES WILL_FAIL TRUE)
  endif()
  if(PELE_SANITIZERS)
    set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT_MODIFICATION
                 ASAN_OPTIONS=string_prepend:detect_leaks=0:
                 UBSAN_OPTIONS=string_prepend:print_stacktrace=1:)
  endif()
endfunction()

# A list as shell words, each single-quoted, for the bash -c command: values
# with spaces or parentheses ("I_R(*)", "amr.n_cell=16 16") reach the
# program as they are.
function(_pele_sh out)
  set(words "")
  foreach(w IN LISTS ARGN)
    string(REPLACE "'" "'\\''" w "${w}")
    list(APPEND words "'${w}'")
  endforeach()
  list(JOIN words " " s)
  set(${out} "${s}" PARENT_SCOPE)
endfunction()

# n as 5 digits, as AMReX names plot files and checkpoints (plt00010).
function(_pele_pad5 out n)
  string(LENGTH "0000${n}" len)
  math(EXPR start "${len} - 5")
  string(SUBSTRING "0000${n}" ${start} 5 s)
  set(${out} ${s} PARENT_SCOPE)
endfunction()

# Field lists: an unquoted Y(*) reaches CMake as Y ( * ).
function(_pele_check_fields context)
  foreach(f IN LISTS ARGN)
    if(f MATCHES "^[()]$")
      message(FATAL_ERROR "${context}: quote a field with parentheses (\"Y(*)\"): "
                          "CMake splits it into separate arguments")
    endif()
  endforeach()
endfunction()

# A symbolic link to a file or directory, or a copy where links fail.
function(_pele_link from to)
  get_filename_component(d ${to} DIRECTORY)
  file(MAKE_DIRECTORY ${d})
  file(REMOVE_RECURSE ${to})
  file(CREATE_LINK ${from} ${to} SYMBOLIC RESULT rc)  # RESULT: no error here
  if(NOT IS_SYMLINK ${to})
    file(COPY ${from} DESTINATION ${d})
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
  pele_fpe_options(fpe)
  _pele_sh(args ${T_INPUT} ${T_ARGS} ${fpe})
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
  _pele_check_fields(pele_testing_setup ${PTS_BOUNDS_FIELDS} ${PTS_CONSERVED} ${PTS_RANKS_IGNORE})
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

  # Gold files, as both codes had them.
  set(golds_layout ${CMAKE_SYSTEM_NAME}/${CMAKE_CXX_COMPILER_ID}/${CMAKE_CXX_COMPILER_VERSION})
  if(PELE_ENABLE_FCOMPARE_FOR_TESTS)
    if(NOT EXISTS "${PELE_REFERENCE_GOLDS_DIRECTORY}")
      message(FATAL_ERROR "To compare with gold files, PELE_REFERENCE_GOLDS_DIRECTORY must be set and exist")
    endif()
    set(PELE_TESTING_GOLDS_IN ${PELE_REFERENCE_GOLDS_DIRECTORY}/${golds_layout} PARENT_SCOPE)
  endif()
  if(PELE_SAVE_GOLDS)
    if(NOT EXISTS "${PELE_SAVED_GOLDS_DIRECTORY}")
      message(FATAL_ERROR "To save gold files, PELE_SAVED_GOLDS_DIRECTORY must be set and exist")
    endif()
    set(PELE_TESTING_GOLDS_OUT ${PELE_SAVED_GOLDS_DIRECTORY}/${golds_layout} PARENT_SCOPE)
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

# An adapter option list with @KEY@ replaced, e.g. _pele_subst(x "${PLOT}"
# PREFIX plt INT 10), as shell words.
function(_pele_subst out template)
  set(s "${template}")
  set(i 2)
  while(i LESS ARGC)
    math(EXPR j "${i} + 1")
    string(REPLACE "@${ARGV${i}}@" "${ARGV${j}}" s "${s}")
    math(EXPR i "${i} + 2")
  endwhile()
  _pele_sh(s ${s})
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
    list(JOIN existing " " diags)
    string(STRIP "${diags} pele_summary" diags)
    set(s ${p}.diagnostics=${diags} ${d}.type=DiagSummary ${d}.int=1 ${d}.file=${file})
    foreach(k integrals extrema norms)
      if(${k})
        list(REMOVE_DUPLICATES ${k})
        list(JOIN ${k} " " v)
        list(APPEND s "${d}.${k}=${v}")
      endif()
    endforeach()
    _pele_sh(s ${s})
  endif()
  set(${out} "${s}" PARENT_SCOPE)
endfunction()

# One run of a case, in bash: [mpi] exe input options 2>&1 | tee log. The
# options in ParmParse order (the last value of a key wins): the adapter's
# (opts), the run's own (extra: steps, plot files, checkpoints), the case's
# OPTIONS, then the summary, whose diagnostics list must keep pele_summary.
# Reads exe, input, opts and case_opts from the caller.
function(_pele_run out mpi extra summary log)
  set(${out} "${mpi} ${exe} ${MPIEXEC_POSTFLAGS} ${input} ${opts} ${extra} ${case_opts} ${summary} 2>&1 | tee ${log}"
      PARENT_SCOPE)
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
#   [EXTRA_FILES ...] [LABELS ...] [COST <s>]
#   [NO_GOLDS]            no gold files for this case (e.g. HDF5 plot files,
#                         which fcompare does not read)
#   [NO_CI] [WILL_FAIL])
# A case whose input sets <prefix>.diagnostics keeps them: pele_summary is
# added to that list (set them in the input, not in OPTIONS). order is a case
# of its own: its runs replace the regression run the other checks read.
function(pele_add_case)
  set(flags NO_GOLDS NO_CI WILL_FAIL)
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
    message(FATAL_ERROR "pele_add_case(${C_NAME}): order is a case of its own: register the "
                        "other checks as another case on the same input")
  endif()
  _pele_check_fields("pele_add_case(${C_NAME})" ${C_QUANTITIES} ${C_ORDER_VARS})
  set(src ${CMAKE_SOURCE_DIR}/Exec/${C_EXEC_GROUP}/${C_EXE_DIR})
  set(dir ${CMAKE_BINARY_DIR}/Exec/${C_EXEC_GROUP}/${C_EXE_DIR}/${C_NAME})
  set(exe ${CMAKE_BINARY_DIR}/Exec/${C_EXEC_GROUP}/${C_EXE_DIR}/${PROJECT_NAME}-${C_EXE_DIR})
  set(checks_py "${PELE_TESTING_PYTHON} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/pele_checks.py")
  set(N ${PELE_TESTING_STEPS})
  _pele_pad5(N5 ${N})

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

  # The case's files, linked into its directory: its input, *.dat, *.py,
  # *.stl and *.values next to it, and EXTRA_FILES.
  file(GLOB case_files RELATIVE ${src} "${src}/*.dat" "${src}/*.py" "${src}/*.stl" "${src}/*.values")
  foreach(f IN LISTS C_EXTRA_FILES)
    if(NOT EXISTS ${src}/${f})
      message(FATAL_ERROR "pele_add_case(${C_NAME}): EXTRA_FILES entry ${src}/${f} not found")
    endif()
  endforeach()
  set(run_files ${C_INPUT} ${case_files} ${C_EXTRA_FILES})
  list(REMOVE_DUPLICATES run_files)
  foreach(f IN LISTS run_files)
    _pele_link(${src}/${f} ${dir}/${f})
  endforeach()

  # Run-time options, as shell words (_pele_run puts them in order).
  set(input ${C_INPUT})
  pele_fpe_options(fpe)
  set(o ${PELE_TESTING_RUNTIME_OPTIONS} ${fpe})
  if("conservation" IN_LIST C_CHECKS AND C_DOMAIN STREQUAL "open")
    list(APPEND o ${PELE_TESTING_OPEN_BUDGET_OPTIONS})
  endif()
  _pele_sh(opts ${o})
  _pele_sh(case_opts ${C_OPTIONS})
  _pele_subst(noplot "${PELE_TESTING_NO_PLOT_OPTIONS}")
  _pele_sh(steps ${PELE_TESTING_MAX_STEP_KEY}=${N})
  set(golds OFF)
  if((PELE_ENABLE_FCOMPARE_FOR_TESTS OR PELE_SAVE_GOLDS) AND NOT C_NO_GOLDS)
    set(golds ON)
  endif()

  if("order" IN_LIST C_CHECKS)
    # Order of accuracy: one run per resolution, in <n>/ with links to the
    # case's files, so that relative paths in the input work.
    list(LENGTH C_RESOLUTIONS nres)
    if(nres LESS 2)
      message(FATAL_ERROR "pele_add_case(${C_NAME}): the order check needs two or more RESOLUTIONS")
    endif()
    if(C_ORDER_PAIRS AND NOT C_ORDER_PAIRS MATCHES "^(all|finest)$")
      message(FATAL_ERROR "pele_add_case(${C_NAME}): ORDER_PAIRS is all or finest")
    endif()
    set(by_fcompare OFF)
    if(PELE_TESTING_ORDER_SOURCE STREQUAL "fcompare")
      set(by_fcompare ON)
      _pele_fcompare(fcompare)
    endif()
    _pele_sh(order_opts ${C_ORDER_OPTIONS})
    string(APPEND case_opts " ${order_opts}")
    set(cmd "set -o pipefail")
    set(logs "")
    foreach(n IN LISTS C_RESOLUTIONS)
      foreach(f IN LISTS run_files)
        _pele_link(${dir}/${f} ${dir}/${n}/${f})
      endforeach()
      set(cells ${n})
      foreach(d RANGE 2 ${PELE_DIM})
        string(APPEND cells " ${n}")
      endforeach()
      _pele_sh(extra "${PELE_TESTING_NCELL_KEY}=${cells}")
      # fcompare: the first and the last plot file (written at the end).
      if(by_fcompare)
        _pele_subst(plot "${PELE_TESTING_PLOT_OPTIONS}" PREFIX ../plt_${n}_ INT 100000000)
      else()
        set(plot "${noplot}")
      endif()
      _pele_run(run "${PELE_TESTING_MPI}" "${extra} ${plot}" "${summary}" ${C_NAME}-${n}.log)
      # A rerun's outputs would be kept as *.old.*: remove them first.
      string(APPEND cmd " && (cd ${n} && rm -rf pele_summary.csv temporals plt* chk* ../plt_${n}_* && ${run})")
      list(APPEND logs ${dir}/${n}/${C_NAME}-${n}.log)
    endforeach()
    list(JOIN C_RESOLUTIONS " " r)
    if(by_fcompare)
      set(oopts "--fcompare ${fcompare} --plotfiles plt_{n}_")
    else()
      set(oopts "--summary-root .")
    endif()
    string(APPEND oopts " --resolutions ${r} --norm ${C_ORDER_NORM}")
    if(C_ORDER_EXPECTED)
      string(APPEND oopts " --expected ${C_ORDER_EXPECTED}")
    endif()
    if(C_ORDER_TOL)
      string(APPEND oopts " --tol ${C_ORDER_TOL}")
    endif()
    if(C_ORDER_PAIRS)
      string(APPEND oopts " --pairs ${C_ORDER_PAIRS}")
    endif()
    if(C_ORDER_VARS)
      _pele_sh(v ${C_ORDER_VARS})
      string(APPEND oopts " --vars ${v}")
    endif()
    string(APPEND cmd " && ${checks_py} order ${oopts}")
    set(labels verification ${C_LABELS})
  else()
    # The regression run: STEPS steps, with a plot file at the end when a
    # check compares plot files, and the checkpoint the restart check
    # restarts from.
    set(compares OFF)
    if("restart" IN_LIST C_CHECKS OR "ranks" IN_LIST C_CHECKS)
      set(compares ON)
    endif()
    set(fcompare "")
    if(compares OR (PELE_ENABLE_FCOMPARE_FOR_TESTS AND golds))
      _pele_fcompare(fcompare)
    endif()
    if(golds OR compares)
      _pele_subst(plot "${PELE_TESTING_PLOT_OPTIONS}" PREFIX plt INT ${N})
    else()
      set(plot "${noplot}")
    endif()
    if("restart" IN_LIST C_CHECKS)
      if(NOT C_RESTART_STEP)
        message(FATAL_ERROR "pele_add_case(${C_NAME}): the restart check needs RESTART_STEP")
      endif()
      _pele_subst(chk "${PELE_TESTING_CHECKPOINT_OPTIONS}" STEP ${C_RESTART_STEP})
      string(APPEND plot " ${chk}")
    endif()
    _pele_run(run "${PELE_TESTING_MPI}" "${steps} ${plot}" "${summary}" ${C_NAME}.log)
    set(cmd "set -o pipefail && rm -rf temporals plt* chk* one* rst* pele_summary*.csv && ${run}")
    set(logs ${dir}/${C_NAME}.log)

    # Gold files of the final plot file.
    if(golds AND PELE_SAVE_GOLDS)
      file(MAKE_DIRECTORY ${PELE_TESTING_GOLDS_OUT}/${C_EXE_DIR}/${C_NAME})
      string(APPEND cmd " && cp -R plt${N5} ${PELE_TESTING_GOLDS_OUT}/${C_EXE_DIR}/${C_NAME}/")
    endif()
    if(golds AND PELE_ENABLE_FCOMPARE_FOR_TESTS)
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
        _pele_sh(q ${C_QUANTITIES})
        string(APPEND cmd " && ${checks_py} conservation ${from} --domain ${C_DOMAIN} --quantities ${q}")
        if(C_RTOL)
          string(APPEND cmd " --rtol ${C_RTOL}")
        endif()
        if(C_ATOL)
          string(APPEND cmd " --atol ${C_ATOL}")
        endif()
        list(APPEND labels verification)
      elseif(check STREQUAL "bounds")
        string(APPEND cmd " && ${checks_py} bounds --summary pele_summary.csv")
      elseif(check STREQUAL "value")
        string(APPEND cmd " && ${checks_py} value --summary pele_summary.csv --values ${C_VALUES}")
        list(APPEND labels verification)
      elseif(check STREQUAL "restart")
        # From the regression run's checkpoint to STEPS, with its own
        # summary file (the restart appends to it).
        _pele_pad5(R5 ${C_RESTART_STEP})
        _pele_subst(rst "${PELE_TESTING_RESTART_OPTIONS}" CHECKPOINT chk${R5})
        _pele_subst(rplot "${PELE_TESTING_PLOT_OPTIONS}" PREFIX rst INT ${N})
        _pele_summary(rsum pele_summary_rst "${existing}" "${integrals}" "${extrema}" "${norms}")
        _pele_run(run "${PELE_TESTING_MPI}" "${steps} ${rst} ${rplot}" "${rsum}" ${C_NAME}.restart.log)
        string(APPEND cmd " && ${run} && ${checks_py} compare plt${N5} rst${N5} --fcompare ${fcompare}")
        if(summary)
          string(APPEND cmd " && ${checks_py} compare-summary pele_summary.csv pele_summary_rst.csv")
        endif()
        list(APPEND logs ${dir}/${C_NAME}.restart.log)
      elseif(check STREQUAL "ranks" AND PELE_NP GREATER 1)
        if(NOT C_RANKS_TOL)
          set(C_RANKS_TOL 1e-10)
        endif()
        set(ignore "")
        if(PELE_TESTING_RANKS_IGNORE)
          _pele_sh(ignore ${PELE_TESTING_RANKS_IGNORE})
          set(ignore " --ignore ${ignore}")
        endif()
        _pele_subst(oplot "${PELE_TESTING_PLOT_OPTIONS}" PREFIX one INT ${N})
        _pele_summary(osum pele_summary_one "${existing}" "${integrals}" "${extrema}" "${norms}")
        _pele_run(run "${PELE_TESTING_MPI1}" "${steps} ${oplot}" "${osum}" ${C_NAME}.ranks.log)
        string(APPEND cmd " && ${run}"
          " && ${checks_py} compare plt${N5} one${N5} --fcompare ${fcompare} --rtol ${C_RANKS_TOL}${ignore}")
        if(summary)
          string(APPEND cmd " && ${checks_py} compare-summary pele_summary.csv pele_summary_one.csv --rtol ${C_RANKS_TOL}${ignore}")
        endif()
        list(APPEND logs ${dir}/${C_NAME}.ranks.log)
      elseif(check STREQUAL "script")
        if(NOT C_CHECK_SCRIPT)
          message(FATAL_ERROR "pele_add_case(${C_NAME}): the script check needs CHECK_SCRIPT")
        endif()
        string(APPEND cmd " && ${PELE_TESTING_PYTHON} -m pytest -q ${dir}/${C_CHECK_SCRIPT}")
        list(APPEND labels verification)
      endif()
    endforeach()
  endif()

  _pele_register(${C_NAME} "${cmd}" ${dir} ${PELE_NP} "${labels}" "${logs}" 18000 "${C_COST}"
                 ${C_NO_CI} ${C_WILL_FAIL})
endfunction()
