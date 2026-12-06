# The configuration that the clang-tidy CI jobs check (setup-clang-tidy and
# run-clang-tidy): cmake -C <this file> -B... <PeleC or PeleLMeX>, plus the
# caller's options. A -D on the command line overrides a value here. Nothing
# is built: clang-tidy runs on the exported compile commands, whose headers
# the configure step generates.

set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "")
set(CMAKE_C_COMPILER clang CACHE STRING "")
set(CMAKE_CXX_COMPILER clang++ CACHE STRING "")
# Debug, so that clang-tidy also sees the code that NDEBUG removes: AMReX's
# assertions (AMREX_ASSERT) and the AMREX_DEBUG and !NDEBUG blocks.
set(CMAKE_BUILD_TYPE Debug CACHE STRING "")
set(CMAKE_C_FLAGS_DEBUG "-O0" CACHE STRING "")
set(CMAKE_CXX_FLAGS_DEBUG "-O0" CACHE STRING "")
# A database entry is the hash of the unit's preprocessed source (clang -E
# -C, with the compile's arguments), in which a macro definition leaves no
# trace unless it is used: a new or changed but unused macro (a
# bugprone-macro-parentheses case) would match an old entry. -dD keeps the
# #define lines in the -E output. (It belongs in mmclt's hashing, which
# AMReX's own database lacks too: drop it here once mmclt has it.)
set(CMAKE_CXX_FLAGS "-dD" CACHE STRING "")
# SUNDIALS writes its configure time into sundials_config.h (SUN_JOB_ID,
# SUN_JOB_START_TIME) unless these are set, which would change every unit's
# hash on every configure. Set here, they hold for this configure (SUNDIALS is
# a subdirectory of the PeleC and PeleLMeX builds); a later re-configure
# without -C needs them in the environment. Non-zero: SUNDIALS tests them
# with if($ENV{...}), and 0 is false.
set(ENV{CI_JOB_ID} 1)
set(ENV{CI_JOB_STARTED_AT} 1)
# PeleC and PeleLMeX write their git hashes into a generated header
# (CMake/SetGitHashInfo.cmake), which would change the hash of every unit
# that includes it on every commit. With a Git that fails, it holds
# "unknown". (Not CMAKE_DISABLE_FIND_PACKAGE_Git: AMReX's version check
# tests ${GIT_FOUND} unquoted, which an unset GIT_FOUND breaks; it runs
# `git` itself, not GIT_EXECUTABLE.)
set(GIT_EXECUTABLE /usr/bin/false CACHE FILEPATH "")
set(PELE_ENABLE_MPI OFF CACHE BOOL "")
set(PELE_ENABLE_FCOMPARE_FOR_TESTS OFF CACHE BOOL "")
