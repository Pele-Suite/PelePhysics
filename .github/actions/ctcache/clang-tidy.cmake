# The clang-tidy builds' configure, shared by PelePhysics' Downstream-CI and
# PeleC's and PeleLMeX's CI: cmake -C "${CLANG_TIDY_CMAKE}" (set by the ctcache
# action) -B... <source>, plus any options of the caller's own. A -D on the
# command line overrides a value here. Deprecated, with the ctcache action.

set(CMAKE_C_COMPILER clang CACHE STRING "")
set(CMAKE_CXX_COMPILER clang++ CACHE STRING "")
# Debug, so that clang-tidy also sees the code that NDEBUG removes: AMReX's
# assertions (AMREX_ASSERT) and the AMREX_DEBUG and !NDEBUG blocks. -O0
# without -g: clang-tidy only needs the compiler's frontend, the objects
# never run, and debug info would only make the ccache bigger. (Optimising
# would also bring back a clang 18 crash: at -O3 its optimiser has failed
# with SIGSEGV on AMReX's EB STL sources.)
set(CMAKE_BUILD_TYPE Debug CACHE STRING "")
set(CMAKE_C_FLAGS_DEBUG "-O0" CACHE STRING "")
set(CMAKE_CXX_FLAGS_DEBUG "-O0" CACHE STRING "")
# clang-tidy-cache hashes the preprocessed source (-E -P -C), in which a
# macro definition leaves no trace unless it is used, so a new or changed but
# unused macro (a bugprone-macro-parentheses case) would hit a stale entry.
# -dD keeps the #define lines in the -E output and is ignored when compiling.
# It relies on setup-ccache pinning SUNDIALS' configure time, which would
# otherwise change every file's hash.
set(CMAKE_CXX_FLAGS "-dD" CACHE STRING "")
set(CMAKE_VERBOSE_MAKEFILE ON CACHE BOOL "")

find_program(CLANG_TIDY_PATH clang-tidy REQUIRED)
set(CLANG_TIDY_EXE "clang-tidy-cache;${CLANG_TIDY_PATH}" CACHE STRING "")
set(PELE_ENABLE_CLANG_TIDY ON CACHE BOOL "")
set(PELE_ENABLE_MPI OFF CACHE BOOL "")
set(PELE_ENABLE_FCOMPARE_FOR_TESTS OFF CACHE BOOL "")
