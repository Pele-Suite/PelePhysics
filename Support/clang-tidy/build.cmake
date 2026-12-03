# The build that the clang-tidy CI jobs check (setup-clang-tidy and
# run-clang-tidy): cmake -C <this file> -B... <PeleC or PeleLMeX>, plus the
# caller's options. A -D on the command line overrides a value here. ccache
# is the compiler launcher (setup-ccache); clang-tidy runs after the build,
# on the compile commands in the ccache log.

set(CMAKE_C_COMPILER clang CACHE STRING "")
set(CMAKE_CXX_COMPILER clang++ CACHE STRING "")
# Debug, so that clang-tidy also sees the code that NDEBUG removes: AMReX's
# assertions (AMREX_ASSERT) and the AMREX_DEBUG and !NDEBUG blocks. -O0
# without -g: clang-tidy only needs the compiler's frontend, the objects
# never run, and debug info would only make the ccache bigger.
set(CMAKE_BUILD_TYPE Debug CACHE STRING "")
set(CMAKE_C_FLAGS_DEBUG "-O0" CACHE STRING "")
set(CMAKE_CXX_FLAGS_DEBUG "-O0" CACHE STRING "")
# A database entry is the hash of the unit's preprocessed source (clang -E
# -C, with the compile's arguments), in which a macro definition leaves no
# trace unless it is used: a new or changed but unused macro (a
# bugprone-macro-parentheses case) would match an old entry. -dD keeps the
# #define lines in the -E output and is ignored when compiling. It relies on
# setup-ccache pinning SUNDIALS' configure time, which would otherwise change
# every unit's hash.
set(CMAKE_CXX_FLAGS "-dD" CACHE STRING "")
set(PELE_ENABLE_MPI OFF CACHE BOOL "")
set(PELE_ENABLE_FCOMPARE_FOR_TESTS OFF CACHE BOOL "")
