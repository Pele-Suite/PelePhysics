# A checked build: cmake -C <this file> -B build [options], then build and
# run the tests as usual. Every test then runs with
# - AddressSanitizer: out-of-bounds and use-after-free accesses (outside
#   AMReX's memory pools, whose blocks it sees whole: AMReX_BOUND_CHECK
#   covers the indexing within them);
# - UndefinedBehaviorSanitizer: e.g. an uninitialised bool, signed overflow,
#   misaligned access; a finding fails the test;
# - AMReX's assertions (AMReX_ASSERTIONS), Array4 index checks
#   (AMReX_BOUND_CHECK), and FABs filled with signalling NaN when made
#   (AMReX_TESTING), which the tests' FPE traps catch when read unset.
# The test harness (PeleTesting.cmake) sets the sanitizers' run-time options
# (PELE_SANITIZERS). gcc or clang. Shared by PelePhysics, PeleC and
# PeleLMeX. Options given with -D override these; CFLAGS, CXXFLAGS and
# LDFLAGS from the environment are kept. An initial cache sets only what the
# cache does not have yet: use a new build directory, or cmake --fresh.

set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
# -O1 -g: the sanitizers' reports name the lines, at a moderate cost
set(CMAKE_C_FLAGS_RELEASE "-O1 -g -DNDEBUG" CACHE STRING "C flags of Release builds")
set(CMAKE_CXX_FLAGS_RELEASE "-O1 -g -DNDEBUG" CACHE STRING "C++ flags of Release builds")
set(_pele_sanitize
    "-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined")
set(CMAKE_C_FLAGS "$ENV{CFLAGS} ${_pele_sanitize}" CACHE STRING "C flags")
set(CMAKE_CXX_FLAGS "$ENV{CXXFLAGS} ${_pele_sanitize}" CACHE STRING "C++ flags")
foreach(_pele_kind EXE SHARED MODULE)
  set(CMAKE_${_pele_kind}_LINKER_FLAGS "$ENV{LDFLAGS} ${_pele_sanitize}"
      CACHE STRING "Linker flags")
endforeach()
unset(_pele_kind)
unset(_pele_sanitize)
set(PELE_SANITIZERS ON CACHE BOOL "Built with AddressSanitizer and UndefinedBehaviorSanitizer")
set(AMReX_ASSERTIONS ON CACHE BOOL "Enable assertions")
set(AMReX_BOUND_CHECK ON CACHE BOOL "Enable bound checking in Array4 class")
set(AMReX_TESTING ON CACHE BOOL "Enable testing mode")
