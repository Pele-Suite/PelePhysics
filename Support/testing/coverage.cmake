# A coverage build (gcc, gcov): cmake -C <this file> -B build [options], then
# build, run the tests, and read the coverage with gcovr, e.g.
#   gcovr -r . --object-directory build --filter 'Source/' \
#     --gcov-exclude-directories '.*/CMakeFiles/[0-9.]+/.*' \
#     --merge-mode-functions=separate --txt-summary
# (CMake's compiler checks are built with these flags too; a header's
# function is on other lines in other configurations' builds). Shared by
# PelePhysics, PeleC and PeleLMeX. Options given with -D override these;
# CFLAGS, CXXFLAGS and LDFLAGS from the environment are kept. An initial
# cache sets only what the cache does not have yet: use a new build
# directory, or cmake --fresh.

# -O0, so that the lines map to code
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
set(CMAKE_C_FLAGS_RELEASE "-O0 -DNDEBUG" CACHE STRING "C flags of Release builds")
set(CMAKE_CXX_FLAGS_RELEASE "-O0 -DNDEBUG" CACHE STRING "C++ flags of Release builds")
# -fprofile-abs-path: with ccache (CCACHE_BASEDIR) the compiles see relative
# paths, which gcov could not resolve from the build directory
set(CMAKE_C_FLAGS "$ENV{CFLAGS} --coverage -fprofile-abs-path" CACHE STRING "C flags")
set(CMAKE_CXX_FLAGS "$ENV{CXXFLAGS} --coverage -fprofile-abs-path" CACHE STRING "C++ flags")
foreach(_pele_kind EXE SHARED MODULE)
  set(CMAKE_${_pele_kind}_LINKER_FLAGS "$ENV{LDFLAGS} --coverage" CACHE STRING "Linker flags")
endforeach()
unset(_pele_kind)
