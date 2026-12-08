# A coverage build (gcc, gcov): cmake -C <this file> -B build [options], then
# build, run the tests, and read the coverage with gcovr, e.g.
#   gcovr -r . --object-directory build --filter 'Source/' \
#     --gcov-exclude-directories '.*/CMakeFiles/[0-9.]+/.*' \
#     --merge-mode-functions=separate --txt-summary
# (CMake's compiler checks are built with these flags too; a header's
# function is on other lines in other configurations' builds). Shared by
# PelePhysics, PeleC and PeleLMeX. Options given with -D override these.

# -O0, so that the lines map to code
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
set(CMAKE_C_FLAGS_RELEASE "-O0 -DNDEBUG" CACHE STRING "C flags of Release builds")
set(CMAKE_CXX_FLAGS_RELEASE "-O0 -DNDEBUG" CACHE STRING "C++ flags of Release builds")
# -fprofile-abs-path: with ccache (CCACHE_BASEDIR) the compiles see relative
# paths, which gcov could not resolve from the build directory
set(CMAKE_C_FLAGS "--coverage -fprofile-abs-path" CACHE STRING "C flags")
set(CMAKE_CXX_FLAGS "--coverage -fprofile-abs-path" CACHE STRING "C++ flags")
set(CMAKE_EXE_LINKER_FLAGS "--coverage" CACHE STRING "Linker flags")
