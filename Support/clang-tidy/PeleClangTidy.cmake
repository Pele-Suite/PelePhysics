# clang-tidy for a Pele target in a CMake build: the checks of PelePhysics'
# generated .clang-tidy (AMReX's plus pele-checks.txt) and the header filters
# of CI. In PeleC or PeleLMeX:
#
#   include(${PELE_PHYSICS_HOME}/Support/clang-tidy/PeleClangTidy.cmake)
#   pele_clang_tidy(<target>)    # when CLANG_TIDY_EXE is set
#
# CI does not build with it: it checks only what changed (see
# .github/actions/setup-clang-tidy), which a build through CXX_CLANG_TIDY
# cannot. A CMake build also checks AMReX's SUNDIALS bindings, which the
# PelePhysics library compiles; CI leaves them out.

function(pele_clang_tidy target)
  if(NOT CLANG_TIDY_EXE)
    return()
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/pele_clang_tidy.py
            args --format cmake
    OUTPUT_VARIABLE args
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_EXE};${args}")
endfunction()
