# Radiation unit tests, built and run by PelePhysics' CMake and PeleLMeX's
# (add_subdirectory). Each test's Checker sets its exit code.
include(${CMAKE_CURRENT_LIST_DIR}/../../../Support/testing/PeleTesting.cmake)

file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/kpDB" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/")

function(add_test_rad TEST_NAME)
  add_executable(${TEST_NAME}.exe tst${TEST_NAME}.cpp)
  target_link_libraries(${TEST_NAME}.exe PRIVATE AMReX::amrex)
  # The area its tests are labelled with (PelePhysics' CI summary groups by it)
  set_target_properties(${TEST_NAME}.exe PROPERTIES PELE_TEST_AREAS radiation)
  target_include_directories(${TEST_NAME}.exe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../Source/Radiation)
  target_include_directories(${TEST_NAME}.exe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  if(PELE_ENABLE_CUDA)
    setup_target_for_cuda_compilation(${TEST_NAME}.exe)
  endif()
  # In PelePhysics' covering set (pele_cover in Testing/Exec/CMakeLists.txt,
  # which PeleLMeX, also including this file, does not have): one source each
  set_property(GLOBAL APPEND PROPERTY PELE_COVERING_SET ${TEST_NAME}.exe)

  set(inputs ${CMAKE_CURRENT_SOURCE_DIR}/inputs/inputs.tst${TEST_NAME})
  pele_add_test(NAME ${TEST_NAME} COMMAND $<TARGET_FILE:${TEST_NAME}.exe>
                INPUT ${inputs} RANKS 2 LABELS regression radiation)
  if(EXISTS ${inputs}LevbyLev)
    pele_add_test(NAME ${TEST_NAME}_LevbyLev COMMAND $<TARGET_FILE:${TEST_NAME}.exe>
                  INPUT ${inputs}LevbyLev RANKS 2 LABELS regression radiation)
  endif()
endfunction()

if(PELE_ENABLE_EB)
  add_test_rad(POneSingleEB)
  add_test_rad(POneMultiEB)
else()
  add_test_rad(RadProps)
  add_test_rad(RadCoupling)
  add_test_rad(POneSingle)
  add_test_rad(POneSingleAF)
  add_test_rad(POneMultiAF)
endif()
if(PELE_DIM GREATER 2)
  add_test_rad(POneMulti)
endif()
