cmake_minimum_required(VERSION 3.20)
project(quant_regress_ort LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Path to extracted ONNX Runtime C++ SDK")
if(NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "ONNX Runtime headers not found at ${ORT_ROOT}/include. Run scripts/fetch_ort.sh first.")
endif()

add_library(qort_core STATIC
  src/sha256.cpp
  src/metrics.cpp
  src/json.cpp
  src/dataset.cpp
  src/ort_session.cpp
  src/jsonl_writer.cpp
)
target_include_directories(qort_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${ORT_ROOT}/include
)
target_link_directories(qort_core PUBLIC ${ORT_ROOT}/lib)
target_link_libraries(qort_core PUBLIC onnxruntime)

add_executable(quant-regress-ort src/cli_main.cpp)
target_link_libraries(quant-regress-ort PRIVATE qort_core)
set_target_properties(quant-regress-ort PROPERTIES
  BUILD_RPATH "${ORT_ROOT}/lib"
  INSTALL_RPATH "${ORT_ROOT}/lib"
)

enable_testing()
add_executable(qort_tests tests/test_core.cpp)
target_link_libraries(qort_tests PRIVATE qort_core)
set_target_properties(qort_tests PROPERTIES
  BUILD_RPATH "${ORT_ROOT}/lib"
)
add_test(NAME qort_tests COMMAND qort_tests)
