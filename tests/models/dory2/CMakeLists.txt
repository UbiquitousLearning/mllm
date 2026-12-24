add_executable(Mllm-Test-Dory2-Model Dory2ModelTest.cpp)
target_link_libraries(Mllm-Test-Dory2-Model PRIVATE gtest_main MllmCPUBackend)
target_include_directories(Mllm-Test-Dory2-Model PRIVATE ${MLLM_INCLUDE_DIR})

add_test(NAME Dory2ModelFocused COMMAND Mllm-Test-Dory2-Model)
set_tests_properties(Dory2ModelFocused PROPERTIES LABELS dory2)
