add_executable(mllm-dory2-runner main.cpp)
target_link_libraries(mllm-dory2-runner PRIVATE MllmRT MllmCPUBackend)
target_include_directories(mllm-dory2-runner PRIVATE ${MLLM_INCLUDE_DIR})
