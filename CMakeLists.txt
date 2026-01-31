cmake_minimum_required(VERSION 3.10)
project(cuda_video_pro LANGUAGES CXX CUDA)

# C++ and CUDA standards
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find required packages
find_package(CUDA REQUIRED)
find_package(OpenCV REQUIRED)

# CUDA architecture (adjust based on your GPU)
set(CMAKE_CUDA_ARCHITECTURES 35 50 60 70 75 80 86)

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
)

# Source files
set(CUDA_SOURCES
    src/main.cu
    src/video_processor.cu
    src/kernels.cu
    src/utils.cu
)

set(CPP_SOURCES
    src/cpu_filters.cpp
)

# Create executable
add_executable(cuda_video_pro ${CUDA_SOURCES} ${CPP_SOURCES})

# Link libraries
target_link_libraries(cuda_video_pro
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
)

# CUDA specific flags
set_target_properties(cuda_video_pro PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Enable optimizations for release builds
target_compile_options(cuda_video_pro PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

# Optional: Build tests
option(BUILD_TESTS "Build unit tests" ON)
if(BUILD_TESTS)
    enable_testing()

    add_executable(test_kernels tests/test_kernels.cu src/kernels.cu src/utils.cu)
    target_link_libraries(test_kernels ${CUDA_LIBRARIES})

    add_test(NAME KernelTests COMMAND test_kernels)
endif()

# Installation rules
install(TARGETS cuda_video_pro DESTINATION bin)

# Print configuration summary
message(STATUS "CUDA Version: ${CUDA_VERSION}")
message(STATUS "OpenCV Version: ${OpenCV_VERSION}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
