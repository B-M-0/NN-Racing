cmake_minimum_required(VERSION 3.15)
project(nn_racing CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Python COMPONENTS Interpreter Development REQUIRED)
add_subdirectory(extern/pybind11)

# Physics, sensing, network and evolution. Shared by the Python module and the
# standalone trainer.
add_library(nn_core STATIC
    src_cpp/matrix.cpp
    src_cpp/neural_net.cpp
    src_cpp/track.cpp
    src_cpp/car.cpp
    src_cpp/simulation.cpp
    src_cpp/trainer.cpp
)
target_include_directories(nn_core PUBLIC src_cpp)
set_property(TARGET nn_core PROPERTY POSITION_INDEPENDENT_CODE ON)

# matrix.cpp uses AVX2 + FMA intrinsics directly. clang-cl takes the MSVC
# branch; its /arch:AVX2 enables FMA as well.
if(MSVC)
  target_compile_options(nn_core PUBLIC /arch:AVX2)
else()
  target_compile_options(nn_core PUBLIC -mavx2 -mfma)
endif()

find_package(Threads REQUIRED)
target_link_libraries(nn_core PUBLIC Threads::Threads)

# "nn_engine" --> 'import nn_engine' in Python
pybind11_add_module(nn_engine src_cpp/binding.cpp)
target_link_libraries(nn_engine PRIVATE nn_core)

# Headless training driver
add_executable(train src_cpp/main.cpp)
target_link_libraries(train PRIVATE nn_core)

# Matrix scratch tests
add_executable(test_runner src_cpp/test.cpp)
target_link_libraries(test_runner PRIVATE nn_core)
