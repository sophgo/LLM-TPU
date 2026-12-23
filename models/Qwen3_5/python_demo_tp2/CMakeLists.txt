cmake_minimum_required(VERSION 3.10)
project(qwen3_5_tp2)

set(CMAKE_CXX_STANDARD 17)

# The runtime must support both devices. On a board with one SoC chip and one
# PCIe chip, libbmrt must choose mmap or s2d per device at run time
# (bmrt_device_supports_mmap in tpu-runtime); an older SoC-mode build fails on
# the PCIe chip with "bmlib not support mmap in pcie mode". Another libsophon
# root can be given here:
#   cmake .. -DSOPHON_ROOT=/path/to/libsophon
if (NOT DEFINED SOPHON_ROOT)
    set(SOPHON_ROOT /opt/sophon/libsophon-current)
endif()
include_directories(${SOPHON_ROOT}/include)
link_directories(${SOPHON_ROOT}/lib)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
add_definitions(-fPIC -Wall -Werror)

# Python module used by pipeline.py
find_package(pybind11 REQUIRED CONFIG)
pybind11_add_module(chat chat.cpp)
target_link_libraries(chat PUBLIC bmrt bmlib)
install(TARGETS chat DESTINATION python)

# Standalone test that needs no Python. It includes chat.cpp itself.
add_executable(tp2_test tp2_test.cpp)
target_compile_definitions(tp2_test PRIVATE TP2_NO_PYBIND)
target_link_libraries(tp2_test PUBLIC bmrt bmlib)
