cmake_minimum_required(VERSION 3.18)
# H20 scoring GPU is compute capability 9.0. Override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 90)
endif()
# nvcc 12.0 rejects GCC 13. Use g++-12 when this machine has it; the H20 image's
# default g++ matches its nvcc, so leave the host compiler unset there.
if(NOT DEFINED CMAKE_CXX_COMPILER AND EXISTS "/usr/bin/g++-12")
  set(CMAKE_CXX_COMPILER "/usr/bin/g++-12")
endif()
if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND EXISTS "/usr/bin/g++-12")
  set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++-12")
endif()
project(StudentCNN LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(train main.cu)
target_compile_definitions(train PRIVATE COURSE_TRAIN=1)

add_executable(infer main.cu)
target_compile_definitions(infer PRIVATE COURSE_INFER=1)

set_target_properties(train infer PROPERTIES
  CUDA_STANDARD 17
  CXX_STANDARD 17
)
target_compile_options(train PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
target_compile_options(infer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
