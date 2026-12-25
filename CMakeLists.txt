cmake_minimum_required(VERSION 3.28)
project(sampler LANGUAGES CXX CUDA)

# Batched dynamic_domain Monte Carlo for one NVIDIA GPU: OmpSupport offload (Clang) plus CUDA.
option(MC_COMPLEX "complex-valued wavefunctions" OFF)
set(GPU_ARCH "sm_80" CACHE STRING "offload architecture")
set(HOST_ARCH "x86-64-v3" CACHE STRING "-march of the host code")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(LibXml2 REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C)
find_package(Boost REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_library(FFTW3_LIBRARY fftw3 REQUIRED)
find_package(CUDAToolkit REQUIRED)

file(GLOB_RECURSE HOST_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/src/*.cpp)
file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/src/*.cu)
if(MC_COMPLEX)
  list(FILTER HOST_SOURCES EXCLUDE REGEX "/(SplineComplexToReal|SplineRealToReal|CuspCorrectedOrbitalSet|KinkRepairConstruction|SoaCuspPatch)\\.cpp$")
else()
  list(FILTER HOST_SOURCES EXCLUDE REGEX "/(SplineComplexComplex|SpinMixOrbitalSet|LinCombSpinorBuilder|UsplineSpinorSetBuilder)\\.cpp$")
endif()

add_library(device_kernels STATIC ${CUDA_SOURCES})
add_executable(sampler ${HOST_SOURCES})

foreach(tgt device_kernels sampler)
  target_include_directories(${tgt} PRIVATE src src/Backends src/Backends/CpuBackend src/Collections src/MiscTools src/io
    src/SpatialSets src/MathKernels src/MCWaveFunctions src/MCHamiltonians src/Measurements src/MCDrivers)
  target_include_directories(${tgt} SYSTEM PRIVATE ${Boost_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS} ${LIBXML2_INCLUDE_DIRS})
  target_compile_definitions(${tgt} PRIVATE restrict=__restrict__ ADD_
    $<IF:$<BOOL:${MC_COMPLEX}>,MC_COMPLEX,OMP_SKIP_CPLX_REDUCE>)
endforeach()

target_compile_options(device_kernels PRIVATE --generate-code=arch=compute_80,code=${GPU_ARCH})
target_compile_options(sampler PRIVATE -march=${HOST_ARCH} -fopenmp --offload-arch=${GPU_ARCH} -fopenmp-assume-no-thread-state
  -fopenmp-assume-no-nested-parallelism -fstrict-aliasing -Wno-unknown-cuda-version -Wno-linker-warnings)
target_link_options(sampler PRIVATE -fopenmp --offload-arch=${GPU_ARCH})
target_link_libraries(sampler PRIVATE device_kernels CUDA::cublas CUDA::cusolver CUDA::cudart LibXml2::LibXml2
  ${HDF5_LIBRARIES} ${FFTW3_LIBRARY} ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
