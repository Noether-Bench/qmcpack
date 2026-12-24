# Compile check of the module's sources for the GPU, with the flags of the full program.
# Two variants: real and complex wavefunctions. Nothing is linked or run, and no GPU is needed.
#
#   make -C build                  both variants
#   make -C build VARIANT=real     one variant
#   make -C build clean
#
# CLANGXX: Clang with NVPTX offload. NVCC: the CUDA compiler. DEPS_ROOT: prefix of HDF5, libxml2, FFTW, Boost.

ROOT := ..
VARIANT ?= real complex
CLANGXX ?= clang++
NVCC ?= nvcc

CUDAFLAGS_complex := -forward-unknown-to-host-compiler -ccbin=$(GCC_ROOT)/bin/g++ -DADD_ -DMC_COMPLEX -Drestrict=__restrict__ -I$(ROOT)/src -I$(ROOT)/src/Backends -I$(ROOT)/src/Backends/CpuBackend -I$(ROOT)/src/Collections -I$(ROOT)/src/MiscTools -I$(ROOT)/src/io -I$(ROOT)/src/SpatialSets -I$(ROOT)/src/MathKernels -I$(ROOT)/src/MCWaveFunctions -I$(ROOT)/src/MCHamiltonians -I$(ROOT)/src/Measurements -I$(ROOT)/src/MCDrivers -isystem $(DEPS_ROOT)/include -isystem $(DEPS_ROOT)/include/libxml2 -fmad=false -O3 -DNDEBUG -std=c++17 '--generate-code=arch=compute_52,code=[compute_52,sm_52]' -Xcompiler=-fPIC --generate-code=arch=compute_80,code=sm_80
CUDAFLAGS_real := -forward-unknown-to-host-compiler -ccbin=$(GCC_ROOT)/bin/g++ -DADD_ -DOMP_SKIP_CPLX_REDUCE -Drestrict=__restrict__ -I$(ROOT)/src -I$(ROOT)/src/Backends -I$(ROOT)/src/Backends/CpuBackend -I$(ROOT)/src/Collections -I$(ROOT)/src/MiscTools -I$(ROOT)/src/io -I$(ROOT)/src/SpatialSets -I$(ROOT)/src/MathKernels -I$(ROOT)/src/MCWaveFunctions -I$(ROOT)/src/MCHamiltonians -I$(ROOT)/src/Measurements -I$(ROOT)/src/MCDrivers -isystem $(DEPS_ROOT)/include -isystem $(DEPS_ROOT)/include/libxml2 -fmad=false -O3 -DNDEBUG -std=c++17 '--generate-code=arch=compute_52,code=[compute_52,sm_52]' -Xcompiler=-fPIC --generate-code=arch=compute_80,code=sm_80
CXXFLAGS_complex := -DADD_ -DMC_COMPLEX -Drestrict=__restrict__ -I$(ROOT)/src -I$(ROOT)/src/Backends -I$(ROOT)/src/Backends/CpuBackend -I$(ROOT)/src/Collections -I$(ROOT)/src/MiscTools -I$(ROOT)/src/io -I$(ROOT)/src/SpatialSets -I$(ROOT)/src/MathKernels -I$(ROOT)/src/MCWaveFunctions -I$(ROOT)/src/MCHamiltonians -I$(ROOT)/src/Measurements -I$(ROOT)/src/MCDrivers -isystem $(DEPS_ROOT)/include -isystem $(DEPS_ROOT)/include/libxml2 -isystem $(CUDA_HOME)/targets/x86_64-linux/include -ffp-contract=off -O3 -DNDEBUG -std=c++17 -fPIE -march=x86-64-v3 -fopenmp --offload-arch=sm_80 -fopenmp-assume-no-thread-state -fopenmp-assume-no-nested-parallelism -fstrict-aliasing -Wno-unknown-cuda-version -Wno-linker-warnings
CXXFLAGS_real := -DADD_ -DOMP_SKIP_CPLX_REDUCE -Drestrict=__restrict__ -I$(ROOT)/src -I$(ROOT)/src/Backends -I$(ROOT)/src/Backends/CpuBackend -I$(ROOT)/src/Collections -I$(ROOT)/src/MiscTools -I$(ROOT)/src/io -I$(ROOT)/src/SpatialSets -I$(ROOT)/src/MathKernels -I$(ROOT)/src/MCWaveFunctions -I$(ROOT)/src/MCHamiltonians -I$(ROOT)/src/Measurements -I$(ROOT)/src/MCDrivers -isystem $(DEPS_ROOT)/include -isystem $(DEPS_ROOT)/include/libxml2 -isystem $(CUDA_HOME)/targets/x86_64-linux/include -ffp-contract=off -O3 -DNDEBUG -std=c++17 -fPIE -march=x86-64-v3 -fopenmp --offload-arch=sm_80 -fopenmp-assume-no-thread-state -fopenmp-assume-no-nested-parallelism -fstrict-aliasing -Wno-unknown-cuda-version -Wno-linker-warnings

OBJECTS_real := obj/real/SlaterDeterminantBatched.cpp.o obj/real/SlaterMatrixInverterCUDA.cpp.o obj/real/SlaterMatrixInverterOMPTarget.cpp.o obj/real/SlaterWfComponent.cpp.o obj/real/batched_lu.cu.o obj/real/matrix_update_kernels.cu.o obj/real/cuBLAS_batch_extras.cu.o obj/real/offloadBLAS.cpp.o obj/real/ORBITALSet.cpp.o
OBJECTS_complex := obj/complex/SlaterDeterminantBatched.cpp.o obj/complex/SlaterMatrixInverterCUDA.cpp.o obj/complex/SlaterMatrixInverterOMPTarget.cpp.o obj/complex/SlaterWfComponent.cpp.o obj/complex/batched_lu.cu.o obj/complex/matrix_update_kernels.cu.o obj/complex/cuBLAS_batch_extras.cu.o obj/complex/offloadBLAS.cpp.o obj/complex/ORBITALSet.cpp.o

all: $(foreach v,$(VARIANT),$(OBJECTS_$(v)))

obj/real/SlaterDeterminantBatched.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterDeterminantBatched.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SlaterDeterminantBatched.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterDeterminantBatched.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SlaterMatrixInverterCUDA.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterMatrixInverterCUDA.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SlaterMatrixInverterCUDA.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterMatrixInverterCUDA.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SlaterMatrixInverterOMPTarget.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterMatrixInverterOMPTarget.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SlaterMatrixInverterOMPTarget.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterMatrixInverterOMPTarget.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SlaterWfComponent.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterWfComponent.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SlaterWfComponent.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterWfComponent.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/batched_lu.cu.o: $(ROOT)/src/MCWaveFunctions/Determinantal/DeviceKernels/batched_lu.cu
	@mkdir -p $(@D)
	$(NVCC) $(CUDAFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/batched_lu.cu.o: $(ROOT)/src/MCWaveFunctions/Determinantal/DeviceKernels/batched_lu.cu
	@mkdir -p $(@D)
	$(NVCC) $(CUDAFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/matrix_update_kernels.cu.o: $(ROOT)/src/MCWaveFunctions/Determinantal/DeviceKernels/matrix_update_kernels.cu
	@mkdir -p $(@D)
	$(NVCC) $(CUDAFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/matrix_update_kernels.cu.o: $(ROOT)/src/MCWaveFunctions/Determinantal/DeviceKernels/matrix_update_kernels.cu
	@mkdir -p $(@D)
	$(NVCC) $(CUDAFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/cuBLAS_batch_extras.cu.o: $(ROOT)/src/Backends/CUDA/cuBLAS_batch_extras.cu
	@mkdir -p $(@D)
	$(NVCC) $(CUDAFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/cuBLAS_batch_extras.cu.o: $(ROOT)/src/Backends/CUDA/cuBLAS_batch_extras.cu
	@mkdir -p $(@D)
	$(NVCC) $(CUDAFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/offloadBLAS.cpp.o: $(ROOT)/src/Backends/OmpDevice/offloadBLAS.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/offloadBLAS.cpp.o: $(ROOT)/src/Backends/OmpDevice/offloadBLAS.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ORBITALSet.cpp.o: $(ROOT)/src/MCWaveFunctions/OrbitalSets/ORBITALSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ORBITALSet.cpp.o: $(ROOT)/src/MCWaveFunctions/OrbitalSets/ORBITALSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
