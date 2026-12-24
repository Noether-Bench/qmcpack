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

CXXFLAGS_complex := -DADD_ -DMC_COMPLEX -Drestrict=__restrict__ -I$(ROOT)/src -I$(ROOT)/src/Backends -I$(ROOT)/src/Backends/CpuBackend -I$(ROOT)/src/Collections -I$(ROOT)/src/MiscTools -I$(ROOT)/src/io -I$(ROOT)/src/SpatialSets -I$(ROOT)/src/MathKernels -I$(ROOT)/src/MCWaveFunctions -I$(ROOT)/src/MCHamiltonians -I$(ROOT)/src/Measurements -I$(ROOT)/src/MCDrivers -isystem $(DEPS_ROOT)/include -isystem $(DEPS_ROOT)/include/libxml2 -isystem $(CUDA_HOME)/targets/x86_64-linux/include -ffp-contract=off -O3 -DNDEBUG -std=c++17 -fPIE -march=x86-64-v3 -fopenmp --offload-arch=sm_80 -fopenmp-assume-no-thread-state -fopenmp-assume-no-nested-parallelism -fstrict-aliasing -Wno-unknown-cuda-version -Wno-linker-warnings
CXXFLAGS_real := -DADD_ -DOMP_SKIP_CPLX_REDUCE -Drestrict=__restrict__ -I$(ROOT)/src -I$(ROOT)/src/Backends -I$(ROOT)/src/Backends/CpuBackend -I$(ROOT)/src/Collections -I$(ROOT)/src/MiscTools -I$(ROOT)/src/io -I$(ROOT)/src/SpatialSets -I$(ROOT)/src/MathKernels -I$(ROOT)/src/MCWaveFunctions -I$(ROOT)/src/MCHamiltonians -I$(ROOT)/src/Measurements -I$(ROOT)/src/MCDrivers -isystem $(DEPS_ROOT)/include -isystem $(DEPS_ROOT)/include/libxml2 -isystem $(CUDA_HOME)/targets/x86_64-linux/include -ffp-contract=off -O3 -DNDEBUG -std=c++17 -fPIE -march=x86-64-v3 -fopenmp --offload-arch=sm_80 -fopenmp-assume-no-thread-state -fopenmp-assume-no-nested-parallelism -fstrict-aliasing -Wno-unknown-cuda-version -Wno-linker-warnings

OBJECTS_real := obj/real/MultiDetExpansionRatios.cpp.o obj/real/MultiDetExpansion.cpp.o obj/real/SlaterExpansionBase.cpp.o obj/real/SlaterExpansionCached.cpp.o obj/real/FermionDeterminantAssembler.cpp.o obj/real/SlaterWfComponent.cpp.o
OBJECTS_complex := obj/complex/MultiDetExpansionRatios.cpp.o obj/complex/MultiDetExpansion.cpp.o obj/complex/SlaterExpansionBase.cpp.o obj/complex/SlaterExpansionCached.cpp.o obj/complex/FermionDeterminantAssembler.cpp.o obj/complex/SlaterWfComponent.cpp.o

all: $(foreach v,$(VARIANT),$(OBJECTS_$(v)))

obj/real/MultiDetExpansionRatios.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/MultiDetExpansionRatios.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/MultiDetExpansionRatios.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/MultiDetExpansionRatios.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/MultiDetExpansion.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/MultiDetExpansion.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/MultiDetExpansion.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/MultiDetExpansion.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SlaterExpansionBase.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterExpansionBase.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SlaterExpansionBase.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterExpansionBase.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SlaterExpansionCached.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterExpansionCached.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SlaterExpansionCached.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterExpansionCached.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/FermionDeterminantAssembler.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/FermionDeterminantAssembler.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/FermionDeterminantAssembler.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/FermionDeterminantAssembler.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SlaterWfComponent.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterWfComponent.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SlaterWfComponent.cpp.o: $(ROOT)/src/MCWaveFunctions/Determinantal/SlaterWfComponent.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
