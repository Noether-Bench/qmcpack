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

OBJECTS_real := obj/real/AtomBasisBuilder.cpp.o obj/real/KinkRepairConstruction.cpp.o obj/real/LinearComboOrbitalBuilder.cpp.o obj/real/LinearComboOrbitalSet.cpp.o obj/real/CuspCorrectedOrbitalSet.cpp.o obj/real/QuinticSplineBatch.cpp.o obj/real/SoaCuspPatch.cpp.o obj/real/SoaAtomCenteredBasisSet.cpp.o obj/real/ORBITALSet.cpp.o obj/real/SphHarmTensor.cpp.o
OBJECTS_complex := obj/complex/AtomBasisBuilder.cpp.o obj/complex/LinCombSpinorBuilder.cpp.o obj/complex/LinearComboOrbitalBuilder.cpp.o obj/complex/LinearComboOrbitalSet.cpp.o obj/complex/QuinticSplineBatch.cpp.o obj/complex/SoaAtomCenteredBasisSet.cpp.o obj/complex/ORBITALSet.cpp.o obj/complex/SphHarmTensor.cpp.o

all: $(foreach v,$(VARIANT),$(OBJECTS_$(v)))

obj/real/AtomBasisBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/AtomBasisBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/AtomBasisBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/AtomBasisBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/KinkRepairConstruction.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/KinkRepairConstruction.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/LinCombSpinorBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/LinCombSpinorBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/LinearComboOrbitalBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/LinearComboOrbitalBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/LinearComboOrbitalBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/LinearComboOrbitalBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/LinearComboOrbitalSet.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/LinearComboOrbitalSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/LinearComboOrbitalSet.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/LinearComboOrbitalSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/CuspCorrectedOrbitalSet.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/CuspCorrectedOrbitalSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/real/QuinticSplineBatch.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/QuinticSplineBatch.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/QuinticSplineBatch.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/QuinticSplineBatch.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SoaCuspPatch.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/SoaCuspPatch.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/real/SoaAtomCenteredBasisSet.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/SoaAtomCenteredBasisSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SoaAtomCenteredBasisSet.cpp.o: $(ROOT)/src/MCWaveFunctions/ATOMIC_ORBITAL/SoaAtomCenteredBasisSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ORBITALSet.cpp.o: $(ROOT)/src/MCWaveFunctions/OrbitalSets/ORBITALSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ORBITALSet.cpp.o: $(ROOT)/src/MCWaveFunctions/OrbitalSets/ORBITALSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SphHarmTensor.cpp.o: $(ROOT)/src/MathKernels/Angular/SphHarmTensor.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SphHarmTensor.cpp.o: $(ROOT)/src/MathKernels/Angular/SphHarmTensor.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
