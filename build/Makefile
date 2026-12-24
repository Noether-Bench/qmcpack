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

OBJECTS_real := obj/real/CubicSplineFunctor.cpp.o obj/real/ElecIonJastrowSoA.cpp.o obj/real/CorrelationFactorBuilder.cpp.o obj/real/ThreeBodyJastrowSoA.cpp.o obj/real/ThreeBodyFunctor3D.cpp.o obj/real/ElectronGasJastrow.cpp.o obj/real/FunctorJastrowBuilder.cpp.o obj/real/PairJastrow.cpp.o obj/real/threeBody_JastrowBuilder.cpp.o obj/real/recipCorrelator.cpp.o obj/real/recipCorrelatorBuilder.cpp.o obj/real/ProbeParticleSet.cpp.o obj/real/DistanceTableFactory.cpp.o
OBJECTS_complex := obj/complex/CubicSplineFunctor.cpp.o obj/complex/ElecIonJastrowSoA.cpp.o obj/complex/CorrelationFactorBuilder.cpp.o obj/complex/ThreeBodyJastrowSoA.cpp.o obj/complex/ThreeBodyFunctor3D.cpp.o obj/complex/ElectronGasJastrow.cpp.o obj/complex/FunctorJastrowBuilder.cpp.o obj/complex/PairJastrow.cpp.o obj/complex/threeBody_JastrowBuilder.cpp.o obj/complex/recipCorrelator.cpp.o obj/complex/recipCorrelatorBuilder.cpp.o obj/complex/ProbeParticleSet.cpp.o obj/complex/DistanceTableFactory.cpp.o

all: $(foreach v,$(VARIANT),$(OBJECTS_$(v)))

obj/real/CubicSplineFunctor.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/CubicSplineFunctor.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/CubicSplineFunctor.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/CubicSplineFunctor.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ElecIonJastrowSoA.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ElecIonJastrowSoA.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ElecIonJastrowSoA.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ElecIonJastrowSoA.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/CorrelationFactorBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/CorrelationFactorBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/CorrelationFactorBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/CorrelationFactorBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ThreeBodyJastrowSoA.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ThreeBodyJastrowSoA.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ThreeBodyJastrowSoA.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ThreeBodyJastrowSoA.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ThreeBodyFunctor3D.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ThreeBodyFunctor3D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ThreeBodyFunctor3D.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ThreeBodyFunctor3D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ElectronGasJastrow.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ElectronGasJastrow.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ElectronGasJastrow.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ElectronGasJastrow.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/FunctorJastrowBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/FunctorJastrowBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/FunctorJastrowBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/FunctorJastrowBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PairJastrow.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/PairJastrow.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PairJastrow.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/PairJastrow.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/threeBody_JastrowBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/threeBody_JastrowBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/threeBody_JastrowBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/threeBody_JastrowBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/recipCorrelator.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/recipCorrelator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/recipCorrelator.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/recipCorrelator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/recipCorrelatorBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/recipCorrelatorBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/recipCorrelatorBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/recipCorrelatorBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ProbeParticleSet.cpp.o: $(ROOT)/src/SpatialSets/ProbeParticleSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ProbeParticleSet.cpp.o: $(ROOT)/src/SpatialSets/ProbeParticleSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/DistanceTableFactory.cpp.o: $(ROOT)/src/SpatialSets/Distances/DistanceTableFactory.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/DistanceTableFactory.cpp.o: $(ROOT)/src/SpatialSets/Distances/DistanceTableFactory.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
