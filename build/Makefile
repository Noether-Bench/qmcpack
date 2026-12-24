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

OBJECTS_real := obj/real/SplineCoefReader.cpp.o obj/real/UsplineSetBuilder.cpp.o obj/real/UsplineSetBuilderMetadata.cpp.o obj/real/AtomCenteredSplines.cpp.o obj/real/BlendRepSetLoader.cpp.o obj/real/OrbitalFftSpline.cpp.o obj/real/SplineComplexToReal.cpp.o obj/real/SplineRealToReal.cpp.o obj/real/SplineCoefficientReader.cpp.o obj/real/ORBITALSet.cpp.o obj/real/SplineBlock.cpp.o obj/real/SplineBlock1D.cpp.o obj/real/SplineBlockBase.cpp.o obj/real/MultiUsplineOffloadMapper.cpp.o obj/real/MultiUsplineOffloadMapperBase.cpp.o obj/real/MultiUsplineSetter.cpp.o obj/real/SplineTableIO.cpp.o
OBJECTS_complex := obj/complex/SplineCoefReader.cpp.o obj/complex/UsplineSetBuilder.cpp.o obj/complex/UsplineSetBuilderMetadata.cpp.o obj/complex/UsplineSpinorSetBuilder.cpp.o obj/complex/AtomCenteredSplines.cpp.o obj/complex/BlendRepSetLoader.cpp.o obj/complex/OrbitalFftSpline.cpp.o obj/complex/SplineComplexComplex.cpp.o obj/complex/SplineCoefficientReader.cpp.o obj/complex/SpinMixOrbitalSet.cpp.o obj/complex/ORBITALSet.cpp.o obj/complex/SplineBlock.cpp.o obj/complex/SplineBlock1D.cpp.o obj/complex/SplineBlockBase.cpp.o obj/complex/MultiUsplineOffloadMapper.cpp.o obj/complex/MultiUsplineOffloadMapperBase.cpp.o obj/complex/MultiUsplineSetter.cpp.o obj/complex/SplineTableIO.cpp.o

all: $(foreach v,$(VARIANT),$(OBJECTS_$(v)))

obj/real/SplineCoefReader.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/SplineCoefReader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SplineCoefReader.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/SplineCoefReader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/UsplineSetBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/UsplineSetBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/UsplineSetBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/UsplineSetBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/UsplineSetBuilderMetadata.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/UsplineSetBuilderMetadata.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/UsplineSetBuilderMetadata.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/UsplineSetBuilderMetadata.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/complex/UsplineSpinorSetBuilder.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/UsplineSpinorSetBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/AtomCenteredSplines.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/AtomCenteredSplines.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/AtomCenteredSplines.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/AtomCenteredSplines.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/BlendRepSetLoader.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/BlendRepSetLoader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/BlendRepSetLoader.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/BlendRepSetLoader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/OrbitalFftSpline.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/OrbitalFftSpline.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/OrbitalFftSpline.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/OrbitalFftSpline.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/complex/SplineComplexComplex.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/SplineComplexComplex.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SplineComplexToReal.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/SplineComplexToReal.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/real/SplineRealToReal.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/SplineRealToReal.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/real/SplineCoefficientReader.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/SplineCoefficientReader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SplineCoefficientReader.cpp.o: $(ROOT)/src/MCWaveFunctions/SplineSetFactory/SplineCoefficientReader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/complex/SpinMixOrbitalSet.cpp.o: $(ROOT)/src/MCWaveFunctions/OrbitalSets/SpinMixOrbitalSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ORBITALSet.cpp.o: $(ROOT)/src/MCWaveFunctions/OrbitalSets/ORBITALSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ORBITALSet.cpp.o: $(ROOT)/src/MCWaveFunctions/OrbitalSets/ORBITALSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SplineBlock.cpp.o: $(ROOT)/src/spline_kernels/SplineBlock.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SplineBlock.cpp.o: $(ROOT)/src/spline_kernels/SplineBlock.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SplineBlock1D.cpp.o: $(ROOT)/src/spline_kernels/SplineBlock1D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SplineBlock1D.cpp.o: $(ROOT)/src/spline_kernels/SplineBlock1D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SplineBlockBase.cpp.o: $(ROOT)/src/spline_kernels/SplineBlockBase.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SplineBlockBase.cpp.o: $(ROOT)/src/spline_kernels/SplineBlockBase.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/MultiUsplineOffloadMapper.cpp.o: $(ROOT)/src/spline_kernels/MultiUsplineOffloadMapper.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/MultiUsplineOffloadMapper.cpp.o: $(ROOT)/src/spline_kernels/MultiUsplineOffloadMapper.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/MultiUsplineOffloadMapperBase.cpp.o: $(ROOT)/src/spline_kernels/MultiUsplineOffloadMapperBase.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/MultiUsplineOffloadMapperBase.cpp.o: $(ROOT)/src/spline_kernels/MultiUsplineOffloadMapperBase.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/MultiUsplineSetter.cpp.o: $(ROOT)/src/spline_kernels/MultiUsplineSetter.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/MultiUsplineSetter.cpp.o: $(ROOT)/src/spline_kernels/MultiUsplineSetter.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SplineTableIO.cpp.o: $(ROOT)/src/spline_kernels/SplineTableIO.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SplineTableIO.cpp.o: $(ROOT)/src/spline_kernels/SplineTableIO.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
