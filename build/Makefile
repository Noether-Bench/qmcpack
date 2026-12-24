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

OBJECTS_real := obj/real/PositionStoreBuilder.cpp.o obj/real/WalkerFileLoader.cpp.o obj/real/WalkerCheckpointReader.cpp.o obj/real/WalkerCheckpointWriter.cpp.o obj/real/ElectronPlacer.cpp.o obj/real/MoveOffsets.cpp.o obj/real/WalkerPopulation.cpp.o obj/real/ParticleSetDispatcher.cpp.o obj/real/ParticleCoordinates.cpp.o obj/real/ParticleSystem.cpp.o obj/real/ParticleSystemPool.cpp.o obj/real/ParticleKeys.cpp.o obj/real/SampleStore.cpp.o obj/real/CellGeometry.cpp.o obj/real/SpeciesRegistry.cpp.o obj/real/ProbeParticleSet.cpp.o obj/real/ReplicaConfigurations.cpp.o obj/real/DistanceTableFactory.cpp.o obj/real/BravaisCell.cpp.o obj/real/CoulombSplit2D.cpp.o obj/real/CoulombSplit3D.cpp.o obj/real/CoulombSplitQuasi2D.cpp.o obj/real/KSpaceGrid.cpp.o obj/real/OptimalKnotBasis.cpp.o obj/real/PiecewiseShortRangeCoulombBasis.cpp.o obj/real/PeriodicCoulombSingleton.cpp.o obj/real/FourierDensity.cpp.o obj/real/CubicSplineFunctor.cpp.o obj/real/PairJastrow.cpp.o obj/real/ElecIonJastrowSoA.cpp.o obj/real/PeriodicIntraCoulomb.cpp.o
OBJECTS_complex := obj/complex/PositionStoreBuilder.cpp.o obj/complex/WalkerFileLoader.cpp.o obj/complex/WalkerCheckpointReader.cpp.o obj/complex/WalkerCheckpointWriter.cpp.o obj/complex/ElectronPlacer.cpp.o obj/complex/MoveOffsets.cpp.o obj/complex/WalkerPopulation.cpp.o obj/complex/ParticleSetDispatcher.cpp.o obj/complex/ParticleCoordinates.cpp.o obj/complex/ParticleSystem.cpp.o obj/complex/ParticleSystemPool.cpp.o obj/complex/ParticleKeys.cpp.o obj/complex/SampleStore.cpp.o obj/complex/CellGeometry.cpp.o obj/complex/SpeciesRegistry.cpp.o obj/complex/ProbeParticleSet.cpp.o obj/complex/ReplicaConfigurations.cpp.o obj/complex/DistanceTableFactory.cpp.o obj/complex/BravaisCell.cpp.o obj/complex/CoulombSplit2D.cpp.o obj/complex/CoulombSplit3D.cpp.o obj/complex/CoulombSplitQuasi2D.cpp.o obj/complex/KSpaceGrid.cpp.o obj/complex/OptimalKnotBasis.cpp.o obj/complex/PiecewiseShortRangeCoulombBasis.cpp.o obj/complex/PeriodicCoulombSingleton.cpp.o obj/complex/FourierDensity.cpp.o obj/complex/CubicSplineFunctor.cpp.o obj/complex/PairJastrow.cpp.o obj/complex/ElecIonJastrowSoA.cpp.o obj/complex/PeriodicIntraCoulomb.cpp.o

all: $(foreach v,$(VARIANT),$(OBJECTS_$(v)))

obj/real/PositionStoreBuilder.cpp.o: $(ROOT)/src/SpatialSets/PositionStoreBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PositionStoreBuilder.cpp.o: $(ROOT)/src/SpatialSets/PositionStoreBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/WalkerFileLoader.cpp.o: $(ROOT)/src/SpatialSets/Walkers/WalkerFileLoader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/WalkerFileLoader.cpp.o: $(ROOT)/src/SpatialSets/Walkers/WalkerFileLoader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/WalkerCheckpointReader.cpp.o: $(ROOT)/src/SpatialSets/Walkers/WalkerCheckpointReader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/WalkerCheckpointReader.cpp.o: $(ROOT)/src/SpatialSets/Walkers/WalkerCheckpointReader.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/WalkerCheckpointWriter.cpp.o: $(ROOT)/src/SpatialSets/Walkers/WalkerCheckpointWriter.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/WalkerCheckpointWriter.cpp.o: $(ROOT)/src/SpatialSets/Walkers/WalkerCheckpointWriter.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ElectronPlacer.cpp.o: $(ROOT)/src/SpatialSets/ElectronPlacer.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ElectronPlacer.cpp.o: $(ROOT)/src/SpatialSets/ElectronPlacer.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/MoveOffsets.cpp.o: $(ROOT)/src/SpatialSets/MoveOffsets.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/MoveOffsets.cpp.o: $(ROOT)/src/SpatialSets/MoveOffsets.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/WalkerPopulation.cpp.o: $(ROOT)/src/SpatialSets/Walkers/WalkerPopulation.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/WalkerPopulation.cpp.o: $(ROOT)/src/SpatialSets/Walkers/WalkerPopulation.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ParticleSetDispatcher.cpp.o: $(ROOT)/src/SpatialSets/ParticleSetDispatcher.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ParticleSetDispatcher.cpp.o: $(ROOT)/src/SpatialSets/ParticleSetDispatcher.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ParticleCoordinates.cpp.o: $(ROOT)/src/SpatialSets/ParticleCoordinates.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ParticleCoordinates.cpp.o: $(ROOT)/src/SpatialSets/ParticleCoordinates.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ParticleSystem.cpp.o: $(ROOT)/src/SpatialSets/ParticleSystem.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ParticleSystem.cpp.o: $(ROOT)/src/SpatialSets/ParticleSystem.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ParticleSystemPool.cpp.o: $(ROOT)/src/SpatialSets/ParticleSystemPool.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ParticleSystemPool.cpp.o: $(ROOT)/src/SpatialSets/ParticleSystemPool.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ParticleKeys.cpp.o: $(ROOT)/src/SpatialSets/ParticleKeys.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ParticleKeys.cpp.o: $(ROOT)/src/SpatialSets/ParticleKeys.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SampleStore.cpp.o: $(ROOT)/src/SpatialSets/Walkers/SampleStore.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SampleStore.cpp.o: $(ROOT)/src/SpatialSets/Walkers/SampleStore.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/CellGeometry.cpp.o: $(ROOT)/src/SpatialSets/CellGeometry.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/CellGeometry.cpp.o: $(ROOT)/src/SpatialSets/CellGeometry.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SpeciesRegistry.cpp.o: $(ROOT)/src/SpatialSets/SpeciesRegistry.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SpeciesRegistry.cpp.o: $(ROOT)/src/SpatialSets/SpeciesRegistry.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ProbeParticleSet.cpp.o: $(ROOT)/src/SpatialSets/ProbeParticleSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ProbeParticleSet.cpp.o: $(ROOT)/src/SpatialSets/ProbeParticleSet.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ReplicaConfigurations.cpp.o: $(ROOT)/src/SpatialSets/Walkers/ReplicaConfigurations.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ReplicaConfigurations.cpp.o: $(ROOT)/src/SpatialSets/Walkers/ReplicaConfigurations.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/DistanceTableFactory.cpp.o: $(ROOT)/src/SpatialSets/Distances/DistanceTableFactory.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/DistanceTableFactory.cpp.o: $(ROOT)/src/SpatialSets/Distances/DistanceTableFactory.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/BravaisCell.cpp.o: $(ROOT)/src/SpatialSets/PeriodicCell/BravaisCell.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/BravaisCell.cpp.o: $(ROOT)/src/SpatialSets/PeriodicCell/BravaisCell.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/CoulombSplit2D.cpp.o: $(ROOT)/src/SpatialSets/FarField/CoulombSplit2D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/CoulombSplit2D.cpp.o: $(ROOT)/src/SpatialSets/FarField/CoulombSplit2D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/CoulombSplit3D.cpp.o: $(ROOT)/src/SpatialSets/FarField/CoulombSplit3D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/CoulombSplit3D.cpp.o: $(ROOT)/src/SpatialSets/FarField/CoulombSplit3D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/CoulombSplitQuasi2D.cpp.o: $(ROOT)/src/SpatialSets/FarField/CoulombSplitQuasi2D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/CoulombSplitQuasi2D.cpp.o: $(ROOT)/src/SpatialSets/FarField/CoulombSplitQuasi2D.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/KSpaceGrid.cpp.o: $(ROOT)/src/SpatialSets/FarField/KSpaceGrid.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/KSpaceGrid.cpp.o: $(ROOT)/src/SpatialSets/FarField/KSpaceGrid.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/OptimalKnotBasis.cpp.o: $(ROOT)/src/SpatialSets/FarField/OptimalKnotBasis.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/OptimalKnotBasis.cpp.o: $(ROOT)/src/SpatialSets/FarField/OptimalKnotBasis.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PiecewiseShortRangeCoulombBasis.cpp.o: $(ROOT)/src/SpatialSets/FarField/PiecewiseShortRangeCoulombBasis.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PiecewiseShortRangeCoulombBasis.cpp.o: $(ROOT)/src/SpatialSets/FarField/PiecewiseShortRangeCoulombBasis.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PeriodicCoulombSingleton.cpp.o: $(ROOT)/src/SpatialSets/FarField/PeriodicCoulombSingleton.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PeriodicCoulombSingleton.cpp.o: $(ROOT)/src/SpatialSets/FarField/PeriodicCoulombSingleton.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/FourierDensity.cpp.o: $(ROOT)/src/SpatialSets/FarField/FourierDensity.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/FourierDensity.cpp.o: $(ROOT)/src/SpatialSets/FarField/FourierDensity.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/CubicSplineFunctor.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/CubicSplineFunctor.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/CubicSplineFunctor.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/CubicSplineFunctor.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PairJastrow.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/PairJastrow.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PairJastrow.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/PairJastrow.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ElecIonJastrowSoA.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ElecIonJastrowSoA.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ElecIonJastrowSoA.cpp.o: $(ROOT)/src/MCWaveFunctions/Correlator/ElecIonJastrowSoA.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PeriodicIntraCoulomb.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/PeriodicIntraCoulomb.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PeriodicIntraCoulomb.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/PeriodicIntraCoulomb.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
