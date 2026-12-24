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

OBJECTS_real := obj/real/ZeroVarianceForce.cpp.o obj/real/ZeroVarianceStress.cpp.o obj/real/DirectForce.cpp.o obj/real/KineticEnergyOperator.cpp.o obj/real/KineticTailCorrection.cpp.o obj/real/PeriodicIntraCoulomb.cpp.o obj/real/PeriodicCrossCoulomb.cpp.o obj/real/PairwiseCoulomb.cpp.o obj/real/CoulombOperatorFactory.cpp.o obj/real/DensityHistogram.cpp.o obj/real/PseudoChannelSetup.cpp.o obj/real/PseudoSpeciesAssembler.cpp.o obj/real/PseudoOperatorSetup.cpp.o obj/real/EwaldLatticeSum.cpp.o obj/real/ForceContribution.cpp.o obj/real/RadialBasisForce.cpp.o obj/real/PeriodicBreakupForce.cpp.o obj/real/TabulatedPotential.cpp.o obj/real/HamiltonianBuilder.cpp.o obj/real/HamiltonianRegistry.cpp.o obj/real/QuadraticTrapPotential.cpp.o obj/real/HamiltonianRouter.cpp.o obj/real/AngMomSqPotential.cpp.o obj/real/SiteDisplacementEstimator.cpp.o obj/real/ValueHooks.cpp.o obj/real/LocalCorePotential.cpp.o obj/real/MPC.cpp.o obj/real/PseudoPairLists.cpp.o obj/real/PseudoCoreComponent.cpp.o obj/real/PseudoCoreOperator.cpp.o obj/real/TmoveOperator.cpp.o obj/real/ObservableWriter.cpp.o obj/real/HamiltonianTerm.cpp.o obj/real/PairDistEstimator.cpp.o obj/real/MCHamiltonian.cpp.o obj/real/SpinOrbitComponent.cpp.o obj/real/SpinOrbitPseudopotential.cpp.o obj/real/StructAllEstimator.cpp.o obj/real/StructEstimator.cpp.o obj/real/StructPot.cpp.o obj/real/ProximityPartition.cpp.o obj/real/GroupKineticTally.cpp.o obj/real/SpinGridMeasure.cpp.o obj/real/FourierDensityCorr.cpp.o obj/real/DistanceTableFactory.cpp.o
OBJECTS_complex := obj/complex/ZeroVarianceForce.cpp.o obj/complex/ZeroVarianceStress.cpp.o obj/complex/DirectForce.cpp.o obj/complex/KineticEnergyOperator.cpp.o obj/complex/KineticTailCorrection.cpp.o obj/complex/PeriodicIntraCoulomb.cpp.o obj/complex/PeriodicCrossCoulomb.cpp.o obj/complex/PairwiseCoulomb.cpp.o obj/complex/CoulombOperatorFactory.cpp.o obj/complex/DensityHistogram.cpp.o obj/complex/PseudoChannelSetup.cpp.o obj/complex/PseudoSpeciesAssembler.cpp.o obj/complex/PseudoOperatorSetup.cpp.o obj/complex/EwaldLatticeSum.cpp.o obj/complex/ForceContribution.cpp.o obj/complex/RadialBasisForce.cpp.o obj/complex/PeriodicBreakupForce.cpp.o obj/complex/TabulatedPotential.cpp.o obj/complex/HamiltonianBuilder.cpp.o obj/complex/HamiltonianRegistry.cpp.o obj/complex/QuadraticTrapPotential.cpp.o obj/complex/HamiltonianRouter.cpp.o obj/complex/AngMomSqPotential.cpp.o obj/complex/SiteDisplacementEstimator.cpp.o obj/complex/ValueHooks.cpp.o obj/complex/LocalCorePotential.cpp.o obj/complex/MPC.cpp.o obj/complex/PseudoPairLists.cpp.o obj/complex/PseudoCoreComponent.cpp.o obj/complex/PseudoCoreOperator.cpp.o obj/complex/TmoveOperator.cpp.o obj/complex/ObservableWriter.cpp.o obj/complex/HamiltonianTerm.cpp.o obj/complex/PairDistEstimator.cpp.o obj/complex/MCHamiltonian.cpp.o obj/complex/SpinOrbitComponent.cpp.o obj/complex/SpinOrbitPseudopotential.cpp.o obj/complex/StructAllEstimator.cpp.o obj/complex/StructEstimator.cpp.o obj/complex/StructPot.cpp.o obj/complex/ProximityPartition.cpp.o obj/complex/GroupKineticTally.cpp.o obj/complex/SpinGridMeasure.cpp.o obj/complex/FourierDensityCorr.cpp.o obj/complex/DistanceTableFactory.cpp.o

all: $(foreach v,$(VARIANT),$(OBJECTS_$(v)))

obj/real/ZeroVarianceForce.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/ZeroVarianceForce.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ZeroVarianceForce.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/ZeroVarianceForce.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ZeroVarianceStress.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/ZeroVarianceStress.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ZeroVarianceStress.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/ZeroVarianceStress.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/DirectForce.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/DirectForce.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/DirectForce.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/DirectForce.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/KineticEnergyOperator.cpp.o: $(ROOT)/src/MCHamiltonians/KineticEnergyOperator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/KineticEnergyOperator.cpp.o: $(ROOT)/src/MCHamiltonians/KineticEnergyOperator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/KineticTailCorrection.cpp.o: $(ROOT)/src/MCHamiltonians/KineticTailCorrection.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/KineticTailCorrection.cpp.o: $(ROOT)/src/MCHamiltonians/KineticTailCorrection.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PeriodicIntraCoulomb.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/PeriodicIntraCoulomb.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PeriodicIntraCoulomb.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/PeriodicIntraCoulomb.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PeriodicCrossCoulomb.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/PeriodicCrossCoulomb.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PeriodicCrossCoulomb.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/PeriodicCrossCoulomb.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PairwiseCoulomb.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/PairwiseCoulomb.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PairwiseCoulomb.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/PairwiseCoulomb.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/CoulombOperatorFactory.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/CoulombOperatorFactory.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/CoulombOperatorFactory.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/CoulombOperatorFactory.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/DensityHistogram.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/DensityHistogram.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/DensityHistogram.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/DensityHistogram.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PseudoChannelSetup.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoChannelSetup.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PseudoChannelSetup.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoChannelSetup.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PseudoSpeciesAssembler.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoSpeciesAssembler.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PseudoSpeciesAssembler.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoSpeciesAssembler.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PseudoOperatorSetup.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoOperatorSetup.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PseudoOperatorSetup.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoOperatorSetup.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/EwaldLatticeSum.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/EwaldLatticeSum.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/EwaldLatticeSum.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/EwaldLatticeSum.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ForceContribution.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/ForceContribution.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ForceContribution.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/ForceContribution.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/RadialBasisForce.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/RadialBasisForce.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/RadialBasisForce.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/RadialBasisForce.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PeriodicBreakupForce.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/PeriodicBreakupForce.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PeriodicBreakupForce.cpp.o: $(ROOT)/src/MCHamiltonians/ForceEstimators/PeriodicBreakupForce.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/TabulatedPotential.cpp.o: $(ROOT)/src/MCHamiltonians/TabulatedPotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/TabulatedPotential.cpp.o: $(ROOT)/src/MCHamiltonians/TabulatedPotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/HamiltonianBuilder.cpp.o: $(ROOT)/src/MCHamiltonians/HamiltonianBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/HamiltonianBuilder.cpp.o: $(ROOT)/src/MCHamiltonians/HamiltonianBuilder.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/HamiltonianRegistry.cpp.o: $(ROOT)/src/MCHamiltonians/HamiltonianRegistry.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/HamiltonianRegistry.cpp.o: $(ROOT)/src/MCHamiltonians/HamiltonianRegistry.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/QuadraticTrapPotential.cpp.o: $(ROOT)/src/MCHamiltonians/QuadraticTrapPotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/QuadraticTrapPotential.cpp.o: $(ROOT)/src/MCHamiltonians/QuadraticTrapPotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/HamiltonianRouter.cpp.o: $(ROOT)/src/MCHamiltonians/HamiltonianRouter.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/HamiltonianRouter.cpp.o: $(ROOT)/src/MCHamiltonians/HamiltonianRouter.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/AngMomSqPotential.cpp.o: $(ROOT)/src/MCHamiltonians/AngMomSqPotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/AngMomSqPotential.cpp.o: $(ROOT)/src/MCHamiltonians/AngMomSqPotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SiteDisplacementEstimator.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/SiteDisplacementEstimator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SiteDisplacementEstimator.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/SiteDisplacementEstimator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ValueHooks.cpp.o: $(ROOT)/src/MCHamiltonians/ValueHooks.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ValueHooks.cpp.o: $(ROOT)/src/MCHamiltonians/ValueHooks.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/LocalCorePotential.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/LocalCorePotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/LocalCorePotential.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/LocalCorePotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/MPC.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/MPC.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/MPC.cpp.o: $(ROOT)/src/MCHamiltonians/Electrostatics/MPC.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PseudoPairLists.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoPairLists.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PseudoPairLists.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoPairLists.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PseudoCoreComponent.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoCoreComponent.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PseudoCoreComponent.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoCoreComponent.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PseudoCoreOperator.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoCoreOperator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PseudoCoreOperator.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/PseudoCoreOperator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/TmoveOperator.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/TmoveOperator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/TmoveOperator.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/TmoveOperator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ObservableWriter.cpp.o: $(ROOT)/src/MCHamiltonians/ObservableWriter.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ObservableWriter.cpp.o: $(ROOT)/src/MCHamiltonians/ObservableWriter.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/HamiltonianTerm.cpp.o: $(ROOT)/src/MCHamiltonians/HamiltonianTerm.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/HamiltonianTerm.cpp.o: $(ROOT)/src/MCHamiltonians/HamiltonianTerm.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/PairDistEstimator.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/PairDistEstimator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/PairDistEstimator.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/PairDistEstimator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/MCHamiltonian.cpp.o: $(ROOT)/src/MCHamiltonians/MCHamiltonian.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/MCHamiltonian.cpp.o: $(ROOT)/src/MCHamiltonians/MCHamiltonian.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SpinOrbitComponent.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/SpinOrbitComponent.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SpinOrbitComponent.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/SpinOrbitComponent.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SpinOrbitPseudopotential.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/SpinOrbitPseudopotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SpinOrbitPseudopotential.cpp.o: $(ROOT)/src/MCHamiltonians/Pseudo/SpinOrbitPseudopotential.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/StructAllEstimator.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/StructAllEstimator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/StructAllEstimator.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/StructAllEstimator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/StructEstimator.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/StructEstimator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/StructEstimator.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/StructEstimator.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/StructPot.cpp.o: $(ROOT)/src/MCHamiltonians/StructPot.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/StructPot.cpp.o: $(ROOT)/src/MCHamiltonians/StructPot.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/ProximityPartition.cpp.o: $(ROOT)/src/MCHamiltonians/ProximityPartition.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/ProximityPartition.cpp.o: $(ROOT)/src/MCHamiltonians/ProximityPartition.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/GroupKineticTally.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/GroupKineticTally.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/GroupKineticTally.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/GroupKineticTally.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/SpinGridMeasure.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/SpinGridMeasure.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/SpinGridMeasure.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/SpinGridMeasure.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_complex) -MD -MF $@.d -c $< -o $@

obj/real/FourierDensityCorr.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/FourierDensityCorr.cpp
	@mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS_real) -MD -MF $@.d -c $< -o $@

obj/complex/FourierDensityCorr.cpp.o: $(ROOT)/src/MCHamiltonians/Diagnostics/FourierDensityCorr.cpp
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
