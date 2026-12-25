

#ifndef SIMLIB_PERIODIC_CROSS_COULOMB_H
#define SIMLIB_PERIODIC_CROSS_COULOMB_H
#include <WorkspaceHandle.h>
#include "MCHamiltonians/HamiltonianTerm.h"
#include "MCHamiltonians/ForceEstimators/ForceContribution.h"
#include "FarField/PeriodicCoulombSingleton.h"
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"
#include "CoreSoA/SoaStorage.h"
#include "SpatialSets/Distances/SeparationTable.h"

namespace simlib
{
class PeriodicCrossCoulomb : public TermDependsOnlyOnParticleSet, public ForceContribution
{
public:
  using PeriodicHandlerType  = PeriodicCoulombSingleton::PeriodicHandlerType;
  using GridBaseAlias       = PeriodicCoulombSingleton::GridBaseAlias;
  using RadialSplineType = PeriodicCoulombSingleton::RadialSplineType;
  using fullPrecisionReal      = PeriodicHandlerType::fullPrecisionReal;

  std::shared_ptr<const PeriodicHandlerType> AB;
  std::shared_ptr<const PeriodicHandlerType> dAB;
  const int distTableIndex;
  int SpeciesATotal;
  int SpeciesBTotal;
  int SetACount;
  int NumElecs;
  Result_t constEnergy;
  WorkFloatType cutoffRadius;
  std::shared_ptr<const RadialSplineType> V0;
  std::shared_ptr<const RadialSplineType> fV0;
  std::shared_ptr<const RadialSplineType> lrBaseDeriv;
  bool ForcesEnabled;

  std::vector<int> IonCountPerSpecies;
  std::vector<int> ElecCountPerSpecies;
  std::vector<WorkFloatType> Zat;
  std::vector<WorkFloatType> Qat;
  std::vector<WorkFloatType> spec_charge;
  std::vector<WorkFloatType> ElecCharges;
  std::vector<const RadialSplineType*> Vat;
  std::vector<std::shared_ptr<RadialSplineType>> ShortSplines;
  std::vector<const RadialSplineType*> lrPerIon;
  std::vector<const RadialSplineType*> lrDerivIon;
  std::vector<std::shared_ptr<const RadialSplineType>> lrPerSpec;
  std::vector<std::shared_ptr<const RadialSplineType>> lrDerivSpec;
  WorkFloatType ShortRangeSum;
  WorkFloatType LongRangeSum;
  Vector<WorkFloatType> ShortRangeBuffer;
  Vector<WorkFloatType> LongRangeBuffer;

  bool kc_mismatch;
  WorkFloatType min_k_cutoff;

  ParticleSystem& ElecSet;

  PeriodicCrossCoulomb(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref, bool with_forces = false);


  ~PeriodicCrossCoulomb() override;

  std::string classIdentifier() const override { return "PeriodicCrossCoulomb"; }



  Result_t tally_walker_energies(ParticleSystem& P) override;

  void batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              const std::vector<ValueHookVector<WorkFloatType>>& observers,
                              const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) const override;


  void accumulateIonForceTerms(ParticleSystem& P,
                         ParticleSystem& ion_pset_ptr,
                         TrialWF& psi,
                         ParticleSystem::ParticleCoordList& direct_terms,
                         ParticleSystem::ParticleCoordList& basis_terms) override;

  SymmetricTensor<WorkFloatType, CORE_DIM> computeStressTensor(ParticleSystem& P);

  void computeStressComponent(ParticleSystem& P,
                            const int mu,
                            const int nu,
                            TrialWF& psi,
                            ValueType& direct_term,
                            ValueType& basis_corr_term) override;

  void computeStressTensorTerms(ParticleSystem& P,
                                  TrialWF& psi,
                                  FullTensor<WorkFloatType, CORE_DIM>& direct_term,
                                  FullTensor<WorkFloatType, CORE_DIM>& basis_corr_term) override;

  bool put(xmlNodePtr cur) override { return true; }

  bool get(std::ostream& os) const override
  {
    os << "PeriodicCrossCoulomb potential emitter: " << ion_particles_.displayName();
    return true;
  }

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const override;

  Result_t evalShortRange(ParticleSystem& P);
  Result_t evalLongRange(ParticleSystem& P);
  Result_t evalShortRangeWithForces(ParticleSystem& P);
  Result_t evalLongRangeWithForces(ParticleSystem& P);
  Result_t evalConstEnergy(const ParticleSystem& P, bool print_report = true);
  void add(int speciesOrdinal, std::unique_ptr<RadialSplineType>&& short_pot);

  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) override;

  void writeObservableValues(PropertyRecord& plist) override
  {
    HamiltonianTerm::writeObservableValues(plist);
    if (ForcesEnabled)
      fillForceObservables(plist);
  }

  void writeParticleValues(PropertyRecord& plist, int offset) override
  {
    HamiltonianTerm::writeParticleValues(plist, offset);
    if (ForcesEnabled)
      fillParticleForceList(plist, offset);
  }

  const ParticleSystem& getIonParticleSet() const { return ion_particles_; }

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  void notifyPerParticleListener() override;

protected:
  void initSplit(ParticleSystem& P);

private:
  ParticleSystem& ion_particles_;

  struct PeriodicCrossBatchResource;
  WorkspaceHandle<PeriodicCrossBatchResource> batch_scratch_handle_;

  void evalPerParticleConstEnergy(Vector<WorkFloatType>& ion_const_terms, Vector<WorkFloatType>& elec_const_terms) const;
};

}
#endif
