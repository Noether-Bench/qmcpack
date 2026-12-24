

#ifndef SIMLIB_PERIODIC_INTRA_COULOMB_H
#define SIMLIB_PERIODIC_INTRA_COULOMB_H
#include <WorkspaceHandle.h>
#include "MCHamiltonians/HamiltonianTerm.h"
#include "MCHamiltonians/ForceEstimators/ForceContribution.h"
#include "FarField/PeriodicCoulombSingleton.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "CoreContainers/SymmetricTensor.h"
#include "PortableShared/BackendKinds.hpp"
namespace simlib
{

template<class T>
class Cubic1DLinearTable;

struct PeriodicIntraCoulomb : public TermDependsOnlyOnParticleSet, public ForceContribution
{
  using PeriodicHandlerType  = PeriodicCoulombSingleton::PeriodicHandlerType;
  using GridBaseAlias       = PeriodicCoulombSingleton::GridBaseAlias;
  using RadialSplineType = PeriodicCoulombSingleton::RadialSplineType;
  using fullPrecisionReal      = PeriodicHandlerType::fullPrecisionReal;
  using OffloadRadialTable  = Cubic1DLinearTable<PeriodicCoulombSingleton::coordRealType>;

  std::shared_ptr<const PeriodicHandlerType> lr_intra_;
  std::shared_ptr<const RadialSplineType> rVs;
  std::shared_ptr<const OffloadRadialTable> rv_offload_spline;
  std::shared_ptr<const PeriodicHandlerType> dAA;
  std::shared_ptr<const RadialSplineType> rv_force_spline;

  bool is_enabled;
  bool NeedsSetup;
  int SourceHandle;
  int target_species_count;
  int ChargeSlot;
  int MemberSlot;
  int CenterTotal;
  Result_t constEnergy;
  WorkFloatType cutoffRadius;
  std::string ParticleRefName;

  std::vector<WorkFloatType> Zat, spec_charge;
  std::shared_ptr<Vector<WorkFloatType, PageLockedMappedAllocator<WorkFloatType>>> charge_offload;

  std::vector<int> SpeciesCount;
  std::vector<int> SpeciesOfCenter;

  Table2D<WorkFloatType> SR2;
  Vector<WorkFloatType> dSR;
  Vector<ComplexNum> phase_delta_buffer;
  bool ForcesEnabled;
  const bool is_planar;


  ParticleSystem& Ps;

  SymmetricTensor<WorkFloatType, CORE_DIM> ion_stress_memo_;
  ParticleSystem::ParticleCoordList ion_stress_memo_pos_;
  FullTensor<WorkFloatType, CORE_DIM> ion_stress_memo_lattice_;
  bool ion_stress_memo_valid_ = false;

  PeriodicIntraCoulomb(ParticleSystem& ref, bool active, bool with_forces, BackendKind backend, size_t offload_row_block = 64);

  ~PeriodicIntraCoulomb() override;

  std::string classIdentifier() const override { return "PeriodicIntraCoulomb"; }

  Result_t tally_walker_energies(ParticleSystem& P) override;

  void batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                   const RefListWithHead<ParticleSystem>& particle_sets) const override;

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

  void refreshSource(ParticleSystem& s) override;

  bool put(xmlNodePtr cur) override { return true; }

  bool get(std::ostream& os) const override
  {
    os << "PeriodicIntraCoulomb potential: " << ParticleRefName;
    return true;
  }

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const override;

  void notifyPerParticleListener() override;


  Result_t evalShortRange(const ParticleSystem& P) const;

  static std::vector<Result_t> batch_evalShortRange_offload(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                 const RefListWithHead<ParticleSystem>& particle_sets);

  Result_t evalLongRange(const ParticleSystem& P) const;
  Result_t evalShortRangeWithForces(ParticleSystem& P);
  Result_t evalLongRangeWithForces(ParticleSystem& P);
  Result_t evalConstEnergy(bool print_report = true);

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

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  WorkFloatType get_lattice_sum() const { return lattice_sum_; }

private:
  WorkFloatType lattice_sum_;

  const bool offload_enabled_;
  const size_t offload_row_block_;
  const int dist_intra_ID;
  WallTimer& long_range_timer_;
  WallTimer& short_range_timer_;
  WallTimer& offload_stopwatch_;

  struct PeriodicIntraCoulombBatchScratch;
  WorkspaceHandle<PeriodicIntraCoulombBatchScratch> batch_scratch_handle_;

  void initSplit(ParticleSystem& ref_particle_set);

  void setupPassiveSource(ParticleSystem& ref);

  void evalPerParticleConstEnergy(Vector<WorkFloatType>& const_energy_pp) const;

  static Table2D<PeriodicIntraCoulomb::Result_t> batch_evalShortRangePerParticle_offload(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                                     const RefListWithHead<ParticleSystem>& particle_sets);

  static Table2D<PeriodicIntraCoulomb::WorkFloatType> batch_evalShortRangePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                             const RefListWithHead<ParticleSystem>& particle_sets);
};

}
#endif
