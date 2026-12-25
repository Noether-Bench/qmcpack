

#ifndef SIMLIB_PAIRWISE_COULOMB_H
#define SIMLIB_PAIRWISE_COULOMB_H
#include <ParticleSystem.h>
#include <Distances/SeparationTable.h>
#include <Walkers/WalkerPopulation.h>
#include "MCHamiltonians/ForceEstimators/ForceContribution.h"
#include "MCHamiltonians/HamiltonianTerm.h"

namespace simlib
{
using WP = WalkerSlots::SlotIndex;


class PairwiseCoulomb : public TermDependsOnlyOnParticleSet, public ForceContribution
{
public:
  struct PairwiseBatchResource;

  enum class SourceMotion
  {
    Fixed,
    Mobile
  };

private:
  ParticleSystem& Pa;
  ParticleSystem& Pb;
  const int distTableIndex;
  const bool is_same_set;
  bool is_enabled;
  int numCenters;

  bool ForcesEnabled;

public:
  PairwiseCoulomb(ParticleSystem& s, SourceMotion motion, bool with_forces, bool copy = false);

  PairwiseCoulomb(ParticleSystem& s, ParticleSystem& t, SourceMotion motion, bool copy = false);

  std::string classIdentifier() const override;


  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) override;

  Result_t evaluateSelfPairs(const SeparationTableAA& d, const ParticleRealList* restrict Z);

  void evaluateSelfPairForces(const SeparationTableAA& d, const ParticleRealList* restrict Z);

  Result_t evaluateCrossPairs(const SeparationTableAB& d, const ParticleRealList* restrict Za, const ParticleRealList* restrict Zb);

  static Result_t evaluate_self_samples(const SeparationTableAA& d,
                                const ParticleRealList* restrict Z,
                                Vector<WorkFloatType>& elec_samples);
  static Result_t evaluate_cross_samples(const SeparationTableAB& d,
                                const ParticleRealList* restrict Za,
                                const ParticleRealList* restrict Zb,
                                Vector<WorkFloatType>& elec_samples,
                                Vector<WorkFloatType>& ion_samples);

  ~PairwiseCoulomb() override {};

  void refreshSource(ParticleSystem& s) override;
  Result_t tally_walker_energies(ParticleSystem& P) override;

  void batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              const std::vector<ValueHookVector<WorkFloatType>>& observers,
                              const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) const override;

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  void accumulateIonForceTerms(ParticleSystem& P,
                         ParticleSystem& ion_pset_ptr,
                         TrialWF& psi,
                         ParticleSystem::ParticleCoordList& direct_terms,
                         ParticleSystem::ParticleCoordList& basis_terms) override;

  bool put(xmlNodePtr cur) override;

  bool get(std::ostream& os) const override;

  void writeObservableValues(PropertyRecord& plist) override;

  void writeParticleValues(PropertyRecord& plist, int offset) override;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const override;

private:
  WorkspaceHandle<PairwiseBatchResource> batch_scratch_handle_;
};

}
#endif
