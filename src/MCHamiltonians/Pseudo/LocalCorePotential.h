

#ifndef SIMLIB_LOCAL_CORE_POTENTIAL_H
#define SIMLIB_LOCAL_CORE_POTENTIAL_H
#include <ParticleSystem.h>
#include "MCHamiltonians/HamiltonianTerm.h"
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/RadialLinearSpline.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"
#include <Distances/SeparationTable.h>

namespace simlib
{

struct LocalCorePotential : public TermDependsOnlyOnParticleSet
{
  using GridBaseAlias            = Grid1DBase<WorkFloatType>;
  using RadialSplinePotential = Cubic1DFunctor<WorkFloatType>;

  struct LocalCoreBatchResource;

  const ParticleSystem& IonSetRef;
  int IonCount;
  int distTableIndex;
  WorkFloatType radial_pot_value;
  std::vector<std::unique_ptr<RadialSplinePotential>> RadialSet;
  std::vector<RadialSplinePotential*> PP;
  std::vector<WorkFloatType> EffectiveCharge;
  std::vector<WorkFloatType> groupEffectiveCharge;
  Vector<WorkFloatType> ion_pot_buffer;
  const ParticleSystem& ElecSet;
  const ParticleSystem& IonRef;

  LocalCorePotential(const ParticleSystem& ion_pset_ptr, ParticleSystem& els);

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  std::string classIdentifier() const override { return "LocalCorePotential"; }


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


  Result_t evaluateReference(ParticleSystem& P);

  bool put(xmlNodePtr cur) override { return true; }

  bool get(std::ostream& os) const override
  {
    os << "LocalCorePotential: " << IonSetRef.displayName();
    return true;
  }

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& P) const override;

  void add(int speciesOrdinal, std::unique_ptr<RadialSplinePotential>&& short_pot, WorkFloatType z);
private:
  WorkspaceHandle<LocalCoreBatchResource> batch_scratch_handle_;
};
}
#endif
