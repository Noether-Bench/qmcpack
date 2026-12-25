

#include "MCHamiltonians/ValueHooks.hpp"
#include <ParticleSystem.h>
#include <Distances/SeparationTable.h>
#include <WorkspacePool.h>
#include "LocalCorePotential.h"
#include "MiscTools/IterHelpers.h"

namespace simlib
{

struct LocalCorePotential::LocalCoreBatchResource : public ReusableObject
{
  LocalCoreBatchResource() : ReusableObject("LocalCorePotential") {}

  std::unique_ptr<ReusableObject> makeReplica() const override
  {
    return std::make_unique<LocalCoreBatchResource>(*this);
  }

  Vector<WorkFloatType> elec_samples;
  Vector<WorkFloatType> ion_samples;
};

LocalCorePotential::LocalCorePotential(const ParticleSystem& ion_pset_ptr, ParticleSystem& els) : IonSetRef(ion_pset_ptr), ElecSet(els), IonRef(ion_pset_ptr)
{
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(ion_pset_ptr, els);
  IonCount      = ion_pset_ptr.particleCount();
  distTableIndex = els.attachDistTable(ion_pset_ptr);
  RadialSet.resize(ion_pset_ptr.speciesRegistry().particleCount());
  PP.resize(IonCount, nullptr);
  EffectiveCharge.resize(IonCount, 0.0);
  groupEffectiveCharge.resize(ion_pset_ptr.speciesRegistry().particleCount(), 0);
}

void LocalCorePotential::registerResources(WorkspacePool& resource_bundle) const
{
  auto fresh_workspace        = std::make_unique<LocalCoreBatchResource>();
  auto resource_slot = resource_bundle.registerWorkspace(std::move(fresh_workspace));
}

void LocalCorePotential::borrowResource(WorkspacePool& resource_bundle,
                                       const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& O_head          = operator_batch.getDowncastHead<LocalCorePotential>();
  O_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<LocalCoreBatchResource>();
}

void LocalCorePotential::returnResource(WorkspacePool& resource_bundle,
                                       const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& O_head = operator_batch.getDowncastHead<LocalCorePotential>();
  resource_bundle.returnWorkspace(O_head.batch_scratch_handle_);
}

void LocalCorePotential::add(int speciesOrdinal, std::unique_ptr<RadialSplinePotential>&& short_pot, WorkFloatType z)
{
  for (int iat = 0; iat < PP.size(); iat++)
  {
    if (IonSetRef.SpeciesIndex[iat] == speciesOrdinal)
    {
      PP[iat]   = short_pot.get();
      EffectiveCharge[iat] = z;
    }
  }
  RadialSet[speciesOrdinal] = std::move(short_pot);
  groupEffectiveCharge[speciesOrdinal] = z;
}



LocalCorePotential::Result_t LocalCorePotential::tally_walker_energies(ParticleSystem& P)
{
  {
    const auto& dist_table_ref(P.getCrossDistTable(distTableIndex));
    stored_value_             = 0.0;
    const size_t NumElec = P.particleCount();
    for (size_t iel = 0; iel < NumElec; ++iel)
    {
      const auto& pair_separation = dist_table_ref.distanceRowAt(iel);
      Result_t energy_sum(0);
      for (size_t iat = 0; iat < IonCount; ++iat)
        if (PP[iat] != nullptr)
          energy_sum += PP[iat]->evaluateSpline(pair_separation[iat]) * EffectiveCharge[iat] / pair_separation[iat];
      stored_value_ -= energy_sum;
    }
  }
  return stored_value_;
}

void LocalCorePotential::batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                              const RefListWithHead<ParticleSystem>& particle_sets,
                                              const std::vector<ValueHookVector<WorkFloatType>>& observers,
                                              const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) const
{
  auto& o_head = operator_batch.getDowncastHead<LocalCorePotential>();
  auto& p_head = particle_sets.getHead();
  assert(this == &operator_batch.getHead());

  auto electron_quantity          = p_head.particleCount();
  auto& name                  = o_head.tally_label_;
  auto& batch_resource                = o_head.batch_scratch_handle_.fetchResource();
  Vector<WorkFloatType>& elec_sample = batch_resource.elec_samples;
  Vector<WorkFloatType>& ion_sample = batch_resource.ion_samples;
  elec_sample.resize(electron_quantity);
  ion_sample.resize(IonCount);
  auto distTableIndex    = o_head.distTableIndex;
  auto IonCount         = o_head.IonCount;
  auto& EffectiveCharge           = o_head.EffectiveCharge;
  auto eval_one_walker = [name, &elec_sample, &ion_sample, distTableIndex, IonCount,
                          EffectiveCharge](int walker_slot, const ParticleSystem& particle_set, const auto& PP,
                                const std::vector<ValueHookVector<WorkFloatType>>& observers,
                                const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) -> Result_t {
    const auto& dist_table_ref(particle_set.getCrossDistTable(distTableIndex));
    Result_t value = 0.0;
    std::fill(elec_sample.begin(), elec_sample.end(), 0.0);
    std::fill(ion_sample.begin(), ion_sample.end(), 0.0);

    for (int iel = 0; iel < particle_set.particleCount(); ++iel)
    {
      const auto& pair_separation = dist_table_ref.distanceRowAt(iel);
      Result_t energy_sum(0), pair_energy;
      for (int iat = 0; iat < IonCount; ++iat)
        if (PP[iat] != nullptr)
        {
          pair_energy = -0.5 * PP[iat]->evaluateSpline(pair_separation[iat]) * EffectiveCharge[iat] / pair_separation[iat];
          ion_sample[iat] += pair_energy;
          elec_sample[iel] += pair_energy;
          energy_sum += pair_energy;
        }
      value += energy_sum;
    }
    value *= 2.0;

    for (const ValueHookVector<WorkFloatType>& probe : observers)
      probe.print_report(walker_slot, name, elec_sample);
    for (const ValueHookVector<WorkFloatType>& ion_observer : ion_observers)
      ion_observer.print_report(walker_slot, name, ion_sample);

    return value;
  };
  for (int iw = 0; iw < operator_batch.size(); ++iw)
  {
    auto& local_core_ref  = operator_batch.getDowncastElement<LocalCorePotential>(iw);
    local_core_ref.stored_value_ = eval_one_walker(iw, particle_sets[iw], PP, observers, ion_observers);
  }
}

void LocalCorePotential::accumulateIonForceTerms(ParticleSystem& P,
                                         ParticleSystem& ion_pset_ptr,
                                         TrialWF& psi,
                                         ParticleSystem::ParticleCoordList& direct_terms,
                                         ParticleSystem::ParticleCoordList& basis_terms)
{
  const auto& dist_table_ref(P.getCrossDistTable(distTableIndex));
  stored_value_             = 0.0;
  const size_t NumElec = P.particleCount();
  for (size_t iel = 0; iel < NumElec; ++iel)
  {
    const auto& pair_separation = dist_table_ref.distanceRowAt(iel);
    const auto& dr   = dist_table_ref.getShiftRow(iel);
    Result_t energy_sum(0);
    WorkFloatType v(0.0), dv(0.0), d2v(0.0);
    WorkFloatType force_coeff(0.0);
    WorkFloatType inv_radius(1.0);
    for (size_t iat = 0; iat < IonCount; ++iat)
    {
      if (PP[iat] != nullptr)
      {
        inv_radius = 1.0 / pair_separation[iat];
        v    = PP[iat]->evaluateSpline(pair_separation[iat], dv, d2v);
        force_coeff = -EffectiveCharge[iat] * (dv - v * inv_radius) * inv_radius;
        direct_terms[iat] += force_coeff * dr[iat] * inv_radius;
        energy_sum += -EffectiveCharge[iat] * v * inv_radius;
      }
    }
    stored_value_ += energy_sum;
  }
}



LocalCorePotential::Result_t LocalCorePotential::evaluateReference(ParticleSystem& P)
{
  const auto& dist_table_ref(P.getCrossDistTable(distTableIndex));
  stored_value_             = 0.0;
  const size_t NumElec = P.particleCount();
  for (size_t iel = 0; iel < NumElec; ++iel)
  {
    const auto& pair_separation = dist_table_ref.distanceRowAt(iel);
    Result_t energy_sum(0);
    for (size_t iat = 0; iat < IonCount; ++iat)
      if (PP[iat] != nullptr)
        energy_sum += PP[iat]->evaluateSpline(pair_separation[iat]) * EffectiveCharge[iat] / pair_separation[iat];
    stored_value_ -= energy_sum;
  }
  return stored_value_;
}

std::unique_ptr<HamiltonianTerm> LocalCorePotential::makeReplica(ParticleSystem& qp) const
{
  std::unique_ptr<LocalCorePotential> copied_instance = std::make_unique<LocalCorePotential>(IonSetRef, qp);

  for (int ig = 0; ig < RadialSet.size(); ++ig)
  {
    if (RadialSet[ig])
    {
      copied_instance->add(ig, std::unique_ptr<RadialSplinePotential>(RadialSet[ig]->makeReplica()), groupEffectiveCharge[ig]);
    }
  }
  return copied_instance;
}
}
