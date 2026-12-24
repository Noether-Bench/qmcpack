

#include "PairwiseCoulomb.h"
#include <numeric>
#include <ReusableObject.h>
#include <WorkspacePool.h>

namespace simlib
{
using WP       = WalkerSlots::SlotIndex;
using Result_t = PairwiseCoulomb::Result_t;

struct PairwiseCoulomb::PairwiseBatchResource : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override
  {
    return std::make_unique<PairwiseBatchResource>(*this);
  }

  PairwiseBatchResource() : ReusableObject("PairwiseCoulomb") {}

  Vector<WorkFloatType> set_a_buffer;
  Vector<WorkFloatType> set_b_buffer;
};

PairwiseCoulomb::PairwiseCoulomb(ParticleSystem& s, SourceMotion motion, bool with_forces, bool copy)
    : ForceContribution(s, s),
      Pa(s),
      Pb(s),
      distTableIndex(s.attachDistTable(s, DistTableMode::NO_MODES)),
      is_same_set(true),
      is_enabled(motion == SourceMotion::Mobile),
      ForcesEnabled(with_forces)
{
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(s, s);
  numCenters = s.particleCount();
  output_prefix_  = "F_AA";

  if (!is_enabled)
  {
    if (!copy)
      s.update();
    stored_value_ = evaluateSelfPairs(s.getSelfDistTable(distTableIndex), s.Z.head_ptr());
    if (ForcesEnabled)
      evaluateSelfPairForces(s.getSelfDistTable(distTableIndex), s.Z.head_ptr());
  }
}

PairwiseCoulomb::PairwiseCoulomb(ParticleSystem& s, ParticleSystem& t, SourceMotion motion, bool copy)
    : ForceContribution(s, t),
      Pa(s),
      Pb(t),
      distTableIndex(t.attachDistTable(s)),
      is_same_set(false),
      is_enabled(motion == SourceMotion::Mobile),
      ForcesEnabled(false)
{
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(s, t);
  numCenters = s.particleCount();
}

std::unique_ptr<HamiltonianTerm> PairwiseCoulomb::makeReplica(ParticleSystem& qp) const
{
  if (is_same_set)
  {
    if (is_enabled)
      return std::make_unique<PairwiseCoulomb>(qp, SourceMotion::Mobile, ForcesEnabled);
    else
      return std::make_unique<PairwiseCoulomb>(Pa, SourceMotion::Fixed, ForcesEnabled, true);
  }
  else
    return std::make_unique<PairwiseCoulomb>(Pa, qp, is_enabled ? SourceMotion::Mobile : SourceMotion::Fixed);
}

void PairwiseCoulomb::registerResources(WorkspacePool& resource_bundle) const
{
  auto resource = std::make_unique<PairwiseBatchResource>();
  resource->set_a_buffer.resize(numCenters);
  if (!is_same_set)
    resource->set_b_buffer.resize(Pb.particleCount());
  resource_bundle.registerWorkspace(std::move(resource));
}

void PairwiseCoulomb::borrowResource(WorkspacePool& resource_bundle,
                                       const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  operator_batch.getDowncastHead<PairwiseCoulomb>().batch_scratch_handle_ =
      resource_bundle.borrowWorkspace<PairwiseBatchResource>();
}

void PairwiseCoulomb::returnResource(WorkspacePool& resource_bundle,
                                       const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  resource_bundle.returnWorkspace(operator_batch.getDowncastHead<PairwiseCoulomb>().batch_scratch_handle_);
}

Result_t PairwiseCoulomb::evaluateSelfPairs(const SeparationTableAA& d, const ParticleRealList* restrict Z)
{
  Result_t res = 0.0;
  {
    SeparationTable::SeparationRow pair_separation(numCenters);
    SeparationTable::ShiftRow pair_displacements(numCenters);
    for (size_t iat = 1; iat < numCenters; ++iat)
    {
      d.fillSepRow(d.get_source_particles(), iat, pair_separation, pair_displacements, 0, iat);
      Result_t q = Z[iat];
      for (size_t j = 0; j < iat; ++j)
        res += q * Z[j] / pair_separation[j];
    }
  }
  return res;
}

void PairwiseCoulomb::evaluateSelfPairForces(const SeparationTableAA& d, const ParticleRealList* restrict Z)
{
  ion_forces_ = 0.0;
  SeparationTable::SeparationRow pair_separation(numCenters);
  SeparationTable::ShiftRow pair_displacements(numCenters);
  for (size_t iat = 1; iat < numCenters; ++iat)
  {
    d.fillSepRow(d.get_source_particles(), iat, pair_separation, pair_displacements, 0, iat);
    Result_t q = Z[iat];
    for (size_t j = 0; j < iat; ++j)
    {
      ion_forces_[iat] += -q * Z[j] * pair_displacements[j] / (pair_separation[j] * pair_separation[j] * pair_separation[j]);
      ion_forces_[j] -= -q * Z[j] * pair_displacements[j] / (pair_separation[j] * pair_separation[j] * pair_separation[j]);
    }
  }
}

Result_t PairwiseCoulomb::evaluateCrossPairs(const SeparationTableAB& d,
                                      const ParticleRealList* restrict Za,
                                      const ParticleRealList* restrict Zb)
{
  constexpr Result_t cnil(0);
  Result_t res = cnil;
  {
    const size_t targetCount = d.targets();
    for (size_t b = 0; b < targetCount; ++b)
    {
      const auto& pair_separation = d.distanceRowAt(b);
      Result_t e       = cnil;
      for (size_t a = 0; a < numCenters; ++a)
        e += Za[a] / pair_separation[a];
      res += e * Zb[b];
    }
  }
  return res;
}

Result_t PairwiseCoulomb::evaluate_self_samples(const SeparationTableAA& d,
                                         const ParticleRealList* restrict Z,
                                         Vector<WorkFloatType>& set_a_values)
{
  Result_t res = 0.0;
  Result_t pair_energy;
  int center_count = d.atom_list();
  std::fill(set_a_values.begin(), set_a_values.end(), 0.0);
  SeparationTable::SeparationRow pair_separation(center_count);
  SeparationTable::ShiftRow pair_displacements(center_count);

  for (size_t iat = 1; iat < center_count; ++iat)
  {
    d.fillSepRow(d.get_source_particles(), iat, pair_separation, pair_displacements, 0, iat);
    Result_t q = Z[iat];
    for (size_t j = 0; j < iat; ++j)
    {
      pair_energy = 0.5 * q * Z[j] / pair_separation[j];
      set_a_values[iat] += pair_energy;
      set_a_values[j] += pair_energy;
      res += pair_energy;
    }
  }
  res *= 2.0;
  return res;
}

Result_t PairwiseCoulomb::evaluate_cross_samples(const SeparationTableAB& d,
                                         const ParticleRealList* restrict Za,
                                         const ParticleRealList* restrict Zb,
                                         Vector<WorkFloatType>& set_a_values,
                                         Vector<WorkFloatType>& set_b_values)
{
  Result_t res = 0.0;
  Result_t pair_energy;
  std::fill(set_a_values.begin(), set_a_values.end(), 0.0);
  std::fill(set_b_values.begin(), set_b_values.end(), 0.0);
  const size_t target_count = d.targets();
  const int source_total    = d.source_spec();
  for (size_t b = 0; b < target_count; ++b)
  {
    const auto& pair_separation = d.distanceRowAt(b);
    Result_t z       = 0.5 * Zb[b];
    for (size_t a = 0; a < source_total; ++a)
    {
      pair_energy = z * Za[a] / pair_separation[a];
      set_b_values[b] += pair_energy;
      set_a_values[a] += pair_energy;
      res += pair_energy;
    }
  }
  res *= 2.0;
  return res;
}

void PairwiseCoulomb::batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                              const RefListWithHead<ParticleSystem>& particle_sets,
                                              const std::vector<ValueHookVector<WorkFloatType>>& observers,
                                              const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) const
{
  assert(this == &operator_batch.getHead());
  auto& o_head              = operator_batch.getDowncastHead<PairwiseCoulomb>();
  auto& batch_resource                = o_head.batch_scratch_handle_.fetchResource();
  Vector<WorkFloatType>& set_a_values = batch_resource.set_a_buffer;
  Vector<WorkFloatType>& set_b_values = batch_resource.set_b_buffer;
  const Result_t fixed_energy =
      is_same_set && !is_enabled ? evaluate_self_samples(Pa.getSelfDistTable(distTableIndex), Pa.Z.head_ptr(), set_a_values) : 0;
  for (int iw = 0; iw < operator_batch.size(); ++iw)
  {
    auto& walker_pair_op = operator_batch.getDowncastElement<PairwiseCoulomb>(iw);
    const ParticleSystem& particle_set = particle_sets[iw];
    if (is_same_set)
    {
      walker_pair_op.stored_value_ = is_enabled
          ? evaluate_self_samples(particle_set.getSelfDistTable(distTableIndex), particle_set.Z.head_ptr(), set_a_values)
          : fixed_energy;
      for (const auto& probe : is_enabled ? observers : ion_observers)
        probe.print_report(iw, tally_label_, set_a_values);
    }
    else if (walker_pair_op.is_enabled)
    {
      walker_pair_op.stored_value_ = evaluate_cross_samples(particle_set.getCrossDistTable(distTableIndex), walker_pair_op.Pa.Z.head_ptr(),
                                         particle_set.Z.head_ptr(), set_a_values, set_b_values);
      for (const auto& probe : observers)
        probe.print_report(iw, tally_label_, set_b_values);
      for (const auto& probe : ion_observers)
        probe.print_report(iw, tally_label_, set_a_values);
    }
  }
}

void PairwiseCoulomb::accumulateIonForceTerms(ParticleSystem& P,
                                         ParticleSystem& ion_pset_ptr,
                                         TrialWF& psi,
                                         ParticleSystem::ParticleCoordList& direct_terms,
                                         ParticleSystem::ParticleCoordList& basis_terms)
{
  if (!is_enabled)
    direct_terms -= ion_forces_;
}

void PairwiseCoulomb::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  registerPropertySlot(plist);
  if (ForcesEnabled)
    appendForceObservables(plist);
}

Result_t PairwiseCoulomb::tally_walker_energies(ParticleSystem& P)
{
  if (is_enabled)
  {
    if (is_same_set)
      stored_value_ = evaluateSelfPairs(P.getSelfDistTable(distTableIndex), P.Z.head_ptr());
    else
      stored_value_ = evaluateCrossPairs(P.getCrossDistTable(distTableIndex), Pa.Z.head_ptr(), P.Z.head_ptr());
  }
  return stored_value_;
}

bool PairwiseCoulomb::put(xmlNodePtr cur) { return true; }

bool PairwiseCoulomb::get(std::ostream& os) const
{
  if (distTableIndex)
    os << "CoulombAB emitter=" << Pa.displayName() << std::endl;
  else
    os << "CoulombAA emitter/target " << Pa.displayName() << std::endl;
  return true;
}

void PairwiseCoulomb::writeObservableValues(PropertyRecord& plist)
{
  HamiltonianTerm::writeObservableValues(plist);
  if (ForcesEnabled)
    fillForceObservables(plist);
}

void PairwiseCoulomb::writeParticleValues(PropertyRecord& plist, int offset)
{
  HamiltonianTerm::writeParticleValues(plist, offset);
  if (ForcesEnabled)
    fillParticleForceList(plist, offset);
}

std::string PairwiseCoulomb::classIdentifier() const { return "PairwiseCoulomb"; }

void PairwiseCoulomb::refreshSource(ParticleSystem& s)
{
  if (is_same_set)
  {
    stored_value_ = evaluateSelfPairs(s.getSelfDistTable(distTableIndex), s.Z.head_ptr());
  }
}

}
