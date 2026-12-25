
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpinOrbitPseudopotential.h"
#include "MiscTools/IterHelpers.h"
#include "MCHamiltonians/IonPairJob.h"
#include <WorkspacePool.h>
#include <optional>

namespace simlib
{

struct SpinOrbitPseudopotential::SpinOrbitMultiWalkerResource : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override
  {
    return std::make_unique<SpinOrbitMultiWalkerResource>(*this);
  }

  SpinOrbitMultiWalkerResource() : ReusableObject("SpinOrbitPseudopotential") {}

  WorkspacePool resource_bundle{"SOPPcollection"};

  Table2D<WorkFloat> elec_samples;
  Table2D<WorkFloat> ion_samples;
};

SpinOrbitPseudopotential::SpinOrbitPseudopotential(ParticleSystem& ion_pset_ptr,
                             ParticleSystem& els,
                             SpinIntegration spin_integration,
                             bool use_virtual_pset)
    : random_source_(nullptr),
      ion_set_ref_(ion_pset_ptr),
      vp_(use_virtual_pset ? std::make_unique<ProbeParticleSet>(els) : nullptr),
      use_spin_sum_(spin_integration == SpinIntegration::Exact)
{
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(ion_set_ref_, els);
  dist_table_index_ = els.attachDistTable(ion_set_ref_);
  pp_.resize(ion_set_ref_.particleCount(), nullptr);
  components_.resize(ion_set_ref_.speciesRegistry().particleCount());
  pair_jobs_.resize(els.species_total());
  for (size_t ig = 0; ig < els.species_total(); ig++)
    pair_jobs_[ig].reserve(2 * els.species_population(ig));
}

SpinOrbitPseudopotential::SpinOrbitPseudopotential(const SpinOrbitPseudopotential& spin_orbit_source, ParticleSystem& els)
    : random_source_(nullptr),
      ion_set_ref_(spin_orbit_source.ion_set_ref_),
      vp_(spin_orbit_source.vp_ ? std::make_unique<ProbeParticleSet>(els, spin_orbit_source.vp_->countDistTables()) : nullptr),
      use_spin_sum_(spin_orbit_source.use_spin_sum_)
{
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(ion_set_ref_, els);
  dist_table_index_ = els.attachDistTable(ion_set_ref_);
  pp_.resize(ion_set_ref_.particleCount(), nullptr);
  components_.resize(ion_set_ref_.speciesRegistry().particleCount());
  pair_jobs_.resize(els.species_total());
  for (size_t ig = 0; ig < els.species_total(); ig++)
    pair_jobs_[ig].reserve(2 * els.species_population(ig));
  for (int ig = 0; ig < spin_orbit_source.components_.size(); ++ig)
    if (spin_orbit_source.components_[ig])
      attachGroupComponent(ig, std::unique_ptr<SpinOrbitComponent>(spin_orbit_source.components_[ig]->makeReplica(els)));
}

SpinOrbitPseudopotential::~SpinOrbitPseudopotential() = default;

std::unique_ptr<HamiltonianTerm> SpinOrbitPseudopotential::makeReplica(ParticleSystem& qp, TrialWF& psi) const
{
  return std::make_unique<SpinOrbitPseudopotential>(*this, qp);
}

void SpinOrbitPseudopotential::attachGroupComponent(int speciesOrdinal, std::unique_ptr<SpinOrbitComponent>&& short_pot)
{
  for (int iat = 0; iat < pp_.size(); iat++)
    if (ion_set_ref_.SpeciesIndex[iat] == speciesOrdinal)
      pp_[iat] = short_pot.get();
  components_[speciesOrdinal] = std::move(short_pot);
}

void SpinOrbitPseudopotential::registerResources(WorkspacePool& resource_bundle) const
{
  auto fresh_workspace = std::make_unique<SpinOrbitMultiWalkerResource>();
  if (vp_)
    vp_->registerResources(fresh_workspace->resource_bundle);
  auto resource_slot = resource_bundle.registerWorkspace(std::move(fresh_workspace));
}

void SpinOrbitPseudopotential::borrowResource(WorkspacePool& resource_bundle,
                                    const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& O_head          = operator_batch.getDowncastHead<SpinOrbitPseudopotential>();
  O_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<SpinOrbitMultiWalkerResource>();
}

void SpinOrbitPseudopotential::returnResource(WorkspacePool& resource_bundle,
                                    const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& O_head = operator_batch.getDowncastHead<SpinOrbitPseudopotential>();
  resource_bundle.returnWorkspace(O_head.batch_scratch_handle_);
}

SpinOrbitPseudopotential::Result_t SpinOrbitPseudopotential::evaluateWithoutTmoves(TrialWF& psi, ParticleSystem& P)
{
  evaluateKernel(psi, P, true);
  return stored_value_;
}

void SpinOrbitPseudopotential::evaluateKernel(TrialWF& psi, ParticleSystem& P, bool retain_grid)
{
  stored_value_ = 0.0;
  if (!retain_grid)
    for (int ipp = 0; ipp < components_.size(); ipp++)
      if (components_[ipp])
        components_[ipp]->rotateKnotGrid(drawOrientationTensor(*random_source_));

  const auto& ble = P.getCrossDistTable(dist_table_index_);

  for (int jel = 0; jel < P.particleCount(); jel++)
  {
    const auto& pair_separation  = ble.distanceRowAt(jel);
    const auto& pair_displacements = ble.getShiftRow(jel);
    for (int iat = 0; iat < pp_.size(); iat++)
      if (pp_[iat] != nullptr && pair_separation[iat] < pp_[iat]->radiusBound())
        stored_value_ += use_spin_sum_
            ? pp_[iat]->evaluateOneSpinSumIntegration(P, *vp_, iat, psi, jel, pair_separation[iat], -pair_displacements[iat])
            : pp_[iat]->evaluatePairPotential(P, vp_ ? makeNullableRef<ProbeParticleSet>(*vp_) : std::nullopt, iat, psi, jel,
                                    pair_separation[iat], -pair_displacements[iat]);
  }
}

void SpinOrbitPseudopotential::batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                const RefListWithHead<TrialWF>& wavefunction_batch,
                                const RefListWithHead<ParticleSystem>& particle_sets) const
{
  batch_evaluateKernel(operator_batch, wavefunction_batch, particle_sets, std::nullopt, false);
}

void SpinOrbitPseudopotential::batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                           const RefListWithHead<TrialWF>& wavefunction_batch,
                                           const RefListWithHead<ParticleSystem>& particle_sets,
                                           const std::vector<ValueHookVector<WorkFloat>>& observers,
                                           const std::vector<ValueHookVector<WorkFloat>>& ion_observer_lists) const
{
  std::optional<ValueHookOption<WorkFloat>> listener_opts(std::in_place, observers, ion_observer_lists);
  batch_evaluateKernel(operator_batch, wavefunction_batch, particle_sets, listener_opts, false);
}

void SpinOrbitPseudopotential::batch_evaluateKernel(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                    const RefListWithHead<TrialWF>& wavefunction_batch,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    const std::optional<ValueHookOption<WorkFloat>> observers,
                                    bool retain_grid)
{
  auto& O_head           = operator_batch.getDowncastHead<SpinOrbitPseudopotential>();
  ParticleSystem& pset_head = particle_sets.getHead();
  const size_t nw          = operator_batch.size();

  auto build_walker_jobs = [retain_grid](SpinOrbitPseudopotential& O, const ParticleSystem& P) {
    if (!retain_grid)
      for (size_t ipp = 0; ipp < O.components_.size(); ipp++)
        if (O.components_[ipp])
          O.components_[ipp]->rotateKnotGrid(drawOrientationTensor(*O.random_source_));

    const auto& ble = P.getCrossDistTable(O.dist_table_index_);
    for (size_t ig = 0; ig < P.species_total(); ig++)
    {
      auto& nlpp_job_list = O.pair_jobs_[ig];
      nlpp_job_list.clear();

      for (size_t jel = P.first(ig); jel < P.last(ig); jel++)
      {
        const auto& pair_separation    = ble.distanceRowAt(jel);
        const auto& pair_displacements = ble.getShiftRow(jel);
        for (size_t iat = 0; iat < O.pp_.size(); iat++)
          if (O.pp_[iat] != nullptr && pair_separation[iat] < O.pp_[iat]->radiusBound())
            nlpp_job_list.emplace_back(iat, jel, pair_separation[iat], -pair_displacements[iat]);
      }
    }
    O.stored_value_ = 0.0;
  };

  for (size_t iw = 0; iw < nw; iw++)
    build_walker_jobs(operator_batch.getDowncastElement<SpinOrbitPseudopotential>(iw), particle_sets[iw]);

  if (observers)
  {
    auto& elec_samples = O_head.batch_scratch_handle_.fetchResource().elec_samples;
    auto& ion_samples = O_head.batch_scratch_handle_.fetchResource().ion_samples;
    elec_samples.resize(nw, pset_head.particleCount());
    ion_samples.resize(nw, O_head.ion_set_ref_.particleCount());
  }

  auto pseudo_comp_iter = std::find_if(O_head.components_.begin(), O_head.components_.end(), [](auto& ptr) { return bool(ptr); });
  assert(pseudo_comp_iter != std::end(O_head.components_));

  RefList<SpinOrbitPseudopotential> spin_orbit_potential_list;
  RefListWithHead<SpinOrbitComponent> spin_orbit_component_list(**pseudo_comp_iter);
  RefListWithHead<ParticleSystem> particle_set_list(pset_head);
  RefListWithHead<TrialWF> trial_wf_list(wavefunction_batch.getHead());

  RefList<const IonPairJob<WorkFloatType>> job_list;
  RefList<ProbeParticleSet> vp_group;
  std::vector<WorkFloatType> pair_potentials(nw);

  spin_orbit_potential_list.reserve(nw);
  spin_orbit_component_list.reserve(nw);
  particle_set_list.reserve(nw);
  trial_wf_list.reserve(nw);
  job_list.reserve(nw);
  std::vector<size_t> active_walker_list;
  active_walker_list.reserve(nw);

  for (size_t ig = 0; ig < pset_head.species_total(); ig++)
  {
    TrialWF::batch_setupGroup(wavefunction_batch, particle_sets, ig);

    size_t max_job_count = 0;
    for (size_t iw = 0; iw < nw; iw++)
    {
      const auto& O = operator_batch.getDowncastElement<SpinOrbitPseudopotential>(iw);
      max_job_count  = std::max(max_job_count, O.pair_jobs_[ig].size());
    }

    for (size_t job_index = 0; job_index < max_job_count; job_index++)
    {
      spin_orbit_potential_list.clear();
      spin_orbit_component_list.clear();
      particle_set_list.clear();
      trial_wf_list.clear();
      job_list.clear();
      active_walker_list.clear();
      vp_group.reserve(nw);
      for (size_t iw = 0; iw < nw; iw++)
      {
        auto& O = operator_batch.getDowncastElement<SpinOrbitPseudopotential>(iw);
        if (job_index < O.pair_jobs_[ig].size())
        {
          const auto& job = O.pair_jobs_[ig][job_index];
          spin_orbit_potential_list.push_back(O);
          active_walker_list.push_back(iw);
          spin_orbit_component_list.push_back(*O.pp_[job.ion_ordinal]);
          particle_set_list.push_back(particle_sets[iw]);
          if (O.vp_)
            vp_group.push_back(*O.vp_);
          trial_wf_list.push_back(wavefunction_batch[iw]);
          job_list.push_back(job);
        }
      }

      if (O_head.use_spin_sum_)
        SpinOrbitComponent::batch_evaluateOneSpinSumIntegration(spin_orbit_component_list, particle_set_list,
                                                           {*O_head.vp_, std::move(vp_group)}, trial_wf_list, job_list,
                                                           pair_potentials, O_head.batch_scratch_handle_.fetchResource().resource_bundle);
      else if (O_head.vp_)
        SpinOrbitComponent::batch_evaluatePairPotential(spin_orbit_component_list, particle_set_list, {*O_head.vp_, std::move(vp_group)}, trial_wf_list,
                                       job_list, pair_potentials, O_head.batch_scratch_handle_.fetchResource().resource_bundle);
      else
        for (size_t j = 0; j < spin_orbit_component_list.size(); j++)
          pair_potentials[j] =
              spin_orbit_component_list[j].evaluatePairPotential(particle_set_list[j], std::nullopt, job_list[j].get().ion_ordinal, trial_wf_list[j],
                                                  job_list[j].get().electron_slot, job_list[j].get().pair_dist,
                                                  job_list[j].get().ion_electron_offset);


      for (size_t j = 0; j < spin_orbit_potential_list.size(); j++)
        spin_orbit_potential_list[j].get().stored_value_ += pair_potentials[j];

      if (!observers)
        continue;

      auto& elec_samples = O_head.batch_scratch_handle_.fetchResource().elec_samples;
      auto& ion_samples  = O_head.batch_scratch_handle_.fetchResource().ion_samples;
      for (size_t j = 0; j < job_list.size(); j++)
      {
        const IonPairJob<WorkFloatType>& job = job_list[j];
        elec_samples(active_walker_list[j], job.electron_slot) += pair_potentials[j];
        ion_samples(active_walker_list[j], job.ion_ordinal) += pair_potentials[j];
      }
    }
  }

  if (observers)
  {
    auto& elec_samples  = O_head.batch_scratch_handle_.fetchResource().elec_samples;
    auto& ion_samples  = O_head.batch_scratch_handle_.fetchResource().ion_samples;
    int electron_quantity = pset_head.particleCount();
    for (int iw = 0; iw < nw; iw++)
    {
      Vector<WorkFloat> elec_sample(elec_samples.begin(iw), electron_quantity);
      Vector<WorkFloat> ion_sample(ion_samples.begin(iw), O_head.ion_set_ref_.particleCount());
      for (const ValueHookVector<WorkFloat>& probe : observers->electron_hooks)
        probe.print_report(iw, O_head.displayName(), elec_sample);
      for (const ValueHookVector<WorkFloat>& probe : observers->ion_hooks)
        probe.print_report(iw, O_head.displayName(), ion_sample);
    }
    elec_samples = 0.0;
    ion_samples = 0.0;
  }
}

SpinOrbitPseudopotential::Result_t SpinOrbitPseudopotential::tally_walker_energies(TrialWF& psi, ParticleSystem& P)
{
  evaluateKernel(psi, P, false);
  return stored_value_;
}

SpinOrbitPseudopotential::Result_t SpinOrbitPseudopotential::evaluateValueWithParamDerivs(TrialWF& psi,
                                                                   ParticleSystem& P,
                                                                   const TunableParamSet& optimizable_params,
                                                                   const Vector<ValueType>& logpsi_param_derivs,
                                                                   Vector<ValueType>& param_deriv_local_op)
{
  stored_value_ = 0.0;
  for (int ipp = 0; ipp < components_.size(); ipp++)
    if (components_[ipp])
      components_[ipp]->rotateKnotGrid(drawOrientationTensor(*random_source_));

  const auto& ble = P.getCrossDistTable(dist_table_index_);
  for (int jel = 0; jel < P.particleCount(); jel++)
  {
    const auto& pair_separation  = ble.distanceRowAt(jel);
    const auto& pair_displacements = ble.getShiftRow(jel);
    for (int iat = 0; iat < pp_.size(); iat++)
      if (pp_[iat] != nullptr && pair_separation[iat] < pp_[iat]->radiusBound())
      {
        if (use_spin_sum_)
          stored_value_ +=
              pp_[iat]->evaluateValueAndDerivativesSpinSumIntegration(P, *vp_, iat, psi, jel, pair_separation[iat], -pair_displacements[iat],
                                                                        optimizable_params, logpsi_param_derivs, param_deriv_local_op);

        else
          stored_value_ +=
              pp_[iat]->evaluateValueWithParamDerivs(P, vp_ ? makeNullableRef<ProbeParticleSet>(*vp_) : std::nullopt,
                                                    {iat, jel, pair_separation[iat], -pair_displacements[iat]}, psi,
                                                    optimizable_params, logpsi_param_derivs, param_deriv_local_op);
      }
  }
  return stored_value_;
}

}
