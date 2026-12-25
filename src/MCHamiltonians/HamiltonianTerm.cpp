

#include "Transport/MpiContext.h"
#include "HamiltonianTerm.h"
#include "MCHamiltonians/MCHamiltonian.h"

namespace simlib
{

HamiltonianTerm::HamiltonianTerm()
    : stored_value_(0.0),
      property_slot_(-1),
      bound_walker_(0),
      particle_class_(NO_PARTICLE_CLASS),
      energy_term_(NO_ENERGY_TERM)
{
  move_scheme_.set(BASE_MODE, 1);
}

void HamiltonianTerm::buildOneBodyStrainDerivMatrices(ParticleSystem& P,
                                                       const TrialWFDerivEvaluator& psi,
                                                       StrainDerivTables& strain_op_matrices)
{
  for (int mu = 0; mu < CORE_DIM; ++mu)
    for (int nu = 0; nu < CORE_DIM; ++nu)
      buildOneBodyStrainDerivMatrix(P, psi, mu, nu, strain_op_matrices[mu * CORE_DIM + nu]);
}

void HamiltonianTerm::setLabel(const std::string name) noexcept { tally_label_ = name; }

void HamiltonianTerm::registerResources(WorkspacePool& resource_bundle) const {}

void HamiltonianTerm::borrowResource(WorkspacePool& resource_bundle,
                                   const RefListWithHead<HamiltonianTerm>& operator_batch) const
{}

void HamiltonianTerm::returnResource(WorkspacePool& resource_bundle,
                                   const RefListWithHead<HamiltonianTerm>& operator_batch) const
{}

void HamiltonianTerm::attachRandomSource(RngInterface<FullReal>* rng) {}

void HamiltonianTerm::setEnergyTerm(EnergyTerms energy_regime)
{
  if (energyTermValid(energy_regime))
    energy_term_ = energy_regime;
  else
    RUN_ABORT("MCHamiltonainBase::setEnergyTerm\n  input energy domain is invalid");
}

void HamiltonianTerm::registerPropertySlot(PropertyRecord& plist)
{
  if (!move_scheme_[ACCUMULATE_BIT])
    property_slot_ = plist.add(tally_label_.c_str());
}

HamiltonianTerm::Result_t HamiltonianTerm::valueAt() const noexcept { return stored_value_; }

HamiltonianTerm::Result_t HamiltonianTerm::evaluateWithoutTmoves(TrialWF& psi, ParticleSystem& P)
{
  return tally_walker_energies(psi, P);
}

void HamiltonianTerm::batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                               const RefListWithHead<TrialWF>& wavefunction_batch,
                               const RefListWithHead<ParticleSystem>& particle_sets) const
{
  assert(this == &operator_batch.getHead());
  for (int iw = 0; iw < operator_batch.size(); iw++)
    operator_batch[iw].tally_walker_energies(wavefunction_batch[iw], particle_sets[iw]);
}

void HamiltonianTerm::batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                          const RefListWithHead<TrialWF>& wavefunction_batch,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          const ObserverLists& observers,
                                          const ObserverLists& ion_observer_lists) const
{
  assert(this == &operator_batch.getHead());
  batch_evaluate(operator_batch, wavefunction_batch, particle_sets);
}

HamiltonianTerm::Result_t HamiltonianTerm::evaluateWithTmoves(TrialWF& psi, ParticleSystem& P)
{
  return tally_walker_energies(psi, P);
}

void HamiltonianTerm::batch_evaluateWithTmoves(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                            const RefListWithHead<TrialWF>& wavefunction_batch,
                                            const RefListWithHead<ParticleSystem>& particle_sets) const
{
  batch_evaluate(operator_batch, wavefunction_batch, particle_sets);
}

void HamiltonianTerm::batch_evaluatePerParticleWithKinetic(
    const RefListWithHead<HamiltonianTerm>& operator_batch,
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets,
    const ObserverLists& observers,
    const ObserverLists& ion_observer_lists) const
{
  batch_evaluateWithTmoves(operator_batch, wavefunction_batch, particle_sets);
}

void HamiltonianTerm::accumulateIonForceTerms(ParticleSystem& P,
                                     ParticleSystem& ion_pset_ptr,
                                     TrialWF& psi,
                                     ParticleSystem::ParticleCoordList& direct_term,
                                     ParticleSystem::ParticleCoordList& basis_corr_term)
{}

void HamiltonianTerm::computeStressComponent(ParticleSystem& P,
                                        const int mu,
                                        const int nu,
                                        TrialWF& psi,
                                        ValueType& direct_term,
                                        ValueType& basis_corr_term)
{
  direct_term    = ValueType(0.0);
  basis_corr_term = ValueType(0.0);
}

void HamiltonianTerm::computeStressTensorTerms(ParticleSystem& P,
                                              TrialWF& psi,
                                              FullTensor<WorkFloatType, CORE_DIM>& direct_term,
                                              FullTensor<WorkFloatType, CORE_DIM>& basis_corr_term)
{
  for (int mu = 0; mu < CORE_DIM; ++mu)
    for (int nu = 0; nu < CORE_DIM; ++nu)
    {
      ValueType hf_scratch(0.0), pulay_scratch(0.0);
      computeStressComponent(P, mu, nu, psi, hf_scratch, pulay_scratch);
      direct_term(mu, nu)    = std::real(hf_scratch);
      basis_corr_term(mu, nu) = std::real(pulay_scratch);
    }
}

HamiltonianTerm::Result_t HamiltonianTerm::computeEnsembleMean() { return 0.0; }

HamiltonianTerm::Result_t HamiltonianTerm::handleRejectedMove(ParticleSystem& P) { return 0; }

std::bitset<8>& HamiltonianTerm::getUpdateBits() noexcept { return move_scheme_; }

void HamiltonianTerm::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) { registerPropertySlot(plist); }

void HamiltonianTerm::declareObservables(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  const bool merge_tallies = move_scheme_.test(ACCUMULATE_BIT);
  if (!merge_tallies)
  {
    obs_schema.emplace_back(h5io_group_path{tally_label_});
    auto& oh = obs_schema.back();
    std::vector<int> single_dim_shape(1, 1);
    oh.set_shape(single_dim_shape, property_slot_);
  }
}

void HamiltonianTerm::declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const {}

void HamiltonianTerm::writeObservableValues(PropertyRecord& plist) { plist[property_slot_] = stored_value_; }

void HamiltonianTerm::writeParticleValues(PropertyRecord& plist, int offset) { plist[property_slot_ + offset] = stored_value_; }

bool HamiltonianTerm::isNonquantal() const noexcept { return particle_class_ == NONQUANTAL; }

bool HamiltonianTerm::isQuantal() const noexcept { return particle_class_ == QUANTAL; }

bool HamiltonianTerm::isNonquantalNonquantal() const noexcept { return particle_class_ == NONQUANTAL_NONQUANTAL; }

bool HamiltonianTerm::isQuantalNonquantal() const noexcept { return particle_class_ == QUANTAL_NONQUANTAL; }

bool HamiltonianTerm::isQuantalQuantal() const noexcept { return particle_class_ == QUANTAL_QUANTAL; }

bool HamiltonianTerm::getUpdateBit(const int i) const noexcept { return move_scheme_[i]; }

bool HamiltonianTerm::isPseudoCore() const noexcept { return move_scheme_[PSEUDOCORE]; }

bool HamiltonianTerm::hasAnyListener() const noexcept { return listener_attached_; }

bool HamiltonianTerm::isValidDomain(ParticleClasses new_domain) const noexcept { return new_domain != NO_PARTICLE_CLASS; }

void HamiltonianTerm::batch_evaluateWithParamDerivs(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                       const RefListWithHead<TrialWF>& wavefunction_batch,
                                                       const RefListWithHead<ParticleSystem>& particle_sets,
                                                       const TunableParamSet& optimizable_params,
                                                       const ParamTable<ValueType>& logpsi_param_derivs,
                                                       ParamTable<ValueType>& param_deriv_local_op) const
{
  const int param_tally = logpsi_param_derivs.getNumCols();
  for (int iw = 0; iw < operator_batch.size(); iw++)
  {
    const Vector<ValueType> logderiv_row_view(const_cast<ValueType*>(logpsi_param_derivs[iw]), param_tally);
    Vector<ValueType> param_deriv_view(param_deriv_local_op[iw], param_tally);

    operator_batch[iw].evaluateValueWithParamDerivs(wavefunction_batch[iw], particle_sets[iw], optimizable_params, logderiv_row_view,
                                           param_deriv_view);
  }
}

HamiltonianTerm::Result_t HamiltonianTerm::evaluateValueWithParamDerivs(TrialWF& psi,
                                                                 ParticleSystem& P,
                                                                 const TunableParamSet& optimizable_params,
                                                                 const Vector<ValueType>& logpsi_param_derivs,
                                                                 Vector<ValueType>& param_deriv_local_op)
{
  if (usesWavefunction())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::evaluateValueWithParamDerivs"
                           "must be overloaded when the HamiltonianTerm depends on a wavefunction.");

  return tally_walker_energies(psi, P);
}

std::string HamiltonianTerm::displayName() const noexcept { return tally_label_; }

void HamiltonianTerm::bindWalker(SampleConfig_t& TrackedWalker) { bound_walker_ = &(TrackedWalker); }

void HamiltonianTerm::refreshSource(ParticleSystem& s) {}

void HamiltonianTerm::installReplica(ParticleSystem& qp, TrialWF& psi, MCHamiltonian& target_hamiltonian) const
{
  std::unique_ptr<HamiltonianTerm> copied_instance = makeReplica(qp, psi);
  if (copied_instance)
  {
    target_hamiltonian.insertOperator(std::move(copied_instance), tally_label_, move_scheme_[OBSERVABLE]);
  }
}

void HamiltonianTerm::assignDomain(ParticleClasses new_domain)
{
  if (isValidDomain(new_domain))
    particle_class_ = new_domain;
  else
    RUN_ABORT("MCHamiltonainBase::assignDomain\n  input quantum domain is invalid");
}

void HamiltonianTerm::oneBodyParticleClass(const ParticleSystem& P)
{
  if (P.in_classical_domain())
    particle_class_ = NONQUANTAL;
  else if (P.in_quantum_domain())
    particle_class_ = QUANTAL;
  else
    RUN_ABORT("HamiltonianTerm::oneBodyParticleClass\n  quantum domain of input particles is invalid");
}

void HamiltonianTerm::twoBodyParticleClass(const ParticleSystem& P)
{
  if (P.in_classical_domain())
    particle_class_ = NONQUANTAL_NONQUANTAL;
  else if (P.in_quantum_domain())
    particle_class_ = QUANTAL_QUANTAL;
  else
    RUN_ABORT("HamiltonianTerm::twoBodyParticleClass(P)\n  quantum domain of input particles is invalid");
}

void HamiltonianTerm::twoBodyParticleClass(const ParticleSystem& P1, const ParticleSystem& P2)
{
  const bool c1 = P1.in_classical_domain();
  const bool c2 = P2.in_classical_domain();
  const bool q1 = P1.in_quantum_domain();
  const bool q2 = P2.in_quantum_domain();
  if (c1 && c2)
    particle_class_ = NONQUANTAL_NONQUANTAL;
  else if ((q1 && c2) || (c1 && q2))
    particle_class_ = QUANTAL_NONQUANTAL;
  else if (q1 && q2)
    particle_class_ = QUANTAL_QUANTAL;
  else
    RUN_ABORT("HamiltonianTerm::twoBodyParticleClass(P1,P2)\n  quantum domain of input particles is invalid");
}

bool HamiltonianTerm::energyTermValid(EnergyTerms energy_regime) const noexcept { return energy_regime != NO_ENERGY_TERM; }

}
