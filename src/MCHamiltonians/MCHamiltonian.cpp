
#include <config.h>
#include <stdexcept>
#include "MCHamiltonian.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCWaveFunctions/Determinantal/SlaterExpansionCached.h"
#include "MiscTools/TimerRegistry.h"
#include "KineticEnergyOperator.h"
#include "Pseudo/PseudoCoreOperator.h"
#include "Collections/MinimalCollections/ParamTable.hpp"
#include "type_traits/CoerceToReal.h"
#include "CPU/math.hpp"

namespace simlib
{
struct MCHamiltonian::MCHamiltonianMultiWalkerResource : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override
  {
    return std::make_unique<MCHamiltonianMultiWalkerResource>(*this);
  }
  MCHamiltonianMultiWalkerResource() : ReusableObject("MCHamiltonian") {}
  std::vector<ValueHookVector<WorkFloatType>> kinetic_probes_;
  std::vector<ValueHookVector<WorkFloatType>> potential_probes_;
  std::vector<ValueHookVector<WorkFloatType>> ion_kinetic_probes_;
  std::vector<ValueHookVector<WorkFloatType>> ion_potential_probes_;
};

MCHamiltonian::MCHamiltonian(const std::string& attribute_name)
    : propertyOffset(0),
      collectCount(0),
      objectLabel(attribute_name),
      holdsPhysicalNLPP_(false),
      l2_pot_ptr(nullptr),
      eval_stopwatch_(allocGlobalTimer("Hamiltonian:" + attribute_name + "::tally_walker_energies", timer_level_mid)),
      eval_vals_paramgrad_stopwatch_(allocGlobalTimer("Hamiltonian:" + attribute_name + "::ValueParamDerivs", timer_level_mid)),
      eval_ion_derivs_via_wrapper_stopwatch_(
          allocGlobalTimer("Hamiltonian:" + attribute_name + ":::evaluateIonDerivsViaWrapper", timer_level_mid)),
      strain_total_stopwatch_(allocGlobalTimer("Hamiltonian:" + attribute_name + "::StrainDerivsFast", timer_level_mid)),
      strain_setup_stopwatch_(allocGlobalTimer("Hamiltonian:" + attribute_name + "::StrainDerivsFast::setup", timer_level_mid)),
      strain_jastrow_stopwatch_(
          allocGlobalTimer("Hamiltonian:" + attribute_name + "::StrainDerivsFast::recip_correlator", timer_level_mid)),
      strain_orbital_stopwatch_(
          allocGlobalTimer("Hamiltonian:" + attribute_name + "::StrainDerivsFast::orbitals", timer_level_mid)),
      strain_dbasis_stopwatch_(allocGlobalTimer("Hamiltonian:" + attribute_name + "::StrainDerivsFast::opB", timer_level_mid)),
      strain_direct_stopwatch_(allocGlobalTimer("Hamiltonian:" + attribute_name + "::StrainDerivsFast::direct", timer_level_mid))
{}

MCHamiltonian::~MCHamiltonian()
{
}

std::unique_ptr<MCHamiltonian> MCHamiltonian::makeReplica(ParticleSystem& qp, TrialWF& psi) const
{
  auto copied_instance = std::make_unique<MCHamiltonian>(objectLabel);
  for (int i = 0; i < H.size(); ++i)
    H[i]->installReplica(qp, psi, *copied_instance);
  for (int i = 0; i < extra_ops.size(); ++i)
    extra_ops[i]->installReplica(qp, psi, *copied_instance);
  copied_instance->reinitObservables(propertyOffset, collectCount);
  if (collectCount)
  {
    qp.CollectedValues.clear();
    qp.CollectedValues.resize(collectCount);
  }
  return copied_instance;
}

MCHamiltonian::FullReal MCHamiltonian::evaluateWithoutTmoves(TrialWF& psi, ParticleSystem& P)
{
  ScopedWallTimer timer_scope_guard(eval_stopwatch_);
  LocalEnergy = 0.0;
  for (int i = 0; i < H.size(); ++i)
  {
    ScopedWallTimer op_timer_scope(brancher_timers_[i]);
    H[i]->evaluateWithoutTmoves(psi, P);
    refreshComponent(*H[i], *this, P);
  }
  refreshKinetic(*this, P);
  return LocalEnergy;
}

std::vector<MCHamiltonian::FullReal> MCHamiltonian::batch_evaluate(
    const RefListWithHead<MCHamiltonian>& ham_batch,
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets)
{
  auto& ham_head = ham_batch.getHead();
  ScopedWallTimer timer_scope_guard(ham_head.eval_stopwatch_);
  for (MCHamiltonian& ham : ham_batch)
    ham.LocalEnergy = 0.0;

  const int component_count = ham_head.H.size();

  int kinetic_slot = 0;
  {
    ScopedWallTimer op_timer_scope(ham_head.brancher_timers_[kinetic_slot]);
    const auto Op_ref_list(extract_op_refs(ham_batch, kinetic_slot));
    if (ham_head.batch_scratch_handle_.fetchResource().kinetic_probes_.size() > 0)
      ham_head.H[kinetic_slot]
          ->batch_evaluatePerParticle(Op_ref_list, wavefunction_batch, particle_sets, ham_head.batch_scratch_handle_.fetchResource().kinetic_probes_,
                                   ham_head.batch_scratch_handle_.fetchResource().ion_kinetic_probes_);
    else
      ham_head.H[kinetic_slot]->batch_evaluate(Op_ref_list, wavefunction_batch, particle_sets);
    for (int iw = 0; iw < ham_batch.size(); iw++)
      refreshComponent(Op_ref_list[iw], ham_batch[iw], particle_sets[iw]);
  }

  for (int i_component = 1; i_component < component_count; ++i_component)
  {
    ScopedWallTimer op_timer_scope(ham_head.brancher_timers_[i_component]);
    const auto Op_ref_list(extract_op_refs(ham_batch, i_component));

    if (ham_head.batch_scratch_handle_.fetchResource().potential_probes_.size() > 0)
      ham_head.H[i_component]->batch_evaluatePerParticle(Op_ref_list, wavefunction_batch, particle_sets,
                                                     ham_head.batch_scratch_handle_.fetchResource().potential_probes_,
                                                     ham_head.batch_scratch_handle_.fetchResource().ion_potential_probes_);
    else
      ham_head.H[i_component]->batch_evaluate(Op_ref_list, wavefunction_batch, particle_sets);
    for (int iw = 0; iw < ham_batch.size(); iw++)
      refreshComponent(Op_ref_list[iw], ham_batch[iw], particle_sets[iw]);
  }

  for (int iw = 0; iw < ham_batch.size(); iw++)
    refreshKinetic(ham_batch[iw], particle_sets[iw]);

  std::vector<FullReal> walker_energy_values(ham_batch.size(), 0.0);
  for (int iw = 0; iw < ham_batch.size(); ++iw)
    walker_energy_values[iw] = ham_batch[iw].getCurrentEnergy();

  return walker_energy_values;
}

MCHamiltonian::FullReal MCHamiltonian::evaluateVariationalEnergy(TrialWF& psi,
                                                                        ParticleSystem& P,
                                                                        bool drop_nlpp)
{
  WorkFloatType pseudo_comp = 0.0;
  WorkFloatType ke   = H[0]->tally_walker_energies(psi, P);
  if (drop_nlpp)
    for (int i = 1; i < H.size(); ++i)
    {
      if (H[i]->isPseudoCore())
        pseudo_comp += H[i]->tally_walker_energies(psi, P);
    }
  return ke + pseudo_comp;
}

void MCHamiltonian::evaluateExtraOps(TrialWF& psi, ParticleSystem& P)
{
  for (int i = 0; i < extra_ops.size(); ++i)
  {
    WorkFloatType eval_value = extra_ops[i]->tally_walker_energies(psi, P);
    extra_ops[i]->writeObservableValues(ObservableSet);
    extra_ops[i]->writeParticleValues(P.PropertyTable, propertyOffset);
  }
}

void MCHamiltonian::evaluateExtraOps(TrialWF& psi, ParticleSystem& P, SampleConfig_t& TrackedWalker)
{
  for (int i = 0; i < extra_ops.size(); ++i)
  {
    extra_ops[i]->bindWalker(TrackedWalker);
    WorkFloatType eval_value = extra_ops[i]->tally_walker_energies(psi, P);
    extra_ops[i]->writeObservableValues(ObservableSet);
    extra_ops[i]->writeParticleValues(P.PropertyTable, propertyOffset);
  }
}

void MCHamiltonian::evaluateExtraOps(TrialWF& psi,
                                  ParticleSystem& P,
                                  SampleConfig_t& TrackedWalker,
                                  bool eval_properties,
                                  bool eval_collects)
{
  for (int i = 0; i < extra_ops.size(); ++i)
  {
    bool property_flag    = !(extra_ops[i]->getUpdateBit(HamiltonianTerm::ACCUMULATE_BIT));
    bool collect_flag = (extra_ops[i]->getUpdateBit(HamiltonianTerm::ACCUMULATE_BIT));
    if ((property_flag && eval_properties) || (collect_flag && eval_collects))
    {
      extra_ops[i]->bindWalker(TrackedWalker);
      WorkFloatType eval_value = extra_ops[i]->tally_walker_energies(psi, P);
      extra_ops[i]->writeObservableValues(ObservableSet);
      extra_ops[i]->writeParticleValues(P.PropertyTable, propertyOffset);
    }
  }
}

MCHamiltonian::FullReal MCHamiltonian::evaluateWithTmoves(TrialWF& psi, ParticleSystem& P)
{
  ScopedWallTimer timer_scope_guard(eval_stopwatch_);
  LocalEnergy = 0.0;
  for (int i = 0; i < H.size(); ++i)
  {
    ScopedWallTimer op_timer_scope(brancher_timers_[i]);
    H[i]->evaluateWithTmoves(psi, P);
    refreshComponent(*H[i], *this, P);
  }
  refreshKinetic(*this, P);
  return LocalEnergy;
}

std::vector<MCHamiltonian::FullReal> MCHamiltonian::batch_evaluateWithTmoves(
    const RefListWithHead<MCHamiltonian>& ham_batch,
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets)
{
  for (MCHamiltonian& ham : ham_batch)
    ham.LocalEnergy = 0.0;

  auto& ham_head            = ham_batch.getHead();
  const int component_count = ham_head.H.size();

  const int kinetic_slot = 0;
  {
    ScopedWallTimer op_timer_scope(ham_head.brancher_timers_[kinetic_slot]);
    const auto Op_ref_list(extract_op_refs(ham_batch, kinetic_slot));
    if (ham_head.batch_scratch_handle_.fetchResource().kinetic_probes_.size() > 0)
      ham_head.H[kinetic_slot]
          ->batch_evaluatePerParticleWithKinetic(Op_ref_list, wavefunction_batch, particle_sets,
                                                ham_head.batch_scratch_handle_.fetchResource().kinetic_probes_,
                                                ham_head.batch_scratch_handle_.fetchResource().ion_kinetic_probes_);
    else
      ham_head.H[kinetic_slot]->batch_evaluateWithTmoves(Op_ref_list, wavefunction_batch, particle_sets);
    for (int iw = 0; iw < ham_batch.size(); iw++)
      refreshComponent(Op_ref_list[iw], ham_batch[iw], particle_sets[iw]);
  }

  for (int i_component = 1; i_component < component_count; ++i_component)
  {
    ScopedWallTimer timer_scope_guard(ham_head.brancher_timers_[i_component]);
    const auto Op_ref_list(extract_op_refs(ham_batch, i_component));
    if (ham_head.batch_scratch_handle_.fetchResource().potential_probes_.size() > 0)
      ham_head.H[i_component]
          ->batch_evaluatePerParticleWithKinetic(Op_ref_list, wavefunction_batch, particle_sets,
                                                ham_head.batch_scratch_handle_.fetchResource().potential_probes_,
                                                ham_head.batch_scratch_handle_.fetchResource().ion_potential_probes_);
    else
      ham_head.H[i_component]->batch_evaluateWithTmoves(Op_ref_list, wavefunction_batch, particle_sets);
    for (int iw = 0; iw < ham_batch.size(); ++iw)
      refreshComponent(Op_ref_list[iw], ham_batch[iw], particle_sets[iw]);
  }

  for (int iw = 0; iw < ham_batch.size(); iw++)
    refreshKinetic(ham_batch[iw], particle_sets[iw]);

  std::vector<FullReal> walker_energy_values(ham_batch.size());
  for (int iw = 0; iw < ham_batch.size(); ++iw)
    walker_energy_values[iw] = ham_batch[iw].getCurrentEnergy();

  return walker_energy_values;
}

void MCHamiltonian::evaluateElectronGradient(TrialWF& psi,
                                      ParticleSystem& P,
                                      ParticleSystem::ParticleCoordList& ElecDeriv,
                                      WorkFloatType delta)
{
  int elec_population = P.particleCount();
  WorkFloatType ep(0.0);
  WorkFloatType em(0.0);
  WorkFloatType e0(0.0);
  for (int iel = 0; iel < elec_population; iel++)
  {
    for (int dim = 0; dim < CORE_DIM; dim++)
    {
      WorkFloatType r0 = P.R[iel][dim];
      ep          = 0;
      em          = 0;
      WorkFloatType rp   = r0 + delta;
      P.R[iel][dim] = rp;
      P.update();
      psi.computeLogValue(P);
      ep = evaluateWithoutTmoves(psi, P);

      WorkFloatType rm   = r0 - delta;
      P.R[iel][dim] = rm;
      P.update();
      psi.computeLogValue(P);
      em = evaluateWithoutTmoves(psi, P);

      ElecDeriv[iel][dim] = (ep - em) / (2.0 * delta);
      P.R[iel][dim]   = r0;
      P.update();
      psi.computeLogValue(P);
    }
  }
}

void MCHamiltonian::accumulateIonForceTerms(ParticleSystem& P,
                                       ParticleSystem& ion_pset_ptr,
                                       TrialWF& psi,
                                       ParticleSystem::ParticleCoordList& direct_term,
                                       ParticleSystem::ParticleCoordList& basis_terms,
                                       ParticleSystem::ParticleCoordList& wave_grad)
{
  ParticleSystem::ParticleDerivVec wave_grad_raw_(ion_pset_ptr.particleCount());
  wave_grad_raw_ = 0.0;

  for (int i = 0; i < H.size(); ++i)
    H[i]->accumulateIonForceTerms(P, ion_pset_ptr, psi, direct_term, basis_terms);

  for (int iat = 0; iat < ion_pset_ptr.particleCount(); iat++)
  {
    wave_grad_raw_[iat] = psi.computeSourceGradient(P, ion_pset_ptr, iat);
    coerceToReal(wave_grad_raw_[iat], wave_grad[iat]);
  }
}

MCHamiltonian::FullReal MCHamiltonian::computeEnsembleMean()
{
  FullReal sum = 0.0;
  for (int i = 0; i < H.size(); i++)
    sum += H[i]->computeEnsembleMean();
  return sum;
}

void MCHamiltonian::batch_evalDiffusionAndDrift(const RefListWithHead<MCHamiltonian>& ham_batch,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    int iel,
                                    std::vector<SpatialTensor>& walker_tensors,
                                    std::vector<PointVec>& drift_shift)
{
  assert(ham_batch.size() == particle_sets.size());
  assert(ham_batch.size() == walker_tensors.size());
  assert(ham_batch.size() == drift_shift.size());
  for (size_t iw = 0; iw < ham_batch.size(); ++iw)
    ham_batch[iw].evalDiffusionAndDrift(particle_sets[iw], iel, walker_tensors[iw], drift_shift[iw]);
}

void MCHamiltonian::batch_evalDiffusionTensor(const RefListWithHead<MCHamiltonian>& ham_batch,
                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                   int iel,
                                   std::vector<SpatialTensor>& walker_tensors)
{
  assert(ham_batch.size() == particle_sets.size());
  assert(ham_batch.size() == walker_tensors.size());
  for (size_t iw = 0; iw < ham_batch.size(); ++iw)
    ham_batch[iw].evalDiffusionTensor(particle_sets[iw], iel, walker_tensors[iw]);
}

void MCHamiltonian::handleRejectedMove(ParticleSystem& P, SampleConfig_t& TrackedWalker)
{
  for (int i = 0; i < extra_ops.size(); ++i)
  {
    extra_ops[i]->bindWalker(TrackedWalker);
    WorkFloatType eval_value = extra_ops[i]->handleRejectedMove(P);
  }
}

int MCHamiltonian::applyNonLocalMoves(TrialWF& psi, ParticleSystem& P, TmoveOperator& nonlocal_mover)
{
  int nonlocal_move_tally = 0;
  for (int i = 0; i < H.size(); ++i)
    nonlocal_move_tally += H[i]->makeTmovesPbyP(psi, P, nonlocal_mover);
  return nonlocal_move_tally;
}

std::vector<int> MCHamiltonian::batch_applyNonLocalMoves(const RefListWithHead<MCHamiltonian>& ham_batch,
                                                      const RefListWithHead<TrialWF>& wavefunction_batch,
                                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                                      TmoveOperator& nonlocal_mover)
{
  std::vector<int> accept_counts(ham_batch.size(), 0);
  auto& ham_head = ham_batch.getHead();
  for (int i = 0; i < ham_head.H.size(); ++i)
    if (dynamic_cast<PseudoCoreOperator*>(ham_head.H[i].get()))
    {
      RefListWithHead<HamiltonianTerm> operator_batch(*ham_head.H[i]);
      operator_batch.reserve(ham_batch.size());
      for (int iw = 0; iw < ham_batch.size(); ++iw)
        operator_batch.push_back(*ham_batch[iw].H[i]);
      const auto per_rank_sizes = PseudoCoreOperator::batch_makeTmovesPbyP(operator_batch, wavefunction_batch, particle_sets, nonlocal_mover);
      for (int iw = 0; iw < ham_batch.size(); ++iw)
        accept_counts[iw] += per_rank_sizes[iw];
    }
    else
      for (int iw = 0; iw < ham_batch.size(); ++iw)
        accept_counts[iw] += ham_batch[iw].H[i]->makeTmovesPbyP(wavefunction_batch[iw], particle_sets[iw], nonlocal_mover);
  return accept_counts;
}

MCHamiltonian::FullReal MCHamiltonian::evaluateValueWithParamDerivs(TrialWF& psi,
                                                                             ParticleSystem& P,
                                                                             const TunableParamSet& optimizable_params,
                                                                             Vector<ValueType>& logpsi_param_derivs,
                                                                             Vector<ValueType>& param_deriv_local_op)
{
  assert(dynamic_cast<KineticEnergyOperator*>(H[0].get()) &&
         "BUG: The first componennt in Hamiltonian must be KineticEnergyOperator.");
  ScopedWallTimer timer_scope_guard(eval_vals_paramgrad_stopwatch_);

  {
    ScopedWallTimer op_timer_scope(brancher_timers_[0]);
    LocalEnergy = KineticTerm = H[0]->evaluateValueWithParamDerivs(psi, P, optimizable_params, logpsi_param_derivs, param_deriv_local_op);
  }

  for (int i = 1; i < H.size(); ++i)
  {
    ScopedWallTimer op_timer_scope(brancher_timers_[i]);
    LocalEnergy += H[i]->evaluateValueWithParamDerivs(psi, P, optimizable_params, logpsi_param_derivs, param_deriv_local_op);
  }
  return LocalEnergy;
}

std::vector<MCHamiltonian::FullReal> MCHamiltonian::batch_evalEnergyAndParamDerivs(
    const RefListWithHead<MCHamiltonian>& ham_batch,
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets,
    const TunableParamSet& optimizable_params,
    ParamTable<ValueType>& logpsi_param_derivs,
    ParamTable<ValueType>& param_deriv_local_op)
{
  std::vector<FullReal> walker_energy_values(ham_batch.size(), 0.0);
  for (int iw = 0; iw < ham_batch.size(); iw++)
    ham_batch[iw].LocalEnergy = 0.0;

  if (ham_batch.size() > 0)
  {
    auto& ham_head            = ham_batch.getHead();
    const int component_count = ham_head.H.size();
    for (int i_component = 0; i_component < component_count; ++i_component)
    {
      ScopedWallTimer timer_scope_guard(ham_head.brancher_timers_[i_component]);
      const auto Op_ref_list(extract_op_refs(ham_batch, i_component));

      ham_head.H[i_component]->batch_evaluateWithParamDerivs(Op_ref_list, wavefunction_batch, particle_sets, optimizable_params, logpsi_param_derivs,
                                                                  param_deriv_local_op);

      for (int iw = 0; iw < ham_batch.size(); iw++)
        refreshComponent(Op_ref_list[iw], ham_batch[iw], particle_sets[iw]);
    }

    for (int iw = 0; iw < ham_batch.size(); iw++)
      refreshKinetic(ham_batch[iw], particle_sets[iw]);

    for (int iw = 0; iw < ham_batch.size(); ++iw)
      walker_energy_values[iw] = ham_batch[iw].getCurrentEnergy();
  }

  return walker_energy_values;
}

void MCHamiltonian::evaluateIonDerivsViaWrapper(ParticleSystem& P,
                                           ParticleSystem& ion_pset_ptr,
                                           TrialWF& trial_wavefunction,
                                           TrialWFDerivEvaluator& deriv_wrap_in,
                                           ParticleSystem::ParticleCoordList& ionEnergyGradient,
                                           ParticleSystem::ParticleCoordList& wave_grad)
{
  ScopedWallTimer timer_scope_guard(eval_ion_derivs_via_wrapper_stopwatch_);
  P.update();
  const int group_total = deriv_wrap_in.orbitalSetTotal();

  std::vector<OrbitalValueTable> X_;
  std::vector<OrbitalValueTable> Slater_inv_;
  std::vector<OrbitalValueTable> B_;
  std::vector<OrbitalValueTable> Basis_occ_;
  std::vector<OrbitalValueTable> M_;
  std::vector<OrbitalValueTable> Slater_occ_;
  std::vector<OrbitalValueTable> Slater_inv_basis_;
  std::vector<OrbitalValueTable> Slater_inv_virt_;

  std::vector<std::vector<OrbitalValueTable>> dM_;
  std::vector<std::vector<OrbitalValueTable>> dB_;
  std::vector<std::vector<OrbitalValueTable>> dslater_occ_;
  std::vector<std::vector<OrbitalValueTable>> dbasis_occ_;
  std::vector<std::vector<OrbitalValueTable>> Slater_inv_dslater_;
  std::vector<std::vector<OrbitalValueTable>> Slater_inv_dbasis_;

  {
    M_.resize(group_total);
    Slater_occ_.resize(group_total);
    X_.resize(group_total);
    B_.resize(group_total);
    Basis_occ_.resize(group_total);
    Slater_inv_.resize(group_total);
    Slater_inv_basis_.resize(group_total);
    Slater_inv_virt_.resize(group_total);

    for (int gid = 0; gid < group_total; gid++)
    {
      const int sid    = deriv_wrap_in.getTrialWFGroupIndex(gid);
      const int orbitals_in_set  = deriv_wrap_in.setOrbitalTotal(sid);
      const int first  = P.first(gid);
      const int last   = P.last(gid);
      const int particles_in_group = last - first;
      const int virt_count  = orbitals_in_set - particles_in_group;

      M_[sid].resize(particles_in_group, orbitals_in_set);
      B_[sid].resize(particles_in_group, orbitals_in_set);
      Slater_inv_basis_[sid].resize(particles_in_group, orbitals_in_set);
      Slater_inv_virt_[sid].resize(particles_in_group, virt_count);

      Slater_occ_[sid].resize(particles_in_group, particles_in_group);
      Slater_inv_[sid].resize(particles_in_group, particles_in_group);
      Basis_occ_[sid].resize(particles_in_group, particles_in_group);
      X_[sid].resize(particles_in_group, particles_in_group);
    }

    dM_.resize(CORE_DIM);
    dB_.resize(CORE_DIM);
    dslater_occ_.resize(CORE_DIM);
    dbasis_occ_.resize(CORE_DIM);
    Slater_inv_dslater_.resize(CORE_DIM);
    Slater_inv_dbasis_.resize(CORE_DIM);

    for (int cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    {
      dM_[cart_axis].resize(group_total);
      dB_[cart_axis].resize(group_total);
      dslater_occ_[cart_axis].resize(group_total);
      dbasis_occ_[cart_axis].resize(group_total);
      Slater_inv_dslater_[cart_axis].resize(group_total);
      Slater_inv_dbasis_[cart_axis].resize(group_total);

      for (int gid = 0; gid < group_total; gid++)
      {
        const int sid    = deriv_wrap_in.getTrialWFGroupIndex(gid);
        const int orbitals_in_set  = deriv_wrap_in.setOrbitalTotal(sid);
        const int first  = P.first(gid);
        const int last   = P.last(gid);
        const int particles_in_group = last - first;

        dM_[cart_axis][sid].resize(particles_in_group, orbitals_in_set);
        dB_[cart_axis][sid].resize(particles_in_group, orbitals_in_set);
        dslater_occ_[cart_axis][sid].resize(particles_in_group, particles_in_group);
        dbasis_occ_[cart_axis][sid].resize(particles_in_group, particles_in_group);
        Slater_inv_dslater_[cart_axis][sid].resize(particles_in_group, orbitals_in_set);
        Slater_inv_dbasis_[cart_axis][sid].resize(particles_in_group, orbitals_in_set);
      }
    }
    deriv_wrap_in.zeroMatrices(M_);
    deriv_wrap_in.zeroMatrices(Slater_occ_);
    deriv_wrap_in.zeroMatrices(X_);
    deriv_wrap_in.zeroMatrices(B_);
    deriv_wrap_in.zeroMatrices(Slater_inv_);
    deriv_wrap_in.zeroMatrices(Basis_occ_);
    deriv_wrap_in.zeroMatrices(Slater_inv_basis_);
    deriv_wrap_in.zeroMatrices(Slater_inv_virt_);

    for (int cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    {
      deriv_wrap_in.zeroMatrices(dM_[cart_axis]);
      deriv_wrap_in.zeroMatrices(dB_[cart_axis]);
      deriv_wrap_in.zeroMatrices(dslater_occ_[cart_axis]);
      deriv_wrap_in.zeroMatrices(dbasis_occ_[cart_axis]);
      deriv_wrap_in.zeroMatrices(Slater_inv_dslater_[cart_axis]);
      deriv_wrap_in.zeroMatrices(Slater_inv_dbasis_[cart_axis]);
    }
  }
  ParticleSystem::ParticleDerivVec wave_grad_raw_(ion_pset_ptr.particleCount());
  ParticleSystem::ParticleDerivVec corr_grad_(ion_pset_ptr.particleCount());
  ParticleSystem::ParticleDerivVec hf_(ion_pset_ptr.particleCount());
  ParticleSystem::ParticleDerivVec ion_deriv_cplx(ion_pset_ptr.particleCount());
  ParticleSystem::ParticleCoordList corr_terms_(ion_pset_ptr.particleCount());
  ParticleSystem::ParticleCoordList hf_diag_ions_(ion_pset_ptr.particleCount());
  wave_grad_raw_ = 0.0;

  {
    deriv_wrap_in.fillValueMats(P, M_);
    deriv_wrap_in.extractSpeciesBlocks(M_, Slater_occ_);
    deriv_wrap_in.invertSpeciesBlocks(Slater_occ_, Slater_inv_);
  }

  for (int i = 0; i < H.size(); ++i)
    if (H[i]->usesWavefunction())
      H[i]->buildOneBodyOpMatrix(P, deriv_wrap_in, B_);
    else
      H[i]->accumulateIonForceTerms(P, ion_pset_ptr, trial_wavefunction, hf_diag_ions_, corr_terms_);


  {
    deriv_wrap_in.extractSpeciesBlocks(B_, Basis_occ_);
    deriv_wrap_in.assembleIntermediates(Slater_inv_, B_, M_, X_, Slater_inv_basis_, Slater_inv_virt_);
  }



  std::vector<Vector<ValueType>> fvals_plain;
  std::vector<Vector<ValueType>> fvals_mu_deriv;
  std::vector<Vector<ValueType>> fvals_mu_deriv_plain;

  std::vector<int> multi_det_orbital_ids;
  std::vector<TrialWFDerivEvaluator::DetExcitationView> multi_det_views;

  if (deriv_wrap_in.usesMultiDetExpansion())
  {
    multi_det_views   = deriv_wrap_in.getSpinBlockViews(P, multi_det_orbital_ids);
    auto n_multi_det = multi_det_views.size();
    fvals_plain.resize(n_multi_det);
    fvals_mu_deriv.resize(n_multi_det);
    fvals_mu_deriv_plain.resize(n_multi_det);

    for (size_t i_multi_det = 0; i_multi_det < n_multi_det; i_multi_det++)
    {
      fvals_plain[i_multi_det].resize(multi_det_views[i_multi_det].num_determinants);
      fvals_mu_deriv[i_multi_det].resize(multi_det_views[i_multi_det].num_determinants);
      fvals_mu_deriv_plain[i_multi_det].resize(multi_det_views[i_multi_det].num_determinants);
    }
    deriv_wrap_in.zeroVectors(fvals_plain);

    deriv_wrap_in.computeExcitationDerivs_obs(Slater_inv_virt_, Slater_inv_basis_, multi_det_orbital_ids, multi_det_views, fvals_plain);
  }


  for (int iat = 0; iat < ion_pset_ptr.particleCount(); iat++)
  {

    wave_grad_raw_[iat] = deriv_wrap_in.computeJastrowSourceGrad(P, ion_pset_ptr, iat);
    for (int cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    {
      deriv_wrap_in.zeroMatrices(dM_[cart_axis]);
      deriv_wrap_in.zeroMatrices(dB_[cart_axis]);
      deriv_wrap_in.zeroMatrices(dslater_occ_[cart_axis]);
      deriv_wrap_in.zeroMatrices(dbasis_occ_[cart_axis]);
      deriv_wrap_in.zeroMatrices(Slater_inv_dslater_[cart_axis]);
      deriv_wrap_in.zeroMatrices(Slater_inv_dbasis_[cart_axis]);
    }

    {
      deriv_wrap_in.getIonDerivMats(P, ion_pset_ptr, iat, dM_);
    }

    for (int i = 0; i < H.size(); ++i)
      if (H[i]->usesWavefunction())
        H[i]->buildOneBodyForceDerivMatrix(P, ion_pset_ptr, deriv_wrap_in, iat, dB_);


    deriv_wrap_in.assembleIntermediates_dparam(Slater_inv_, dB_, dM_, Slater_inv_dbasis_, Slater_inv_dslater_);

    for (int cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    {
      deriv_wrap_in.extractSpeciesBlocks(dB_[cart_axis], dbasis_occ_[cart_axis]);
      deriv_wrap_in.extractSpeciesBlocks(dM_[cart_axis], dslater_occ_[cart_axis]);

      deriv_wrap_in.zeroVectors(fvals_mu_deriv);
      deriv_wrap_in.zeroVectors(fvals_mu_deriv_plain);

      ValueType fval_mu_deriv_plain = 0.0;
      ValueType fval_mu_deriv = 0.0;

      ValueType fval_plain = 0.0;


      fval_mu_deriv_plain = deriv_wrap_in.computeSpeciesDerivative(Slater_inv_, X_, dslater_occ_[cart_axis], dbasis_occ_[cart_axis]);

      fval_mu_deriv = deriv_wrap_in.traceProductSum(Slater_inv_, dslater_occ_[cart_axis]);

      ion_deriv_cplx[iat][cart_axis] = fval_mu_deriv_plain;
      wave_grad_raw_[iat][cart_axis] += fval_mu_deriv;

      if (deriv_wrap_in.usesMultiDetExpansion())
      {
        const TrialWFDerivEvaluator::InverseProducts inv_products{Slater_inv_virt_, Slater_inv_basis_, Slater_inv_dslater_[cart_axis],
                                                                  Slater_inv_dbasis_[cart_axis]};
        deriv_wrap_in.computeExcitationDerivs_dparam(inv_products, multi_det_orbital_ids, multi_det_views, fvals_mu_deriv_plain,
                                                fvals_mu_deriv);

        std::tie(fval_mu_deriv_plain, fval_mu_deriv, fval_plain) =
            deriv_wrap_in.computeMultiDetDerivativeTotals(multi_det_views, fvals_mu_deriv_plain, fvals_plain, fvals_mu_deriv);

        ion_deriv_cplx[iat][cart_axis] += fval_mu_deriv_plain;
        wave_grad_raw_[iat][cart_axis] += fval_mu_deriv;
      }
    }
    coerceToReal(ion_deriv_cplx[iat], ionEnergyGradient[iat]);
    coerceToReal(wave_grad_raw_[iat], wave_grad[iat]);
  }
  ionEnergyGradient += hf_diag_ions_;
}

void MCHamiltonian::evaluateStrainDerivsViaWrapper(ParticleSystem& P,
                                              TrialWF& trial_wavefunction,
                                              TrialWFDerivEvaluator& deriv_wrap_in,
                                              FullTensor<WorkFloatType, CORE_DIM>& strain_energy_deriv,
                                              FullTensor<WorkFloatType, CORE_DIM>& wave_strain_grad,
                                              bool refresh_particleset)
{
  ScopedWallTimer timer_scope_guard(strain_total_stopwatch_);
  if (refresh_particleset)
    P.update();

  const int group_total = deriv_wrap_in.orbitalSetTotal();

  strain_setup_stopwatch_.start();
  std::vector<OrbitalValueTable> X_;
  std::vector<OrbitalValueTable> Slater_inv_;
  std::vector<OrbitalValueTable> B_;
  std::vector<OrbitalValueTable> Basis_occ_;
  std::vector<OrbitalValueTable> M_;
  std::vector<OrbitalValueTable> Slater_occ_;
  std::vector<OrbitalValueTable> Slater_inv_basis_;
  std::vector<OrbitalValueTable> Slater_inv_virt_;

  std::vector<OrbitalValueTable> dM_;
  std::vector<OrbitalValueTable> dbasis_occ_;

  {
    M_.resize(group_total);
    Slater_occ_.resize(group_total);
    X_.resize(group_total);
    B_.resize(group_total);
    Basis_occ_.resize(group_total);
    Slater_inv_.resize(group_total);
    Slater_inv_basis_.resize(group_total);
    Slater_inv_virt_.resize(group_total);

    dM_.resize(group_total);
    dbasis_occ_.resize(group_total);

    for (int gid = 0; gid < group_total; gid++)
    {
      const int sid    = deriv_wrap_in.getTrialWFGroupIndex(gid);
      const int first  = P.first(gid);
      const int last   = P.last(gid);
      const int particles_in_group = last - first;
      const int orbitals_in_set  = deriv_wrap_in.setOrbitalTotal(sid);
      const int virt_count  = orbitals_in_set - particles_in_group;

      M_[sid].resize(particles_in_group, orbitals_in_set);
      B_[sid].resize(particles_in_group, orbitals_in_set);
      Slater_inv_basis_[sid].resize(particles_in_group, orbitals_in_set);
      Slater_inv_virt_[sid].resize(particles_in_group, virt_count);

      Slater_occ_[sid].resize(particles_in_group, particles_in_group);
      Slater_inv_[sid].resize(particles_in_group, particles_in_group);
      Basis_occ_[sid].resize(particles_in_group, particles_in_group);
      X_[sid].resize(particles_in_group, particles_in_group);

      dM_[sid].resize(particles_in_group, orbitals_in_set);

      dbasis_occ_[sid].resize(particles_in_group, particles_in_group);
    }

    deriv_wrap_in.zeroMatrices(M_);
    deriv_wrap_in.zeroMatrices(Slater_occ_);
    deriv_wrap_in.zeroMatrices(X_);
    deriv_wrap_in.zeroMatrices(B_);
    deriv_wrap_in.zeroMatrices(Slater_inv_);
    deriv_wrap_in.zeroMatrices(Basis_occ_);
    deriv_wrap_in.zeroMatrices(Slater_inv_basis_);
    deriv_wrap_in.zeroMatrices(Slater_inv_virt_);

    deriv_wrap_in.zeroMatrices(dM_);
    deriv_wrap_in.zeroMatrices(dbasis_occ_);
  }

  deriv_wrap_in.fillValueMats(P, M_);
  deriv_wrap_in.extractSpeciesBlocks(M_, Slater_occ_);
  deriv_wrap_in.invertSpeciesBlocks(Slater_occ_, Slater_inv_);
  strain_setup_stopwatch_.grid_end_value();

  strain_orbital_stopwatch_.start();
  std::array<std::vector<OrbitalValueTable>, CORE_DIM * CORE_DIM> dslater_occ_all;
  auto dslater_all_zero = true;
  for (int mu = 0; mu < CORE_DIM; ++mu)
    for (int nu = 0; nu < CORE_DIM; ++nu)
    {
      auto& dslater_occ_cur = dslater_occ_all[mu * CORE_DIM + nu];
      deriv_wrap_in.getStrainDerivMats(P, mu, nu, dM_);
      deriv_wrap_in.extractSpeciesBlocks(dM_, dslater_occ_cur);
      for (const auto& m : dslater_occ_cur)
        for (size_t k = 0; k < m.size() && dslater_all_zero; ++k)
          dslater_all_zero = (m.data()[k] == ValueType(0));
    }
  strain_orbital_stopwatch_.grid_end_value();

  strain_setup_stopwatch_.start();
  if (!dslater_all_zero)
  {
    for (int i = 0; i < H.size(); ++i)
      if (H[i]->usesWavefunction())
        H[i]->buildOneBodyOpMatrix(P, deriv_wrap_in, B_);
    deriv_wrap_in.extractSpeciesBlocks(B_, Basis_occ_);
    deriv_wrap_in.assembleIntermediates(Slater_inv_, B_, M_, X_, Slater_inv_basis_, Slater_inv_virt_);
  }
  strain_setup_stopwatch_.grid_end_value();

  strain_energy_deriv      = 0.0;
  wave_strain_grad = 0.0;

  FullTensor<WorkFloatType, CORE_DIM> direct_hf_tensor(0.0);
  strain_direct_stopwatch_.start();
  for (int i = 0; i < H.size(); ++i)
    if (!H[i]->usesWavefunction())
    {
      FullTensor<WorkFloatType, CORE_DIM> hf_scratch(0.0), pulay_scratch(0.0);
      H[i]->computeStressTensorTerms(P, trial_wavefunction, hf_scratch, pulay_scratch);
      direct_hf_tensor += hf_scratch;
    }
  strain_direct_stopwatch_.grid_end_value();

  HamiltonianTerm::StrainDerivTables dbasis_all;
  strain_dbasis_stopwatch_.start();
  for (auto& dbasis_comp : dbasis_all)
  {
    dbasis_comp.resize(group_total);
    for (int gid = 0; gid < group_total; gid++)
    {
      const int sid = deriv_wrap_in.getTrialWFGroupIndex(gid);
      dbasis_comp[sid].resize(P.last(gid) - P.first(gid), deriv_wrap_in.setOrbitalTotal(sid));
    }
    deriv_wrap_in.zeroMatrices(dbasis_comp);
  }
  for (int i = 0; i < H.size(); ++i)
    if (H[i]->usesWavefunction())
      H[i]->buildOneBodyStrainDerivMatrices(P, deriv_wrap_in, dbasis_all);
  strain_dbasis_stopwatch_.grid_end_value();

  for (int mu = 0; mu < CORE_DIM; ++mu)
    for (int nu = 0; nu < CORE_DIM; ++nu)
    {
      strain_jastrow_stopwatch_.start();
      ValueType jastrow_deriv_val(0.0);
      ParticleSystem::ParticleDerivVec jastrow_deriv_grad;
      ParticleSystem::ParticleSecondDeriv jastrow_deriv_lap;
      jastrow_deriv_grad.resize(P.particleCount());
      jastrow_deriv_lap.resize(P.particleCount());
      jastrow_deriv_grad = 0.0;
      jastrow_deriv_lap = 0.0;

      deriv_wrap_in.getStrainJastrowDeriv(P, mu, nu, jastrow_deriv_val, jastrow_deriv_grad, jastrow_deriv_lap);
      strain_jastrow_stopwatch_.grid_end_value();

      strain_orbital_stopwatch_.start();
      deriv_wrap_in.zeroMatrices(dbasis_occ_);

      const auto& dslater_occ_cur = dslater_occ_all[mu * CORE_DIM + nu];
      deriv_wrap_in.extractSpeciesBlocks(dbasis_all[mu * CORE_DIM + nu], dbasis_occ_);

      ValueType fval_mu_deriv_plain = deriv_wrap_in.computeSpeciesDerivative(Slater_inv_, X_, dslater_occ_cur, dbasis_occ_);
      ValueType fval_mu_deriv   = deriv_wrap_in.traceProductSum(Slater_inv_, dslater_occ_cur);

      fval_mu_deriv += jastrow_deriv_val;
      strain_orbital_stopwatch_.grid_end_value();

      ValueType hf_diag_entry(direct_hf_tensor(mu, nu));

      strain_energy_deriv(mu, nu)      = std::real(fval_mu_deriv_plain + hf_diag_entry);
      wave_strain_grad(mu, nu) = std::real(fval_mu_deriv);
    }
}

void MCHamiltonian::batch_evaluateStrainDerivsViaWrapper(const RefListWithHead<MCHamiltonian>& ham_batch,
                                                 const RefListWithHead<TrialWF>& wavefunction_batch,
                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                 const RefList<FullTensor<WorkFloatType, CORE_DIM>>& strain_energy_deriv_list,
                                                 const RefList<FullTensor<WorkFloatType, CORE_DIM>>& wave_strain_grad_list)
{
  const size_t nw = ham_batch.size();
  if (wavefunction_batch.size() != nw || particle_sets.size() != nw || strain_energy_deriv_list.size() != nw || wave_strain_grad_list.size() != nw)
    throw std::runtime_error("MCHamiltonian::batch_evaluateStrainDerivsViaWrapper: inconsistent walker list sizes.");

  for (size_t iw = 0; iw < nw; ++iw)
    ham_batch[iw].evaluateStrainDerivsViaWrapper(particle_sets[iw], wavefunction_batch[iw],
                                          wavefunction_batch[iw].getOrCreateTrialWFFastDerivWrapper(particle_sets[iw]), strain_energy_deriv_list[iw],
                                          wave_strain_grad_list[iw]);
}

void MCHamiltonian::batch_registerKineticProbe(MCHamiltonian& ham_head, ValueHookVector<WorkFloatType> probe)
{
  ham_head.batch_scratch_handle_.fetchResource().kinetic_probes_.push_back(probe);
}

void MCHamiltonian::batch_registerLocalEnergyProbe(MCHamiltonian& ham_head, ValueHookVector<WorkFloatType> probe)
{
  ham_head.batch_scratch_handle_.fetchResource().kinetic_probes_.push_back(probe);
  ham_head.batch_scratch_handle_.fetchResource().potential_probes_.push_back(probe);
}

void MCHamiltonian::batch_registerLocalPotentialProbe(MCHamiltonian& ham_head, ValueHookVector<WorkFloatType> probe)
{
  ham_head.batch_scratch_handle_.fetchResource().potential_probes_.push_back(probe);
}

void MCHamiltonian::batch_registerLocalIonPotentialProbe(MCHamiltonian& ham_head, ValueHookVector<WorkFloatType> probe)
{
  ham_head.batch_scratch_handle_.fetchResource().ion_potential_probes_.push_back(probe);
}

void MCHamiltonian::attachRandomSource(RngInterface<FullReal>* rng)
{
  for (int i = 0; i < H.size(); i++)
    H[i]->attachRandomSource(rng);
  for (int i = 0; i < extra_ops.size(); i++)
    extra_ops[i]->attachRandomSource(rng);
}

void MCHamiltonian::registerResources(WorkspacePool& resource_bundle) const
{
  auto resource_slot = resource_bundle.registerWorkspace(std::make_unique<MCHamiltonianMultiWalkerResource>());
  for (int i = 0; i < H.size(); ++i)
    H[i]->registerResources(resource_bundle);
}

void MCHamiltonian::borrowResource(WorkspacePool& resource_bundle,
                                     const RefListWithHead<MCHamiltonian>& ham_batch)
{
  auto& ham_head          = ham_batch.getHead();
  ham_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<MCHamiltonianMultiWalkerResource>();
  for (int i_component = 0; i_component < ham_head.H.size(); ++i_component)
  {
    const auto Op_ref_list(extract_op_refs(ham_batch, i_component));
    ham_head.H[i_component]->borrowResource(resource_bundle, Op_ref_list);
  }
}

void MCHamiltonian::returnResource(WorkspacePool& resource_bundle,
                                     const RefListWithHead<MCHamiltonian>& ham_batch)
{
  auto& ham_head = ham_batch.getHead();
  resource_bundle.returnWorkspace(ham_head.batch_scratch_handle_);
  for (int i_component = 0; i_component < ham_head.H.size(); ++i_component)
  {
    const auto Op_ref_list(extract_op_refs(ham_batch, i_component));
    ham_head.H[i_component]->returnResource(resource_bundle, Op_ref_list);
  }
}

bool MCHamiltonian::get(std::ostream& os) const
{
  for (int i = 0; i < H.size(); i++)
  {
    os << "  " << std::setw(16) << std::left << H[i]->displayName();
    H[i]->get(os);
    os << "\n";
  }
  return true;
}

int MCHamiltonian::declareObservableSlots(ParticleSystem& P)
{
  ObservableSet.clear();
  P.CollectedValues.clear();
  P.CollectedValues.rewind();
  for (int i = 0; i < H.size(); ++i)
    H[i]->declareObservableSlots(ObservableSet, P.CollectedValues);
  for (int i = 0; i < extra_ops.size(); ++i)
    extra_ops[i]->declareObservableSlots(ObservableSet, P.CollectedValues);
  propertyOffset = P.PropertyTable.add(ObservableSet.Labels[0]);
  for (int i = 1; i < ObservableSet.size(); ++i)
    P.PropertyTable.add(ObservableSet.Labels[i]);
  collectCount = P.CollectedValues.size();
  run_log() << "\n  MCHamiltonian::add2WalkerProperty added"
            << "\n    " << ObservableSet.size() << " to P::PropertyTable "
            << "\n    " << P.CollectedValues.size() << " to P::CollectedValues "
            << "\n    starting ActiveSlots of the observables in P::PropertyTable = " << propertyOffset << std::endl;
  return ObservableSet.size();
}

void MCHamiltonian::declareObservables(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  for (int i = 0; i < H.size(); ++i)
    H[i]->declareObservables(obs_schema, file);
  for (int i = 0; i < extra_ops.size(); ++i)
    extra_ops[i]->declareObservables(obs_schema, file);
}

void MCHamiltonian::declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  for (int i = 0; i < extra_ops.size(); ++i)
    extra_ops[i]->declareGridOutputs(obs_schema, file);
}

MCHamiltonian::FullReal MCHamiltonian::tally_walker_energies(TrialWF& psi, ParticleSystem& P)
{
  ScopedWallTimer timer_scope_guard(eval_stopwatch_);
  LocalEnergy = 0.0;
  for (int i = 0; i < H.size(); ++i)
  {
    ScopedWallTimer op_timer_scope(brancher_timers_[i]);
    H[i]->tally_walker_energies(psi, P);
    refreshComponent(*H[i], *this, P);
  }
  refreshKinetic(*this, P);
  return LocalEnergy;
}

RefList<HamiltonianTerm> MCHamiltonian::gatherTrialWFDependentOps()
{
  RefList<HamiltonianTerm> wf_dependent_operators;
  for (int i = 0; i < H.size(); i++)
    if (H[i]->usesWavefunction())
      wf_dependent_operators.push_back(*H[i]);
  return wf_dependent_operators;
}

RefListWithHead<HamiltonianTerm> MCHamiltonian::extract_op_refs(const RefListWithHead<MCHamiltonian>& ham_batch,
                                                                  int id)
{
  RefListWithHead<HamiltonianTerm> Op_ref_list(*ham_batch.getHead().H[id]);
  Op_ref_list.reserve(ham_batch.size());
  for (MCHamiltonian& H : ham_batch)
    Op_ref_list.push_back(*(H.H[id]));
  return Op_ref_list;
}

void MCHamiltonian::insertOperator(std::unique_ptr<HamiltonianTerm>&& h, const std::string& attribute_name, bool physical_flag)
{
  h->getUpdateBits()[HamiltonianTerm::OBSERVABLE] = physical_flag;
  if (physical_flag)
  {
    for (int i = 0; i < H.size(); ++i)
    {
      if (H[i]->displayName() == attribute_name)
      {
        run_warning() << "MCHamiltonian::insertOperator cannot " << attribute_name << ". The name is already used" << std::endl;
        return;
      }
    }
    run_log() << "  MCHamiltonian::insertOperator " << attribute_name << " to H, physical Hamiltonian " << std::endl;
    h->setLabel(attribute_name);
    H.push_back(std::move(h));
    std::string kind_name = "Hamiltonian:" + attribute_name;
    brancher_timers_.push_back(allocGlobalTimer(kind_name, timer_level_detailed));
  }
  else
  {
    for (int i = 0; i < extra_ops.size(); ++i)
    {
      if (extra_ops[i]->displayName() == attribute_name)
      {
        run_warning() << "MCHamiltonian::insertOperator cannot " << attribute_name << ". The name is already used" << std::endl;
        return;
      }
    }
    run_log() << "  MCHamiltonian::insertOperator " << attribute_name << " to extra_ops " << std::endl;
    h->setLabel(attribute_name);
    extra_ops.push_back(std::move(h));
  }

  if (physical_flag && (attribute_name == "NonLocalECP" || attribute_name == "SOECP"))
    holdsPhysicalNLPP_ = true;

  if (attribute_name == "L2")
  {
    if (l2_pot_ptr == nullptr)
    {
      l2_pot_ptr = (!(physical_flag) ? (dynamic_cast<AngMomSqPotential*>(extra_ops.back().get())) : (dynamic_cast<AngMomSqPotential*>(H.back().get())));
    }
    else
    {
      RUN_ABORT("MCHamiltonian::insertOperator l2_pot_ptr is supposed to be null. Something went wrong!");
    }
  }
}

void MCHamiltonian::recordOperatorKind(const std::string& name, const std::string& type)
{
  run_log() << "MCHamiltonian::recordOperatorKind added type " << type << " named " << name << std::endl;
  operator_kind_map[name] = type;
}

const std::string& MCHamiltonian::lookupOperatorKind(const std::string& name)
{
  std::map<std::string, std::string>::iterator type = operator_kind_map.find(name);
  if (type == operator_kind_map.end())
    RUN_ABORT("MCHamiltonian::lookupOperatorKind\n  operator type not found for name " + name);
  return type->second;
}

void MCHamiltonian::refreshSource(ParticleSystem& s)
{
  for (int i = 0; i < H.size(); ++i)
    H[i]->refreshSource(s);
  for (int i = 0; i < extra_ops.size(); ++i)
    extra_ops[i]->refreshSource(s);
}

void MCHamiltonian::reinitObservables(int start, int collectable_total)
{
  ObservableSet.clear();
  PooledValues estimator_buffer;
  estimator_buffer.rewind();
  for (int i = 0; i < H.size(); ++i)
    H[i]->declareObservableSlots(ObservableSet, estimator_buffer);
  for (int i = 0; i < extra_ops.size(); ++i)
    extra_ops[i]->declareObservableSlots(ObservableSet, estimator_buffer);
  if (estimator_buffer.size() != collectable_total)
  {
    RUN_ABORT("  MCHamiltonian::reinitObservables collectCount != collectable_total");
  }
  propertyOffset         = start;
  collectCount = collectable_total;
}

void MCHamiltonian::notifyOperatorsOfProbe()
{
  for (int i = 0; i < H.size(); ++i)
    H[i]->notifyPerParticleListener();
}

void MCHamiltonian::refreshComponent(HamiltonianTerm& op, MCHamiltonian& ham, ParticleSystem& particle_set)
{
  if (simlib::isnan(op.valueAt()))
  {
    std::ostringstream msg;
    msg << "MCHamiltonian::refreshComponent component " << op.displayName() << " returns NaN." << std::endl;
    particle_set.print(msg);
    throw std::runtime_error(msg.str());
  }
  ham.LocalEnergy += op.valueAt();
  op.writeObservableValues(ham.ObservableSet);
  op.writeParticleValues(particle_set.PropertyTable, ham.propertyOffset);
}

void MCHamiltonian::refreshKinetic(MCHamiltonian& ham, ParticleSystem& particle_set)
{
  ham.KineticTerm                     = ham.H[0]->valueAt();
  particle_set.PropertyTable[WP::LOCAL_ENERGY_PROP]    = ham.LocalEnergy;
  particle_set.PropertyTable[WP::LOCAL_POTENTIAL_PROP] = ham.LocalEnergy - ham.KineticTerm;
}

}
