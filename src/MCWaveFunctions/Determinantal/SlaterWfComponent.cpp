

#include "SlaterWfComponent.h"
#include "Transport/MpiContext.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "MCWaveFunctions/Determinantal/SlaterDeterminantBase.h"

namespace simlib
{

using WaveAmplitude = PsiPart::WaveAmplitude;

SlaterWfComponent::SlaterWfComponent(ParticleSystem& targetParticle,
                     std::vector<std::unique_ptr<ORBITALSet>>&& orbitalsets,
                     std::vector<std::unique_ptr<SlaterDeterminantBase>>&& spin_blocks,
                     const std::string& impl_type_name)
    : orbitalsets_(std::move(orbitalsets)), SpinBlocks(std::move(spin_blocks))
{
  assert(SpinBlocks.size() == targetParticle.species_total());

  RangeEnd.resize(targetParticle.species_total());
  for (int i = 0; i < RangeEnd.size(); ++i)
    RangeEnd[i] = targetParticle.last(i) - 1;
}

SlaterWfComponent::~SlaterWfComponent() = default;

template<typename OP>
void SlaterWfComponent::for_each_spin_block(const RefListWithHead<PsiPart>& component_ref_list, OP&& op) const
{
  for (int i = 0; i < SpinBlocks.size(); ++i)
    op(*SpinBlocks[i], extract_spin_block_refs(i, component_ref_list));
}

template<typename OP>
void SlaterWfComponent::with_particle_block(int iat, const RefListWithHead<PsiPart>& component_ref_list, OP&& op) const
{
  op(*SpinBlocks[getBlockID(iat)], particle_block_refs(iat, component_ref_list));
}

std::unique_ptr<PsiPart> SlaterWfComponent::makeReplica(ParticleSystem& tqp) const
{
  std::vector<std::unique_ptr<ORBITALSet>> orbitalset_clones;
  for (const auto& phi : orbitalsets_)
    orbitalset_clones.emplace_back(phi->makeReplica());

  std::vector<std::unique_ptr<SlaterDeterminantBase>> spin_blocks;
  for (const auto& det : SpinBlocks)
  {
    auto it = std::find_if(orbitalsets_.begin(), orbitalsets_.end(),
                           [&](const std::unique_ptr<ORBITALSet>& orbitalset) { return orbitalset.get() == &det->getOrbitalSetRef(); });
    if (it == orbitalsets_.end())
      throw std::runtime_error("Bug! The orbitalset of a determinant doesn't reference orbitalsets owned by SlaterWfComponent.");
    else
      spin_blocks.emplace_back(det->copyStateFrom(**(orbitalset_clones.begin() + std::distance(orbitalsets_.begin(), it))));
  }
  auto copied_instance = std::make_unique<SlaterWfComponent>(tqp, std::move(orbitalset_clones), std::move(spin_blocks));
  assert(copied_instance->hasOptimizableOrbitals() == hasOptimizableOrbitals());
  return copied_instance;
}

void SlaterWfComponent::registerResources(WorkspacePool& resource_bundle) const
{
  for (const auto& orbitalset : orbitalsets_)
    orbitalset->registerResources(resource_bundle);
  for (int i = 0; i < SpinBlocks.size(); ++i)
    SpinBlocks[i]->registerResources(resource_bundle);
}

void SlaterWfComponent::borrowResource(WorkspacePool& resource_bundle,
                                const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& slater_head = component_ref_list.getDowncastHead<SlaterWfComponent>();

  for (int i = 0; i < orbitalsets_.size(); i++)
  {
    auto& phi_head = *slater_head.orbitalsets_[i];
    RefListWithHead<ORBITALSet> base_orbital_list(phi_head);
    for (PsiPart& wfc : component_ref_list)
    {
      auto& sd = static_cast<SlaterWfComponent&>(wfc);
      base_orbital_list.push_back(*sd.orbitalsets_[i]);
    }
    phi_head.borrowResource(resource_bundle, base_orbital_list);
  }

  for_each_spin_block(component_ref_list,
                      [&](SlaterDeterminantBase& det, const RefListWithHead<PsiPart>& spin_block_list) {
                        det.borrowResource(resource_bundle, spin_block_list);
                      });
}

void SlaterWfComponent::returnResource(WorkspacePool& resource_bundle,
                                const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& slater_head = component_ref_list.getDowncastHead<SlaterWfComponent>();

  for (int i = 0; i < orbitalsets_.size(); i++)
  {
    auto& phi_head = *slater_head.orbitalsets_[i];
    RefListWithHead<ORBITALSet> base_orbital_list(phi_head);
    for (PsiPart& wfc : component_ref_list)
    {
      auto& sd = static_cast<SlaterWfComponent&>(wfc);
      base_orbital_list.push_back(*sd.orbitalsets_[i]);
    }

    phi_head.returnResource(resource_bundle, base_orbital_list);
  }

  for_each_spin_block(component_ref_list,
                      [&](SlaterDeterminantBase& det, const RefListWithHead<PsiPart>& spin_block_list) {
                        det.returnResource(resource_bundle, spin_block_list);
                      });
}

void SlaterWfComponent::registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const
{
  for (int i = 0; i < SpinBlocks.size(); ++i)
  {
    SpinBlocks[i]->registerTrialWFFastDerivWrapper(P, twf);
  }
}

bool SlaterWfComponent::hasOptimizableOrbitals() const
{
  return std::any_of(orbitalsets_.begin(), orbitalsets_.end(), [](const auto& phi) { return phi->hasOptimizableOrbitals(); });
}

void SlaterWfComponent::gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs)
{
  for (const auto& orbitalset : orbitalsets_)
    orbitalset->gatherOptimizableRefs(optim_object_refs);
}

RefListWithHead<PsiPart> SlaterWfComponent::extract_spin_block_refs(
    int det_index,
    const RefListWithHead<PsiPart>& component_ref_list) const
{
  RefListWithHead<PsiPart> Spin_block_list(*component_ref_list.getDowncastHead<SlaterWfComponent>().SpinBlocks[det_index]);
  Spin_block_list.reserve(component_ref_list.size());
  for (PsiPart& wfc : component_ref_list)
    Spin_block_list.push_back(*static_cast<SlaterWfComponent&>(wfc).SpinBlocks[det_index]);
  return Spin_block_list;
}

RefListWithHead<PsiPart> SlaterWfComponent::particle_block_refs(
    int iat,
    const RefListWithHead<PsiPart>& component_ref_list) const
{
  return extract_spin_block_refs(getBlockID(iat), component_ref_list);
}

void SlaterWfComponent::declareWalkerFields(ParticleSystem& P, StateBufferType& buf)
{
  TRACE_PSI_BUFFER(" SlaterWfComponent::declareWalkerFields ", buf.current());
  for (int i = 0; i < SpinBlocks.size(); ++i)
    SpinBlocks[i]->declareWalkerFields(P, buf);
  TRACE_PSI_BUFFER(" SlaterWfComponent::declareWalkerFields ", buf.current());
}

SlaterWfComponent::LogPsiValue SlaterWfComponent::packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute)
{
  TRACE_PSI_BUFFER(" SlaterWfComponent::packToBuffer ", buf.current());
  log_amplitude_ = 0.0;
  for (int i = 0; i < SpinBlocks.size(); ++i)
    log_amplitude_ += SpinBlocks[i]->packToBuffer(P, buf, fullrecompute);
  TRACE_PSI_BUFFER(" SlaterWfComponent::packToBuffer ", buf.current());
  return log_amplitude_;
}

void SlaterWfComponent::readStateFromBuffer(ParticleSystem& P, StateBufferType& buf)
{
  TRACE_PSI_BUFFER(" SlaterWfComponent::readStateFromBuffer ", buf.current());
  for (int i = 0; i < SpinBlocks.size(); i++)
    SpinBlocks[i]->readStateFromBuffer(P, buf);
  TRACE_PSI_BUFFER(" SlaterWfComponent::readStateFromBuffer ", buf.current());
}

SlaterDeterminantBase& SlaterWfComponent::getSpinBlock(int i) { return *SpinBlocks[i]; }

const SlaterDeterminantBase& SlaterWfComponent::getSpinBlock(int i) const { return *SpinBlocks[i]; }

ORBITALSet& SlaterWfComponent::getOrbitalSetRef(int i) { return SpinBlocks[i]->getOrbitalSetRef(); }

void SlaterWfComponent::computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values)
{
  return SpinBlocks[getBlockID(VP.refParticleIndex)]->computeRatios(VP, ratio_values);
}

void SlaterWfComponent::computeSpinorRatios(const ProbeParticleSet& VP,
                                     const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                     std::vector<ValueType>& ratio_values)
{
  return SpinBlocks[getBlockID(VP.refParticleIndex)]->computeSpinorRatios(VP, spin_mult_pair, ratio_values);
}

void SlaterWfComponent::batch_computeRatios(const RefListWithHead<PsiPart>& component_ref_list,
                                  const RefListWithHead<const ProbeParticleSet>& vp_group,
                                  std::vector<std::vector<ValueType>>& ratio_values) const
{
  if (component_ref_list.size())
  {
    const int det_index = getBlockID(vp_group[0].refParticleIndex);
    SpinBlocks[det_index]->batch_computeRatios(extract_spin_block_refs(det_index, component_ref_list), vp_group, ratio_values);
  }
}

void SlaterWfComponent::batch_computeSpinorRatios(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<const ProbeParticleSet>& vp_group,
    const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
    std::vector<std::vector<ValueType>>& ratio_values) const
{
  if (component_ref_list.size())
  {
    const int det_index = getBlockID(vp_group[0].refParticleIndex);
    SpinBlocks[det_index]->batch_computeSpinorRatios(extract_spin_block_refs(det_index, component_ref_list), vp_group, spin_factor_pair_list,
                                          ratio_values);
  }
}

WaveAmplitude SlaterWfComponent::ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient)
{ return SpinBlocks[getBlockID(iat)]->ratioAndGrad(P, iat, single_move_gradient); }

WaveAmplitude SlaterWfComponent::ratioAndGradWithSpin(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient, ComplexNum& spin_derivative_iat)
{ return SpinBlocks[getBlockID(iat)]->ratioAndGradWithSpin(P, iat, single_move_gradient, spin_derivative_iat); }

void SlaterWfComponent::batch_ratioAndGrad(const RefListWithHead<PsiPart>& component_ref_list,
                             const RefListWithHead<ParticleSystem>& particle_sets,
                             int iat,
                             std::vector<WaveAmplitude>& ratio_values,
                             std::vector<SpatialDeriv>& grad_current) const
{
  with_particle_block(iat, component_ref_list, [&](SlaterDeterminantBase& det, const RefListWithHead<PsiPart>& block_list) {
    det.batch_ratioAndGrad(block_list, particle_sets, iat, ratio_values, grad_current);
  });
}

void SlaterWfComponent::batch_ratioAndGradWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                                     const RefListWithHead<ParticleSystem>& particle_sets,
                                     int iat,
                                     std::vector<WaveAmplitude>& ratio_values,
                                     std::vector<SpatialDeriv>& grad_current,
                                     std::vector<ComplexNum>& spin_deriv_current) const
{
  with_particle_block(iat, component_ref_list, [&](SlaterDeterminantBase& det, const RefListWithHead<PsiPart>& block_list) {
    det.batch_ratioAndGradWithSpin(block_list, particle_sets, iat, ratio_values, grad_current, spin_deriv_current);
  });
}

void SlaterWfComponent::batch_computeGradientWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    int iat,
                                    std::vector<SpatialDeriv>& grad_current,
                                    std::vector<ComplexNum>& spin_deriv_current) const
{
  with_particle_block(iat, component_ref_list, [&](SlaterDeterminantBase& det, const RefListWithHead<PsiPart>& block_list) {
    det.batch_computeGradientWithSpin(block_list, particle_sets, iat, grad_current, spin_deriv_current);
  });
}

void SlaterWfComponent::computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values)
{
  for (int i = 0; i < SpinBlocks.size(); ++i)
    SpinBlocks[i]->computeRatiosAllToOne(P, ratio_values);
}

SlaterWfComponent::LogPsiValue SlaterWfComponent::computeLogValue(const ParticleSystem& P,
                                           ParticleSystem::ParticleDerivVec& G,
                                           ParticleSystem::ParticleSecondDeriv& L)
{
  log_amplitude_ = 0.0;
  for (int i = 0; i < SpinBlocks.size(); ++i)
    log_amplitude_ += SpinBlocks[i]->computeLogValue(P, G, L);
  return log_amplitude_;
}

void SlaterWfComponent::batch_computeLogValue(const RefListWithHead<PsiPart>& component_ref_list,
                               const RefListWithHead<ParticleSystem>& particle_sets,
                               const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                               const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list) const
{
  constexpr LogPsiValue cnil(0);

  for (int iw = 0; iw < component_ref_list.size(); iw++)
    component_ref_list.getDowncastElement<SlaterWfComponent>(iw).log_amplitude_ = cnil;

  for (int i = 0; i < SpinBlocks.size(); ++i)
  {
    const auto Spin_block_list(extract_spin_block_refs(i, component_ref_list));
    SpinBlocks[i]->batch_computeLogValue(Spin_block_list, particle_sets, grad_list, lap_list);
    for (int iw = 0; iw < component_ref_list.size(); iw++)
      component_ref_list.getDowncastElement<SlaterWfComponent>(iw).log_amplitude_ += Spin_block_list[iw].get_cached_log();
  }
}

SlaterWfComponent::LogPsiValue SlaterWfComponent::computeLogGradLap(const ParticleSystem& P,
                                          ParticleSystem::ParticleDerivVec& G,
                                          ParticleSystem::ParticleSecondDeriv& L,
                                          bool full_recompute)
{
  log_amplitude_ = 0.0;
  for (int i = 0; i < SpinBlocks.size(); ++i)
    log_amplitude_ += SpinBlocks[i]->computeLogGradLap(P, G, L, full_recompute);
  return log_amplitude_;
}

void SlaterWfComponent::batch_computeLogGradLap(const RefListWithHead<PsiPart>& component_ref_list,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                              const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                              bool fullrecompute) const
{
  constexpr LogPsiValue cnil(0);

  for (int iw = 0; iw < component_ref_list.size(); iw++)
    component_ref_list.getDowncastElement<SlaterWfComponent>(iw).log_amplitude_ = cnil;

  for (int i = 0; i < SpinBlocks.size(); ++i)
  {
    const auto Spin_block_list(extract_spin_block_refs(i, component_ref_list));
    SpinBlocks[i]->batch_computeLogGradLap(Spin_block_list, particle_sets, grad_list, lap_list, fullrecompute);
    for (int iw = 0; iw < component_ref_list.size(); iw++)
      component_ref_list.getDowncastElement<SlaterWfComponent>(iw).log_amplitude_ += Spin_block_list[iw].get_cached_log();
  }
}

PsiPart::SpatialDeriv SlaterWfComponent::computeGradient(ParticleSystem& P, int iat)
{
  return SpinBlocks[getBlockID(iat)]->computeGradient(P, iat);
}

PsiPart::SpatialDeriv SlaterWfComponent::computeGradientWithSpin(ParticleSystem& P, int iat, ComplexNum& spin_derivative)
{
  return SpinBlocks[getBlockID(iat)]->computeGradientWithSpin(P, iat, spin_derivative);
}

void SlaterWfComponent::batch_computeGradient(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            std::vector<SpatialDeriv>& grad_current) const
{
  with_particle_block(iat, component_ref_list, [&](SlaterDeterminantBase& det, const RefListWithHead<PsiPart>& block_list) {
    det.batch_computeGradient(block_list, particle_sets, iat, grad_current);
  });
}

WaveAmplitude SlaterWfComponent::ratio(ParticleSystem& P, int iat) { return SpinBlocks[getBlockID(iat)]->ratio(P, iat); }

void SlaterWfComponent::batch_calcRatio(const RefListWithHead<PsiPart>& component_ref_list,
                             const RefListWithHead<ParticleSystem>& particle_sets,
                             int iat,
                             std::vector<WaveAmplitude>& ratio_values) const
{
  with_particle_block(iat, component_ref_list, [&](SlaterDeterminantBase& det, const RefListWithHead<PsiPart>& block_list) {
    det.batch_calcRatio(block_list, particle_sets, iat, ratio_values);
  });
}

void SlaterWfComponent::rebuild_state(const ParticleSystem& P)
{
  for (int i = 0; i < SpinBlocks.size(); ++i)
    SpinBlocks[i]->rebuild_state(P);
}

void SlaterWfComponent::batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                             const RefListWithHead<ParticleSystem>& particle_sets,
                             const std::vector<bool>& rebuild_state) const
{
  for (int i = 0; i < SpinBlocks.size(); ++i)
    SpinBlocks[i]->batch_rebuildState(extract_spin_block_refs(i, component_ref_list), particle_sets, rebuild_state);
}

SlaterWfComponent::LogPsiValue SlaterWfComponent::sum_block_logs() const
{
  LogPsiValue log_sum = 0.0;
  for (int i = 0; i < SpinBlocks.size(); ++i)
    log_sum += SpinBlocks[i]->get_cached_log();
  return log_sum;
}

void SlaterWfComponent::revertMove(int iat) { return SpinBlocks[getBlockID(iat)]->revertMove(iat); }

void SlaterWfComponent::commitMove(ParticleSystem& P, int iat, bool allow_delayed_update)
{
  SpinBlocks[getBlockID(iat)]->commitMove(P, iat, allow_delayed_update);
  log_amplitude_ = sum_block_logs();
}

void SlaterWfComponent::batch_commitOrRevertMove(const RefListWithHead<PsiPart>& component_ref_list,
                                     const RefListWithHead<ParticleSystem>& particle_sets,
                                     int iat,
                                     const std::vector<bool>& accepted_flags,
                                     bool allow_delayed_update) const
{
  const int moved_block = getBlockID(iat);

  SpinBlocks[moved_block]->batch_commitOrRevertMove(extract_spin_block_refs(moved_block, component_ref_list), particle_sets, iat,
                                                    accepted_flags, allow_delayed_update);

  for (int iw = 0; iw < component_ref_list.size(); iw++)
    if (accepted_flags[iw])
    {
      auto& walker_slater          = component_ref_list.getDowncastElement<SlaterWfComponent>(iw);
      walker_slater.log_amplitude_ = walker_slater.sum_block_logs();
    }
}

void SlaterWfComponent::finishUpdates()
{
  for (int i = 0; i < SpinBlocks.size(); i++)
    SpinBlocks[i]->finishUpdates();
}

void SlaterWfComponent::batch_finishUpdates(const RefListWithHead<PsiPart>& component_ref_list) const
{
  for_each_spin_block(component_ref_list,
                      [](SlaterDeterminantBase& det, const RefListWithHead<PsiPart>& spin_block_list) {
                        det.batch_finishUpdates(spin_block_list);
                      });
}

void SlaterWfComponent::syncVariableIndices(const TunableParamSet& active)
{
  for (const auto& orbitalset : orbitalsets_)
    if (orbitalset->hasOptimizableOrbitals())
      orbitalset->syncVariableIndices(active);
}

void SlaterWfComponent::computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                            const TunableParamSet& optimizable_params,
                                            const std::vector<ValueType>& weight_values,
                                            const std::vector<ValueType>& coeff_ratio_vals,
                                            Vector<ValueType>& param_deriv_local_op)
{ SpinBlocks[getBlockID(VP.refParticleIndex)]->computeWeightedDerivRatios(VP, optimizable_params, weight_values, coeff_ratio_vals, param_deriv_local_op); }

void SlaterWfComponent::computeWeightedSpinorDerivRatios(const ProbeParticleSet& VP,
                                                  const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                                  const TunableParamSet& optimizable_params,
                                                  const std::vector<ValueType>& weight_values,
                                                  const std::vector<ValueType>& coeff_ratio_vals,
                                                  Vector<ValueType>& param_deriv_local_op)
{
  SpinBlocks[getBlockID(VP.refParticleIndex)]->computeWeightedSpinorDerivRatios(VP, spin_mult_pair, optimizable_params, weight_values, coeff_ratio_vals,
                                                                param_deriv_local_op);
}

void SlaterWfComponent::computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out)
{
  hessians_out.resize(P.particleCount());
  SecondDerivVector tmp;
  tmp.resize(P.particleCount());
  for (int i = 0; i < SpinBlocks.size(); ++i)
  {
    tmp = 0;
    SpinBlocks[i]->computeHessian(P, tmp);
    hessians_out += tmp;
  }
}

PsiPart::SpatialDeriv SlaterWfComponent::computeSourceGradient(ParticleSystem& P, ParticleSystem& src, int iat)
{
  SpatialDeriv G = SpatialDeriv();
  for (int iz = 0; iz < SpinBlocks.size(); iz++)
    G += SpinBlocks[iz]->computeSourceGradient(P, src, iat);
  return G;
}

PsiPart::SpatialDeriv SlaterWfComponent::computeSourceGradient(
    ParticleSystem& P,
    ParticleSystem& src,
    int iat,
    FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
    FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim)
{
  SpatialDeriv G = SpatialDeriv();
  for (int iz = 0; iz < SpinBlocks.size(); iz++)
    G += SpinBlocks[iz]->computeSourceGradient(P, src, iat, second_grads, lapl_per_dim);
  return G;
}

void SlaterWfComponent::collectOptimizerDerivs(ParticleSystem& P,
                                    const TunableParamSet& active,
                                    Vector<ValueType>& logpsi_param_derivs,
                                    Vector<ValueType>& param_deriv_local_op)
{
  for (int i = 0; i < SpinBlocks.size(); i++)
    SpinBlocks[i]->collectOptimizerDerivs(P, active, logpsi_param_derivs, param_deriv_local_op);
}

void SlaterWfComponent::collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& active, Vector<ValueType>& logpsi_param_derivs)
{
  for (int i = 0; i < SpinBlocks.size(); i++)
    SpinBlocks[i]->collectOptimizerDerivsWF(P, active, logpsi_param_derivs);
}

}
