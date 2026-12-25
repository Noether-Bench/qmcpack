

#include "PsiPart.h"

#include <algorithm>
#include <stdexcept>

namespace simlib
{
using WaveAmplitude = PsiPart::WaveAmplitude;

namespace
{
template<typename Visit>
void forEachWalker(const RefListWithHead<PsiPart>& walker_components,
                   const RefListWithHead<ParticleSystem>& particle_sets,
                   Visit&& visit)
{
  for (int iw = 0; iw < walker_components.size(); iw++)
    visit(iw, walker_components[iw], particle_sets[iw]);
}

void applyMoveDecision(PsiPart& wfc, ParticleSystem& P, int iat, bool move_accepted, bool allow_delayed_update)
{
  if (move_accepted)
    wfc.commitMove(P, iat, allow_delayed_update);
  else
    wfc.revertMove(iat);
}
} // namespace

PsiPart::PsiPart(const std::string& obj_name)
    : ScopeMode(WHOLE_WALKER), Wf_buffer_nbytes(0), estimator_name_(obj_name), log_amplitude_(0.0)
{}

PsiPart::~PsiPart() = default;

std::unique_ptr<PsiPart> PsiPart::makeReplica(ParticleSystem& tpq) const
{
  throw std::runtime_error("PsiPart::makeReplica is not implemented by " + classIdentifier());
}

void PsiPart::batch_setupGroup(const RefListWithHead<PsiPart>& component_ref_list,
                                            const RefListWithHead<ParticleSystem>& particle_sets,
                                            int ig) const
{
  assert(this == &component_ref_list.getHead());
  for (int iw = 0; iw < component_ref_list.size(); iw++)
    component_ref_list[iw].setupGroup(particle_sets[iw], ig);
}

void PsiPart::registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const
{
  throw std::runtime_error("PsiPart::registerTrialWFFastDerivWrapper is not implemented by " +
                           classIdentifier());
}

void PsiPart::gatherOptimizableRefs(UniqueTunableRefs&)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::gatherOptimizableRefs "
                           "must be overloaded when the WFC is optimizable.");
}

void PsiPart::batch_computeLogValue(const RefListWithHead<PsiPart>& component_ref_list,
                                           const RefListWithHead<ParticleSystem>& particle_sets,
                                           const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                                           const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list) const
{
  assert(this == &component_ref_list.getHead());
  for (int iw = 0; iw < component_ref_list.size(); iw++)
    component_ref_list[iw].computeLogValue(particle_sets[iw], grad_list[iw], lap_list[iw]);
}

void PsiPart::batch_computeLogPsiAllParticles(const RefListWithHead<PsiPart>& component_ref_list,
                                                       const RefListWithHead<ParticleSystem>& particle_sets,
                                                       const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                                                       const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                                                       const std::vector<bool>& active_particle_mask) const
{
  for (int iw = 0; iw < component_ref_list.size(); ++iw)
    if (active_particle_mask[iw])
      component_ref_list[iw].computeLogValue(particle_sets[iw], grad_list[iw], lap_list[iw]);
}

template<>
void PsiPart::batch_computeGradient<OffsetKind::POS>(const RefListWithHead<PsiPart>& component_ref_list,
                                                     const RefListWithHead<ParticleSystem>& particle_sets,
                                                     const int iat,
                                                     TrialWFGradients<OffsetKind::POS>& grad_current) const
{
  batch_computeGradient(component_ref_list, particle_sets, iat, grad_current.position_gradient_list);
}

template<>
void PsiPart::batch_computeGradient<OffsetKind::SPIN_AUGMENTED>(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<ParticleSystem>& particle_sets,
    const int iat,
    TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& grad_current) const
{
  batch_computeGradientWithSpin(component_ref_list, particle_sets, iat, grad_current.position_gradient_list,
                                grad_current.spin_gradient_list);
}

void PsiPart::batch_computeGradient(const RefListWithHead<PsiPart>& component_ref_list,
                                        const RefListWithHead<ParticleSystem>& particle_sets,
                                        int iat,
                                        std::vector<SpatialDeriv>& grad_current) const
{
  assert(this == &component_ref_list.getHead());
  std::transform(component_ref_list.begin(), component_ref_list.end(), particle_sets.begin(), grad_current.begin(),
                 [iat](PsiPart& wfc, ParticleSystem& P) { return wfc.computeGradient(P, iat); });
}

void PsiPart::batch_computeGradientWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                                                const RefListWithHead<ParticleSystem>& particle_sets,
                                                int iat,
                                                std::vector<SpatialDeriv>& grad_current,
                                                std::vector<ComplexNum>& spin_deriv_current) const
{
  const int walker_count = component_ref_list.size();
  batch_computeGradient(component_ref_list, particle_sets, iat, grad_current);
  std::fill_n(spin_deriv_current.begin(), walker_count, ComplexNum(0));
}

void PsiPart::batch_evalGradSpin_serialLoop(const RefListWithHead<PsiPart>& component_ref_list,
                                                           const RefListWithHead<ParticleSystem>& particle_sets,
                                                           int iat,
                                                           std::vector<SpatialDeriv>& grad_current,
                                                           std::vector<ComplexNum>& spin_deriv_current) const
{
  assert(this == &component_ref_list.getHead());
  for (int iw = 0; iw < component_ref_list.size(); iw++)
  {
    spin_deriv_current[iw] = 0;
    grad_current[iw]     = component_ref_list[iw].computeGradientWithSpin(particle_sets[iw], iat, spin_deriv_current[iw]);
  }
}

void PsiPart::batch_calcRatio(const RefListWithHead<PsiPart>& component_ref_list,
                                         const RefListWithHead<ParticleSystem>& particle_sets,
                                         int iat,
                                         std::vector<WaveAmplitude>& ratio_values) const
{
  assert(this == &component_ref_list.getHead());
  forEachWalker(component_ref_list, particle_sets, [&](int iw, PsiPart& wfc, ParticleSystem& P) {
    ratio_values[iw] = wfc.ratio(P, iat);
  });
}

PsiPart::SpatialDeriv PsiPart::computeGradient(ParticleSystem& P, int iat)
{
  throw std::runtime_error("PsiPart::computeGradient is not implemented by " + classIdentifier());
}

WaveAmplitude PsiPart::ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient)
{
  throw std::runtime_error("PsiPart::ratioAndGrad is not implemented by " + classIdentifier());
}

template<>
void PsiPart::batch_ratioAndGrad<OffsetKind::POS>(const RefListWithHead<PsiPart>& component_ref_list,
                                                  const RefListWithHead<ParticleSystem>& particle_sets,
                                                  int iat,
                                                  std::vector<WaveAmplitude>& ratio_values,
                                                  TrialWFGradients<OffsetKind::POS>& proposed_gradients) const
{
  batch_ratioAndGrad(component_ref_list, particle_sets, iat, ratio_values, proposed_gradients.position_gradient_list);
}

template<>
void PsiPart::batch_ratioAndGrad<OffsetKind::SPIN_AUGMENTED>(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<ParticleSystem>& particle_sets,
    int iat,
    std::vector<WaveAmplitude>& ratio_values,
    TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& proposed_gradients) const
{
  batch_ratioAndGradWithSpin(component_ref_list, particle_sets, iat, ratio_values,
                             proposed_gradients.position_gradient_list, proposed_gradients.spin_gradient_list);
}

void PsiPart::batch_ratioAndGrad(const RefListWithHead<PsiPart>& component_ref_list,
                                         const RefListWithHead<ParticleSystem>& particle_sets,
                                         int iat,
                                         std::vector<WaveAmplitude>& ratio_values,
                                         std::vector<SpatialDeriv>& proposed_gradients) const
{
  assert(this == &component_ref_list.getHead());
  forEachWalker(component_ref_list, particle_sets, [&](int iw, PsiPart& wfc, ParticleSystem& P) {
    ratio_values[iw] = wfc.ratioAndGrad(P, iat, proposed_gradients[iw]);
  });
}

void PsiPart::batch_ratioAndGradWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                 int iat,
                                                 std::vector<WaveAmplitude>& ratio_values,
                                                 std::vector<SpatialDeriv>& proposed_gradients,
                                                 std::vector<ComplexNum>& spin_deriv_new) const
{
  batch_ratioAndGrad(component_ref_list, particle_sets, iat, ratio_values, proposed_gradients);
}

void PsiPart::batch_ratioGradSpin_serialLoop(const RefListWithHead<PsiPart>& component_ref_list,
                                                            const RefListWithHead<ParticleSystem>& particle_sets,
                                                            int iat,
                                                            std::vector<WaveAmplitude>& ratio_values,
                                                            std::vector<SpatialDeriv>& proposed_gradients,
                                                            std::vector<ComplexNum>& spin_deriv_new) const
{
  assert(this == &component_ref_list.getHead());
  for (int iw = 0; iw < component_ref_list.size(); iw++)
    ratio_values[iw] = component_ref_list[iw].ratioAndGradWithSpin(particle_sets[iw], iat, proposed_gradients[iw], spin_deriv_new[iw]);
}

PsiPart::LogPsiValue PsiPart::computeLogGradLap(const ParticleSystem& P,
                                                                  ParticleSystem::ParticleDerivVec& G,
                                                                  ParticleSystem::ParticleSecondDeriv& L,
                                                                  bool fullrecompute)
{
  return computeLogValue(P, G, L);
}

void PsiPart::batch_computeLogGradLap(const RefListWithHead<PsiPart>& component_ref_list,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                                          const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                                          bool fullrecompute) const
{
  assert(this == &component_ref_list.getHead());
  for (int iw = 0; iw < component_ref_list.size(); iw++)
    component_ref_list[iw].computeLogGradLap(particle_sets[iw], grad_list[iw], lap_list[iw], fullrecompute);
}

void PsiPart::computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values)
{
  assert(P.particleCount() == ratio_values.size());
  for (int i = 0; i < P.particleCount(); ++i)
    ratio_values[i] = ratio(P, i);
}

void PsiPart::computeRatios(const ProbeParticleSet& P, std::vector<ValueType>& ratio_values)
{
  throw std::runtime_error("PsiPart::computeRatios is not implemented by " + classIdentifier());
}

void PsiPart::computeSpinorRatios(const ProbeParticleSet& P,
                                                 const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                                 std::vector<ValueType>& ratio_values)
{
  computeRatios(P, ratio_values);
}

void PsiPart::batch_computeRatios(const RefListWithHead<PsiPart>& component_ref_list,
                                              const RefListWithHead<const ProbeParticleSet>& vp_group,
                                              std::vector<std::vector<ValueType>>& ratio_values) const
{
  assert(this == &component_ref_list.getHead());
  for (int iw = 0; iw < component_ref_list.size(); iw++)
    component_ref_list[iw].computeRatios(vp_group[iw], ratio_values[iw]);
}

void PsiPart::batch_computeSpinorRatios(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<const ProbeParticleSet>& vp_group,
    const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
    std::vector<std::vector<ValueType>>& ratio_values) const
{
  batch_computeRatios(component_ref_list, vp_group, ratio_values);
}

void PsiPart::batch_evalSpinorRatios_serialLoop(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<const ProbeParticleSet>& vp_group,
    const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
    std::vector<std::vector<ValueType>>& ratio_values) const
{
  assert(this == &component_ref_list.getHead());
  for (int iw = 0; iw < component_ref_list.size(); iw++)
    component_ref_list[iw].computeSpinorRatios(vp_group[iw], spin_factor_pair_list[iw], ratio_values[iw]);
}

void PsiPart::fillStrainRatios(const ProbeParticleSet& VP,
                                                      const int mu,
                                                      const int nu,
                                                      std::vector<ValueType>& ratio_values,
                                                      std::vector<ValueType>& deriv_ratios)
{
  throw std::logic_error("Bug!! " + classIdentifier() +
                         "::fillStrainRatios "
                         "must be overloaded.");
}

void PsiPart::fillStrainRatiosAll(
    const ProbeParticleSet& VP,
    std::vector<ValueType>& ratio_values,
    std::array<std::vector<ValueType>, CORE_DIM * CORE_DIM>& deriv_ratios)
{
  for (int mu = 0; mu < CORE_DIM; ++mu)
    for (int nu = 0; nu < CORE_DIM; ++nu)
      fillStrainRatios(VP, mu, nu, ratio_values, deriv_ratios[mu * CORE_DIM + nu]);
}

void PsiPart::batch_commitOrRevertFullMove(const RefListWithHead<PsiPart>& component_ref_list,
                                                             const RefListWithHead<ParticleSystem>& particle_sets,
                                                             const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                                                             const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                                                             const std::vector<bool>& accept_flags) const
{
  for (int iw = 0; iw < component_ref_list.size(); ++iw)
    if (!accept_flags[iw])
      component_ref_list[iw].computeLogValue(particle_sets[iw], grad_list[iw], lap_list[iw]);
}

void PsiPart::rebuild_state(const ParticleSystem& P)
{
  ParticleSystem::ParticleDerivVec scratch_grad(P.particleCount());
  ParticleSystem::ParticleSecondDeriv scratch_lap(P.particleCount());

  computeLogValue(P, scratch_grad, scratch_lap);
}

void PsiPart::batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                                         const RefListWithHead<ParticleSystem>& particle_sets,
                                         const std::vector<bool>& rebuild_state) const
{
  assert(this == &component_ref_list.getHead());
  forEachWalker(component_ref_list, particle_sets, [&](int iw, PsiPart& wfc, const ParticleSystem& P) {
    if (rebuild_state[iw])
      wfc.rebuild_state(P);
  });
}

void PsiPart::batch_commitOrRevertMove(const RefListWithHead<PsiPart>& component_ref_list,
                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                 int iat,
                                                 const std::vector<bool>& accepted_flags,
                                                 bool allow_delayed_update) const
{
  assert(this == &component_ref_list.getHead());
  forEachWalker(component_ref_list, particle_sets, [&](int iw, PsiPart& wfc, ParticleSystem& P) {
    applyMoveDecision(wfc, P, iat, accepted_flags[iw], allow_delayed_update);
  });
}

void PsiPart::batch_finishUpdates(const RefListWithHead<PsiPart>& component_ref_list) const
{
  assert(this == &component_ref_list.getHead());
  std::for_each(component_ref_list.begin(), component_ref_list.end(), [](PsiPart& wfc) { wfc.finishUpdates(); });
}

void PsiPart::computeHessian(ParticleSystem& P, SecondDerivVector& hessian_out)
{
  throw std::runtime_error("PsiPart::computeHessian is not implemented by " + classIdentifier());
}

void PsiPart::syncVariableIndices(const TunableParamSet& active)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::syncVariableIndices "
                           "must be overloaded when the WFC is optimizable.");
}

void PsiPart::collectOptimizerDerivsWF(ParticleSystem& P,
                                                  const TunableParamSet& active,
                                                  Vector<ValueType>& logpsi_param_derivs)
{
  throw std::runtime_error("PsiPart::collectOptimizerDerivsWF is not implemented by " + classIdentifier());
}

PsiPart::ValueType PsiPart::evalStrainLogDeriv(const ParticleSystem& P,
                                                                       const int mu,
                                                                       const int nu,
                                                                       ParticleSystem::ParticleDerivVec& G,
                                                                       ParticleSystem::ParticleSecondDeriv& L)
{
  throw std::logic_error("Bug!! " + classIdentifier() +
                         "::evalStrainLogDeriv "
                         "must be overloaded to use the strain estimator.");
}

void PsiPart::computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                                        const TunableParamSet& optimizable_params,
                                                        const std::vector<ValueType>& weight_values,
                                                        const std::vector<ValueType>& coeff_ratio_vals,
                                                        Vector<ValueType>& param_deriv_local_op)
{
  throw std::runtime_error("PsiPart::computeWeightedDerivRatios is not implemented by " +
                           classIdentifier());
}

void PsiPart::computeWeightedSpinorDerivRatios(
    const ProbeParticleSet& VP,
    const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
    const TunableParamSet& optimizable_params,
    const std::vector<ValueType>& weight_values,
    const std::vector<ValueType>& coeff_ratio_vals,
    Vector<ValueType>& param_deriv_local_op)
{
  computeWeightedDerivRatios(VP, optimizable_params, weight_values, coeff_ratio_vals, param_deriv_local_op);
}

PsiPart::WorkFloatType PsiPart::KineticEnergyCorrection() { return 0; }

}
