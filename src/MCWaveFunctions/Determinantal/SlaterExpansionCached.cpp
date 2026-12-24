

#include "SlaterExpansionCached.h"
#include "MCWaveFunctions/Determinantal/MultiDetExpansion.h"
#include "CPU/PosArrayOps.h"
#include "Backends/OmpDevice/offloadReductionComplex.hpp"
#include <cstdint>

using uint32_t = std::uint32_t;

namespace simlib
{
struct SlaterExpansionCached::SlaterExpansionCachedBatchResource : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override
  { return std::make_unique<SlaterExpansionCachedBatchResource>(*this); }
  SlaterExpansionCachedBatchResource() : ReusableObject("SlaterExpansionCached") {}
  SlaterExpansionCachedBatchResource(const SlaterExpansionCachedBatchResource&)
      : SlaterExpansionCachedBatchResource()
  {}

  Table2D<ValueType, AlignedMappedAllocator<ValueType>> batch_grads;
  DeviceVector<const ValueType*> Coeff_cross_ptr_list;
  DeviceVector<const ValueType*> block_value_ptr_list;
};

SlaterExpansionCached::SlaterExpansionCached(ParticleSystem& targetParticle,
                                                     std::vector<std::unique_ptr<MultiDetExpansion>>&& spin_blocks,
                                                     bool use_caching)
    : SlaterExpansionBase("CI"),
      SingleRatioTimer(allocGlobalTimer(classIdentifier() + "::ratio")),
      device_timer(allocGlobalTimer(classIdentifier() + "::offload")),
      GradTimer(allocGlobalTimer(classIdentifier() + "::computeGradient")),
      MoveGradTimer(allocGlobalTimer(classIdentifier() + "::ratioAndGrad")),
      GroupSetupTimer(allocGlobalTimer(classIdentifier() + "::setupGroup")),
      MatUpdateTimer(allocGlobalTimer(classIdentifier() + "::packToBuffer")),
      AcceptRejectTimer(allocGlobalTimer(classIdentifier() + "::Accept_Reject")),
      FullEvaluationTimer(allocGlobalTimer(classIdentifier() + "::tally_walker_energies")),
      use_caching_(use_caching)
{
  SpinBlocks = std::move(spin_blocks);
  Coeff_cross.resize(SpinBlocks.size());
  int NP = targetParticle.particleCount();
  myG.resize(NP);
  myL.resize(NP);
  myGradTmp.resize(NP);
  myLaplTmp.resize(NP);

  RangeEnd.resize(targetParticle.species_total());
  for (int i = 0; i < RangeEnd.size(); ++i)
    RangeEnd[i] = targetParticle.last(i) - 1;
}

void SlaterExpansionCached::initialize(std::unique_ptr<std::vector<std::vector<size_t>>> Coeff_config_map_in,
                                           std::unique_ptr<std::vector<ValueType>> Coeff_in,
                                           std::unique_ptr<TunableParamSet> coeff_vars_in,
                                           std::unique_ptr<ConfigData> config_data_in,
                                           bool opt_enabled,
                                           bool Coeff_optimizable)
{
  initializeCoeffs(std::move(Coeff_config_map_in), std::move(Coeff_in), std::move(coeff_vars_in), std::move(config_data_in), Coeff_optimizable);
}

SlaterExpansionCached::~SlaterExpansionCached() = default;

std::unique_ptr<PsiPart> SlaterExpansionCached::makeReplica(ParticleSystem& tqp) const
{
  std::vector<std::unique_ptr<MultiDetExpansion>> blocks_clone;
  for (auto& det : SpinBlocks)
    blocks_clone.emplace_back(std::make_unique<MultiDetExpansion>(*det));

  auto clone = std::make_unique<SlaterExpansionCached>(tqp, std::move(blocks_clone), use_caching_);
  clone->duplicateCoeffStateFrom(*this);
  return clone;
}

void SlaterExpansionCached::setupGroup(ParticleSystem& P, int ig)
{
  if (!use_caching_)
    return;
  precomputeCoeffCross(P, ig);
}

void SlaterExpansionCached::batch_setupGroup(const RefListWithHead<PsiPart>& component_ref_list,
                                                const RefListWithHead<ParticleSystem>& particle_sets,
                                                int ig) const
{
  if (!use_caching_)
    return;

  auto& det_head = component_ref_list.getDowncastHead<SlaterExpansionCached>();
  const size_t nw  = component_ref_list.size();
  assert(this == &det_head);

  auto& Coeff_cross_ptr_list = det_head.batch_scratch_handle_.fetchResource().Coeff_cross_ptr_list;
  Coeff_cross_ptr_list.resize(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    auto& det = component_ref_list.getDowncastElement<SlaterExpansionCached>(iw);
    det.setupGroup(particle_sets[iw], ig);
    Coeff_cross_ptr_list[iw] = det.Coeff_cross[ig].offload_pointer();
  }
  Coeff_cross_ptr_list.syncToDevice();
}

void SlaterExpansionCached::registerResources(WorkspacePool& resource_bundle) const
{
  resource_bundle.registerWorkspace(std::make_unique<SlaterExpansionCachedBatchResource>());
  for (auto& det : SpinBlocks)
    det->registerResources(resource_bundle);
}

void SlaterExpansionCached::borrowResource(WorkspacePool& resource_bundle,
                                                const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& wfc_head          = component_ref_list.getDowncastHead<SlaterExpansionCached>();
  wfc_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<SlaterExpansionCachedBatchResource>();
  for (int excit_det_idx = 0; excit_det_idx < SpinBlocks.size(); excit_det_idx++)
  {
    const auto spin_block_list(extract_spin_block_refs(component_ref_list, excit_det_idx));
    SpinBlocks[excit_det_idx]->borrowResource(resource_bundle, spin_block_list);
  }
}

void SlaterExpansionCached::returnResource(WorkspacePool& resource_bundle,
                                                const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& wfc_head = component_ref_list.getDowncastHead<SlaterExpansionCached>();
  resource_bundle.returnWorkspace(wfc_head.batch_scratch_handle_);
  for (int excit_det_idx = 0; excit_det_idx < SpinBlocks.size(); excit_det_idx++)
  {
    const auto spin_block_list(extract_spin_block_refs(component_ref_list, excit_det_idx));
    SpinBlocks[excit_det_idx]->returnResource(resource_bundle, spin_block_list);
  }
}

void SlaterExpansionCached::registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const
{
  for (int i = 0; i < SpinBlocks.size(); ++i)
  {
    SpinBlocks[i]->registerTrialWFFastDerivWrapper(P, twf);
  }
  twf.attachSlaterExpansion(P, this);
}

void SlaterExpansionCached::declareWalkerFields(ParticleSystem& P, StateBufferType& buf)
{
  for (size_t id = 0; id < SpinBlocks.size(); id++)
    SpinBlocks[id]->declareWalkerFields(P, buf);

  buf.add(log_amplitude_);
  buf.add(expansion_ratio_);
}

PsiPart::LogPsiValue SlaterExpansionCached::packToBuffer(ParticleSystem& P,
                                                                        StateBufferType& buf,
                                                                        bool fullrecompute)
{
  ScopedWallTimer timer_scope_guard(MatUpdateTimer);

  for (size_t id = 0; id < SpinBlocks.size(); id++)
    SpinBlocks[id]->packToBuffer(P, buf, fullrecompute);

  log_amplitude_ = evaluate_vdl_impl(P, myG, myL);

  P.G += myG;
  for (int i = 0; i < P.L.size(); i++)
    P.L[i] += myL[i] - dot(myG[i], myG[i]);

  buf.put(log_amplitude_);
  buf.put(expansion_ratio_);

  return log_amplitude_;
}

void SlaterExpansionCached::readStateFromBuffer(ParticleSystem& P, StateBufferType& buf)
{
  for (size_t id = 0; id < SpinBlocks.size(); id++)
    SpinBlocks[id]->readStateFromBuffer(P, buf);

  buf.get(log_amplitude_);
  buf.get(expansion_ratio_);
}

void SlaterExpansionCached::gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs)
{
  optim_object_refs.push_back(*this);
  for (int i = 0; i < SpinBlocks.size(); i++)
    SpinBlocks[i]->gatherOptimizableRefs(optim_object_refs);
}

std::vector<TrialWFDerivEvaluator::DetExcitationView> SlaterExpansionCached::getSpinBlockViews() const
{
  std::vector<TrialWFDerivEvaluator::DetExcitationView> views;
  views.reserve(SpinBlocks.size());
  for (const auto& det : SpinBlocks)
    views.push_back(TrialWFDerivEvaluator::DetExcitationView::from(*det));
  return views;
}

PsiPart::LogPsiValue SlaterExpansionCached::evaluate_vdl_impl(const ParticleSystem& P,
                                                                             ParticleSystem::ParticleDerivVec& grad_tmp,
                                                                             ParticleSystem::ParticleSecondDeriv& lapl_tmp)
{
  const ValueType cnil(0);
  expansion_ratio_ = cnil;
  grad_tmp                 = cnil;
  lapl_tmp                 = cnil;

  for (size_t ig = 0; ig < SpinBlocks.size(); ig++)
    precomputeCoeffCross(P, ig);

  for (size_t i = 0; i < SpinBlocks[0]->getDetCount(); ++i)
    expansion_ratio_ += Coeff_cross[0][i] * SpinBlocks[0]->getRefRatios()[i];

  for (size_t id = 0; id < SpinBlocks.size(); id++)
    for (size_t i = 0; i < SpinBlocks[id]->getDetCount(); ++i)
      for (int k = 0, n = SpinBlocks[id]->getFirstElecIndex(); k < SpinBlocks[id]->getParticleCount(); k++, n++)
      {
        grad_tmp[n] += Coeff_cross[id][i] * SpinBlocks[id]->getGradRatios()(i, k);
        lapl_tmp[n] += Coeff_cross[id][i] * SpinBlocks[id]->getLaplRatios()(i, k);
      }

  ValueType inverse_vec = static_cast<ValueType>(WaveAmplitude(1.0) / expansion_ratio_);
  grad_tmp *= inverse_vec;
  lapl_tmp *= inverse_vec;
  LogPsiValue combined_log_amp = valueToLogPsi(expansion_ratio_);
  for (size_t id = 0; id < SpinBlocks.size(); id++)
    combined_log_amp += SpinBlocks[id]->getBaseLogPsi();
  return combined_log_amp;
}

PsiPart::LogPsiValue SlaterExpansionCached::computeLogValue(const ParticleSystem& P,
                                                                       ParticleSystem::ParticleDerivVec& G,
                                                                       ParticleSystem::ParticleSecondDeriv& L)
{
  ScopedWallTimer timer_scope_guard(FullEvaluationTimer);
  for (size_t id = 0; id < SpinBlocks.size(); id++)
  {
    if (P.usesSpinor())
      SpinBlocks[id]->refreshForWalkerMoveWithSpin(P);
    else
      SpinBlocks[id]->refreshForWalkerMove(P);
  }
  log_amplitude_ = evaluate_vdl_impl(P, myG, myL);

  G += myG;
  for (size_t i = 0; i < L.size(); i++)
    L[i] += myL[i] - dot(myG[i], myG[i]);

  return log_amplitude_;
}

PsiPart::WaveAmplitude SlaterExpansionCached::computeGradient_impl(ParticleSystem& P,
                                                                         int iat,
                                                                         bool proposal_pos,
                                                                         SpatialDeriv& grad_at)
{
  const int det_index = getBlockID(iat);

  if (proposal_pos)
    SpinBlocks[det_index]->computeDetsAndGradsForParticleMove(P, iat);
  else
    SpinBlocks[det_index]->computeGrads(P, iat);

  const auto& particle_gradient = (proposal_pos) ? SpinBlocks[det_index]->getNewGradRatios() : SpinBlocks[det_index]->getGradRatios();
  const DeviceVector<ValueType>& blockRatiosCur =
      (proposal_pos) ? SpinBlocks[det_index]->getNewBaseDetRatios() : SpinBlocks[det_index]->getRefRatios();
  const size_t det_first_index = SpinBlocks[det_index]->getFirstElecIndex();

  WaveAmplitude psi(0);
  FullTypes::SpatialDeriv grad_sum;
  for (size_t i = 0; i < SpinBlocks[det_index]->getDetCount(); i++)
  {
    psi += blockRatiosCur[i] * Coeff_cross[det_index][i];
    grad_sum += Coeff_cross[det_index][i] * particle_gradient(i, iat - det_first_index);
  }

  grad_at = grad_sum / psi;
  return psi;
}

PsiPart::WaveAmplitude SlaterExpansionCached::computeGradientWithSpin_impl(ParticleSystem& P,
                                                                                 int iat,
                                                                                 bool proposal_pos,
                                                                                 SpatialDeriv& grad_at,
                                                                                 ComplexNum& spin_grad_at)
{
  const int det_index = getBlockID(iat);

  if (proposal_pos)
    SpinBlocks[det_index]->computeDetsAndGradsForParticleMoveWithSpin(P, iat);
  else
    SpinBlocks[det_index]->computeGradsWithSpin(P, iat);

  const auto& particle_gradient = (proposal_pos) ? SpinBlocks[det_index]->getNewGradRatios() : SpinBlocks[det_index]->getGradRatios();
  const DeviceVector<ValueType>& blockRatiosCur =
      (proposal_pos) ? SpinBlocks[det_index]->getNewBaseDetRatios() : SpinBlocks[det_index]->getRefRatios();
  const Table2D<ValueType>& spin_gradient_out = (proposal_pos) ? SpinBlocks[det_index]->getNewSpinRatios() : SpinBlocks[det_index]->getSpinRatios();
  const size_t det_first_index               = SpinBlocks[det_index]->getFirstElecIndex();

  WaveAmplitude psi(0);
  for (size_t i = 0; i < SpinBlocks[det_index]->getDetCount(); i++)
  {
    psi += blockRatiosCur[i] * Coeff_cross[det_index][i];
    grad_at += Coeff_cross[det_index][i] * particle_gradient(i, iat - det_first_index);
    spin_grad_at += Coeff_cross[det_index][i] * spin_gradient_out(i, iat - det_first_index);
  }
  grad_at *= WaveAmplitude(1.0) / psi;
  spin_grad_at *= WaveAmplitude(1.0) / psi;
  return psi;
}

void SlaterExpansionCached::gatherBlockRatioPointers(const RefListWithHead<PsiPart>& component_ref_list,
                                                     int det_index,
                                                     bool proposal_pos,
                                                     DeviceVector<const ValueType*>& ratio_ptrs)
{
  const size_t nw = component_ref_list.size();
  ratio_ptrs.resize(nw);
  for (size_t iw = 0; iw < nw; iw++)
  {
    auto& det      = component_ref_list.getDowncastElement<SlaterExpansionCached>(iw);
    ratio_ptrs[iw] = (proposal_pos) ? det.SpinBlocks[det_index]->getNewBaseDetRatios().offload_pointer()
                                    : det.SpinBlocks[det_index]->getRefRatios().offload_pointer();
  }
}

template<typename TV, typename PSI>
static void contract_block_gradients(const int nw,
                                     const int nconfigs,
                                     const TV** block_value_ptr_list_ptr,
                                     const TV** Coeff_cross_ptr_list_ptr,
                                     const TV* batch_grads_ptr,
                                     const size_t batch_grads_size,
                                     PSI* orb_mat_list_ptr,
                                     TV* move_grad_list_ptr)
{
  #pragma omp target teams distribute map(from: orb_mat_list_ptr[:nw]) \
      map(from: move_grad_list_ptr[:3 * nw]) \
      map(always, to: block_value_ptr_list_ptr[:nw]) \
      map(to: batch_grads_ptr[:batch_grads_size])
  for (uint32_t iw = 0; iw < nw; iw++)
  {
    PSI psi_partial(0);
    PSI partial_grad_x(0);
    PSI partial_grad_y(0);
    PSI partial_grad_z(0);
    #pragma omp parallel for reduction(+:psi_partial, partial_grad_x, partial_grad_y, partial_grad_z)
    for (uint32_t i = 0; i < nconfigs; i++)
    {
      psi_partial += block_value_ptr_list_ptr[iw][i] * Coeff_cross_ptr_list_ptr[iw][i];
      partial_grad_x += Coeff_cross_ptr_list_ptr[iw][i] * batch_grads_ptr[(iw) * nconfigs + i];
      partial_grad_y += Coeff_cross_ptr_list_ptr[iw][i] * batch_grads_ptr[(nw + iw) * nconfigs + i];
      partial_grad_z += Coeff_cross_ptr_list_ptr[iw][i] * batch_grads_ptr[(2 * nw + iw) * nconfigs + i];
    }
    orb_mat_list_ptr[iw]            = psi_partial;
    move_grad_list_ptr[iw]          = partial_grad_x;
    move_grad_list_ptr[nw + iw]     = partial_grad_y;
    move_grad_list_ptr[2 * nw + iw] = partial_grad_z;
  }
}

void SlaterExpansionCached::batch_computeGradient_impl(const RefListWithHead<PsiPart>& COMPONENT_ptr_list,
                                                 const RefListWithHead<ParticleSystem>& particle_list,
                                                 int iat,
                                                 bool proposal_pos,
                                                 std::vector<WaveAmplitude>& trial_wf_list,
                                                 std::vector<SpatialDeriv>& grad_current)
{
  auto& det_head = COMPONENT_ptr_list.getDowncastHead<SlaterExpansionCached>();
  const int det_index = det_head.getBlockID(iat);
  const int nw     = COMPONENT_ptr_list.size();
  const int nconfigs  = det_head.SpinBlocks[det_index]->getDetCount();

  const auto spin_block_list(det_head.extract_spin_block_refs(COMPONENT_ptr_list, det_index));

  auto& batch_resource  = det_head.batch_scratch_handle_.fetchResource();
  auto& batch_grads = batch_resource.batch_grads;
  batch_grads.resize(3 * nw, nconfigs);
  if (proposal_pos)
    det_head.SpinBlocks[det_index]->batch_computeDetsAndGradsForParticleMove(spin_block_list, particle_list, iat, batch_grads);
  else
    det_head.SpinBlocks[det_index]->batch_computeGrads(spin_block_list, particle_list, iat, batch_grads);

  auto& block_value_ptr_list = batch_resource.block_value_ptr_list;
  gatherBlockRatioPointers(COMPONENT_ptr_list, det_index, proposal_pos, block_value_ptr_list);

  std::vector<ValueType> move_grad_list(nw * 3, 0);
  {
    ScopedWallTimer timer_scope_guard(det_head.device_timer);
    contract_block_gradients<ValueType, WaveAmplitude>(nw, nconfigs, block_value_ptr_list.data(),
                                                       batch_resource.Coeff_cross_ptr_list.data(), batch_grads.data(),
                                                       batch_grads.size(), trial_wf_list.data(), move_grad_list.data());
  }

  std::vector<ValueType> psi_reciprocals(nw);
  for (size_t iw = 0; iw < nw; iw++)
    psi_reciprocals[iw] = static_cast<ValueType>(WaveAmplitude(1.0) / trial_wf_list[iw]);

  for (int axis = 0; axis < 3; axis++)
  {
    const ValueType* component_grads = move_grad_list.data() + axis * nw;
    for (size_t iw = 0; iw < nw; iw++)
      grad_current[iw][axis] = component_grads[iw] * psi_reciprocals[iw];
  }
}

PsiPart::WaveAmplitude SlaterExpansionCached::computeGradient_impl_nocache(ParticleSystem& P,
                                                                                       int iat,
                                                                                       bool proposal_pos,
                                                                                       SpatialDeriv& grad_at)
{
  const int det_index = getBlockID(iat);

  if (proposal_pos)
    SpinBlocks[det_index]->computeDetsAndGradsForParticleMove(P, iat);
  else
    SpinBlocks[det_index]->computeGrads(P, iat);

  const auto& particle_gradient              = (proposal_pos) ? SpinBlocks[det_index]->getNewGradRatios() : SpinBlocks[det_index]->getGradRatios();
  const auto& blockRatiosCur         = (proposal_pos) ? SpinBlocks[det_index]->getNewBaseDetRatios() : SpinBlocks[det_index]->getRefRatios();
  const size_t* restrict refDet    = (*coef_to_node)[det_index].data();
  const ValueType* restrict coeff_data_ptr = C->data();
  const size_t nc                = C->size();
  const size_t det_first_index           = SpinBlocks[det_index]->getFirstElecIndex();
  WaveAmplitude psi(0);
  for (size_t i = 0; i < nc; ++i)
  {
    const size_t d0 = refDet[i];
    ValueType t     = coeff_data_ptr[i];
    for (size_t id = 0; id < SpinBlocks.size(); id++)
      if (id != det_index)
        t *= SpinBlocks[id]->getRefRatios()[(*coef_to_node)[id][i]];
    psi += t * blockRatiosCur[d0];
    grad_at += t * particle_gradient(d0, iat - det_first_index);
  }
  grad_at *= WaveAmplitude(1.0) / psi;
  return psi;
}

PsiPart::WaveAmplitude SlaterExpansionCached::computeGradientWithSpin_impl_nocache(ParticleSystem& P,
                                                                                               int iat,
                                                                                               bool proposal_pos,
                                                                                               SpatialDeriv& grad_at,
                                                                                               ComplexNum& spin_grad_at)
{
  const int det_index = getBlockID(iat);

  if (proposal_pos)
    SpinBlocks[det_index]->computeDetsAndGradsForParticleMoveWithSpin(P, iat);
  else
    SpinBlocks[det_index]->computeGradsWithSpin(P, iat);

  const auto& particle_gradient              = (proposal_pos) ? SpinBlocks[det_index]->getNewGradRatios() : SpinBlocks[det_index]->getGradRatios();
  const auto& blockRatiosCur         = (proposal_pos) ? SpinBlocks[det_index]->getNewBaseDetRatios() : SpinBlocks[det_index]->getRefRatios();
  const auto& spin_gradient_out          = (proposal_pos) ? SpinBlocks[det_index]->getNewSpinRatios() : SpinBlocks[det_index]->getSpinRatios();
  const size_t* restrict refDet    = (*coef_to_node)[det_index].data();
  const ValueType* restrict coeff_data_ptr = C->data();
  const size_t nc                = C->size();
  const size_t det_first_index           = SpinBlocks[det_index]->getFirstElecIndex();
  WaveAmplitude psi(0);
  for (size_t i = 0; i < nc; ++i)
  {
    const size_t d0 = refDet[i];
    ValueType t     = coeff_data_ptr[i];
    for (size_t id = 0; id < SpinBlocks.size(); id++)
      if (id != det_index)
        t *= SpinBlocks[id]->getRefRatios()[(*coef_to_node)[id][i]];
    psi += t * blockRatiosCur[d0];
    grad_at += t * particle_gradient(d0, iat - det_first_index);
    spin_grad_at += t * spin_gradient_out(d0, iat - det_first_index);
  }
  grad_at *= WaveAmplitude(1.0) / psi;
  spin_grad_at *= WaveAmplitude(1.0) / psi;
  return psi;
}

PsiPart::SpatialDeriv SlaterExpansionCached::computeGradient(ParticleSystem& P, int iat)
{
  ScopedWallTimer timer_scope_guard(GradTimer);

  SpatialDeriv single_move_gradient;
  if (use_caching_)
    computeGradient_impl(P, iat, false, single_move_gradient);
  else
    computeGradient_impl_nocache(P, iat, false, single_move_gradient);

  return single_move_gradient;
}

PsiPart::SpatialDeriv SlaterExpansionCached::computeGradientWithSpin(ParticleSystem& P,
                                                                            int iat,
                                                                            ComplexNum& spin_derivative)
{
  ScopedWallTimer timer_scope_guard(GradTimer);

  SpatialDeriv single_move_gradient;
  ComplexNum spin_derivative_iat;
  if (use_caching_)
    computeGradientWithSpin_impl(P, iat, false, single_move_gradient, spin_derivative_iat);
  else
    computeGradientWithSpin_impl_nocache(P, iat, false, single_move_gradient, spin_derivative_iat);

  spin_derivative += spin_derivative_iat;

  return single_move_gradient;
}

void SlaterExpansionCached::batch_computeGradient(const RefListWithHead<PsiPart>& COMPONENT_ptr_list,
                                            const RefListWithHead<ParticleSystem>& particle_list,
                                            int iat,
                                            std::vector<SpatialDeriv>& grad_current) const
{
  if (!use_caching_)
  {
    PsiPart::batch_computeGradient(COMPONENT_ptr_list, particle_list, iat, grad_current);
    return;
  }

  auto& det_head = COMPONENT_ptr_list.getDowncastHead<SlaterExpansionCached>();
  ScopedWallTimer timer_scope_guard(det_head.GradTimer);

  const int nw = COMPONENT_ptr_list.size();

  std::vector<WaveAmplitude> trial_wf_list(nw, 0);
  batch_computeGradient_impl(COMPONENT_ptr_list, particle_list, iat, false, trial_wf_list, grad_current);
}

PsiPart::WaveAmplitude SlaterExpansionCached::ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient)
{
  ScopedWallTimer timer_scope_guard(MoveGradTimer);
  ScopeMode = SINGLE_MOVE_PARTIAL;

  SpatialDeriv unused_pad;
  if (use_caching_)
    new_expansion_ratio_ = computeGradient_impl(P, iat, true, unused_pad);
  else
    new_expansion_ratio_ = computeGradient_impl_nocache(P, iat, true, unused_pad);

  const int det_index = getBlockID(iat);
  moveRatio         = SpinBlocks[det_index]->getCurrentRatio();
  if (moveRatio != WaveAmplitude(0))
    moveRatio *= new_expansion_ratio_ / expansion_ratio_;
  single_move_gradient += unused_pad;
  return moveRatio;
}

PsiPart::WaveAmplitude SlaterExpansionCached::ratioAndGradWithSpin(ParticleSystem& P,
                                                                             int iat,
                                                                             SpatialDeriv& single_move_gradient,
                                                                             ComplexNum& spin_derivative_iat)
{
  ScopedWallTimer timer_scope_guard(MoveGradTimer);
  ScopeMode = SINGLE_MOVE_PARTIAL;

  SpatialDeriv unused_pad;
  ComplexNum spin_placeholder;
  if (use_caching_)
    new_expansion_ratio_ = computeGradientWithSpin_impl(P, iat, true, unused_pad, spin_placeholder);
  else
    new_expansion_ratio_ = computeGradientWithSpin_impl_nocache(P, iat, true, unused_pad, spin_placeholder);

  const int det_index = getBlockID(iat);
  moveRatio         = SpinBlocks[det_index]->getCurrentRatio();
  if (moveRatio != WaveAmplitude(0))
    moveRatio *= new_expansion_ratio_ / expansion_ratio_;
  single_move_gradient += unused_pad;
  spin_derivative_iat += spin_placeholder;
  return moveRatio;
}

void SlaterExpansionCached::batch_ratioAndGrad(const RefListWithHead<PsiPart>& COMPONENT_ptr_list,
                                             const RefListWithHead<ParticleSystem>& particle_list,
                                             int iat,
                                             std::vector<PsiPart::WaveAmplitude>& ratio_values,
                                             std::vector<SpatialDeriv>& proposed_gradients) const
{
  if (!use_caching_)
  {
    PsiPart::batch_ratioAndGrad(COMPONENT_ptr_list, particle_list, iat, ratio_values, proposed_gradients);
    return;
  }

  auto& det_head = COMPONENT_ptr_list.getDowncastHead<SlaterExpansionCached>();
  const int nw     = COMPONENT_ptr_list.size();

  ScopedWallTimer timer_scope_guard(det_head.MoveGradTimer);
  std::vector<WaveAmplitude> trial_wf_list(nw, 0);
  std::vector<SpatialDeriv> unused_pad;
  unused_pad.resize(nw);

  batch_computeGradient_impl(COMPONENT_ptr_list, particle_list, iat, true, trial_wf_list, unused_pad);
  for (size_t iw = 0; iw < nw; iw++)
    proposed_gradients[iw] += unused_pad[iw];

  const int det_index = getBlockID(iat);
  for (size_t iw = 0; iw < nw; iw++)
    ratio_values[iw] =
        COMPONENT_ptr_list.getDowncastElement<SlaterExpansionCached>(iw).updateMoveRatio(det_index, trial_wf_list[iw]);
}

PsiPart::WaveAmplitude SlaterExpansionCached::updateMoveRatio(int det_index, const WaveAmplitude& psi_new)
{
  new_expansion_ratio_ = psi_new;
  moveRatio            = SpinBlocks[det_index]->getCurrentRatio();
  if (moveRatio != WaveAmplitude(0))
    moveRatio *= psi_new / expansion_ratio_;
  return moveRatio;
}

PsiPart::WaveAmplitude SlaterExpansionCached::computeRatio_NewExpansion_to_NewRefBlock(int det_index) const
{
  const auto& blockRatiosCur = SpinBlocks[det_index]->getNewBaseDetRatios();

  WaveAmplitude psi = 0;
  if (use_caching_)
  {
    for (size_t i = 0; i < SpinBlocks[det_index]->getDetCount(); i++)
      psi += blockRatiosCur[i] * Coeff_cross[det_index][i];
  }
  else
  {
    const size_t* restrict refDet    = (*coef_to_node)[det_index].data();
    const ValueType* restrict coeff_data_ptr = C->data();
    const size_t nc                = C->size();

    for (size_t i = 0; i < nc; ++i)
    {
      ValueType t = coeff_data_ptr[i];
      for (size_t id = 0; id < SpinBlocks.size(); id++)
        if (id != det_index)
          t *= SpinBlocks[id]->getRefRatios()[(*coef_to_node)[id][i]];
      t *= blockRatiosCur[refDet[i]];
      psi += t;
    }
  }
  return psi;
}

PsiPart::WaveAmplitude SlaterExpansionCached::ratio(ParticleSystem& P, int iat)
{
  ScopedWallTimer timer_scope_guard(SingleRatioTimer);
  ScopeMode = SINGLE_MOVE_RATIO;

  const int det_index = getBlockID(iat);
  SpinBlocks[det_index]->computeDetsForParticleMove(P, iat);

  new_expansion_ratio_ = computeRatio_NewExpansion_to_NewRefBlock(det_index);
  moveRatio                      = SpinBlocks[det_index]->getCurrentRatio();
  if (moveRatio != WaveAmplitude(0))
    moveRatio *= new_expansion_ratio_ / expansion_ratio_;
  return moveRatio;
}

template<typename TV, typename PSI>
static void contract_block_coefficients(const int nw,
                                        const int nconfigs,
                                        const TV** block_value_ptr_list_ptr,
                                        const TV** Coeff_cross_ptr_list_ptr,
                                        PSI* orb_mat_list_ptr)
{
  #pragma omp target teams distribute map(always,from: orb_mat_list_ptr[:nw]) \
      map(always, to: block_value_ptr_list_ptr[:nw])
  for (uint32_t iw = 0; iw < nw; iw++)
  {
    PSI psi_partial(0);
    #pragma omp parallel for reduction(+ : psi_partial)
    for (uint32_t i = 0; i < nconfigs; i++)
      psi_partial += block_value_ptr_list_ptr[iw][i] * Coeff_cross_ptr_list_ptr[iw][i];
    orb_mat_list_ptr[iw] = psi_partial;
  }
}

void SlaterExpansionCached::batch_calcRatio(const RefListWithHead<PsiPart>& COMPONENT_ptr_list,
                                             const RefListWithHead<ParticleSystem>& particle_list,
                                             int iat,
                                             std::vector<WaveAmplitude>& ratio_values) const
{
  if (!use_caching_)
  {
    PsiPart::batch_calcRatio(COMPONENT_ptr_list, particle_list, iat, ratio_values);
    return;
  }


  auto& det_head = COMPONENT_ptr_list.getDowncastHead<SlaterExpansionCached>();
  ScopedWallTimer timer_scope_guard(det_head.SingleRatioTimer);

  const int det_index = getBlockID(iat);
  const int nw     = COMPONENT_ptr_list.size();
  auto& head_block    = *det_head.SpinBlocks[det_index];
  const int nconfigs  = head_block.getDetCount();

  const auto spin_block_list(extract_spin_block_refs(COMPONENT_ptr_list, det_index));

  head_block.batch_computeDetsForParticleMove(spin_block_list, particle_list, iat);

  auto& batch_resource             = det_head.batch_scratch_handle_.fetchResource();
  auto& block_value_ptr_list = batch_resource.block_value_ptr_list;
  gatherBlockRatioPointers(COMPONENT_ptr_list, det_index, true, block_value_ptr_list);

  std::vector<WaveAmplitude> trial_wf_list(nw, 0);
  {
    ScopedWallTimer timer_scope_guard(det_head.device_timer);
    contract_block_coefficients(nw, nconfigs, block_value_ptr_list.data(), batch_resource.Coeff_cross_ptr_list.data(),
                                trial_wf_list.data());
  }

  for (size_t iw = 0; iw < nw; iw++)
  {
    auto& det                = COMPONENT_ptr_list.getDowncastElement<SlaterExpansionCached>(iw);
    det.ScopeMode    = SINGLE_MOVE_RATIO;
    ratio_values[iw] = det.updateMoveRatio(det_index, trial_wf_list[iw]);
  }
}

void SlaterExpansionCached::computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values)
{
  ScopedWallTimer timer_scope_guard(SingleRatioTimer);

  const int det_index = getBlockID(VP.refParticleIndex);

  for (size_t iat = 0; iat < VP.particleCount(); ++iat)
  {
    SpinBlocks[det_index]->computeDetsForParticleMove(VP, iat, VP.refParticleIndex);
    const DeviceVector<ValueType>& blockRatiosCur = SpinBlocks[det_index]->getNewBaseDetRatios();

    WaveAmplitude newExpansionRatio = computeRatio_NewExpansion_to_NewRefBlock(det_index);
    ratio_values[iat]     = SpinBlocks[det_index]->getCurrentRatio();
    if (ratio_values[iat] != ValueType(0))
      ratio_values[iat] *= newExpansionRatio / expansion_ratio_;
  }
}

void SlaterExpansionCached::computeSpinorRatios(const ProbeParticleSet& VP,
                                                     const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                                     std::vector<ValueType>& ratio_values)
{
  throw std::runtime_error("SlaterExpansionCached::computeSpinorRatios not implemented. To use SOECPs with MSD "
                           "wave functions, please set spin_scheme=\"simpson\" in the MCSIM input file.");
}

void SlaterExpansionCached::calcIndividualBlockRatios(Vector<ValueType>& ratio_values)
{
  ValueType inverse_vec = static_cast<ValueType>(WaveAmplitude(1.0) / expansion_ratio_);

  assert(!config_data_);
  ratio_values.resize(C->size());
  for (size_t i = 0; i < C->size(); i++)
  {
    ValueType coeff_ratio = inverse_vec;
    for (size_t id = 0; id < SpinBlocks.size(); id++)
      coeff_ratio *= SpinBlocks[id]->getRefRatios()[(*coef_to_node)[id][i]];
    ratio_values[i] = coeff_ratio;
  }
}

void SlaterExpansionCached::acceptProposedExpansion()
{
  expansion_ratio_ = new_expansion_ratio_;
  log_amplitude_ += valueToLogPsi(moveRatio);
}

void SlaterExpansionCached::commitMove(ParticleSystem& P, int iat, bool allow_delayed_update)
{
  ScopedWallTimer timer_scope_guard(AcceptRejectTimer);
  acceptProposedExpansion();
  moveRatio = 1.0;

  SpinBlocks[getBlockID(iat)]->commitMove(P, iat, allow_delayed_update);
}

void SlaterExpansionCached::revertMove(int iat)
{
  ScopedWallTimer timer_scope_guard(AcceptRejectTimer);
  SpinBlocks[getBlockID(iat)]->revertMove(iat);
  moveRatio = 1.0;
}

void SlaterExpansionCached::batch_commitOrRevertMove(const RefListWithHead<PsiPart>& component_ref_list,
                                                     const RefListWithHead<ParticleSystem>& particle_sets,
                                                     int iat,
                                                     const std::vector<bool>& accepted_flags,
                                                     bool allow_delayed_update) const
{
  ScopedWallTimer timer_scope_guard(AcceptRejectTimer);
  for (size_t iw = 0; iw < accepted_flags.size(); iw++)
    if (accepted_flags[iw])
      component_ref_list.getDowncastElement<SlaterExpansionCached>(iw).acceptProposedExpansion();
  for (size_t iw = 0; iw < accepted_flags.size(); iw++)
    component_ref_list.getDowncastElement<SlaterExpansionCached>(iw).moveRatio = 1.0;
  const auto det_index = getBlockID(iat);
  const auto spin_block_list(extract_spin_block_refs(component_ref_list, det_index));
  SpinBlocks[det_index]->batch_commitOrRevertMove(spin_block_list, particle_sets, iat, accepted_flags);
}

void SlaterExpansionCached::syncVariableIndices(const TunableParamSet& active)
{
  syncCoeffIndices(active);

  for (size_t id = 0; id < SpinBlocks.size(); id++)
    if (SpinBlocks[id]->hasOptimizableOrbitals())
      SpinBlocks[id]->syncVariableIndices(active);
}

void SlaterExpansionCached::collectOptimizerDerivs(ParticleSystem& P,
                                                    const TunableParamSet& optimizable_params,
                                                    Vector<ValueType>& logpsi_param_derivs,
                                                    Vector<ValueType>& param_deriv_local_op)
{
  collectOptimizerDerivsWF(P, optimizable_params, logpsi_param_derivs);
  if (hasActiveCoeffVars())
  {
    {
      ValueType inverse_vec = static_cast<ValueType>(WaveAmplitude(1.0) / expansion_ratio_);
      lapl_block_sums.resize(SpinBlocks.size());
      for (size_t id = 0; id < SpinBlocks.size(); id++)
      {
        lapl_block_sums[id].resize(SpinBlocks[id]->getDetCount());
        for (size_t i = 0; i < lapl_block_sums[id].size(); i++)
        {
          lapl_block_sums[id][i] = 0.0;
          for (size_t k = 0; k < SpinBlocks[id]->getParticleCount(); k++)
            lapl_block_sums[id][i] += SpinBlocks[id]->getLaplRatios()[i][k];
        }
      }

      ValueType lapl_total = 0.0;
      myGradTmp           = 0.0;
      for (size_t id = 0; id < SpinBlocks.size(); id++)
        for (size_t i = 0; i < SpinBlocks[id]->getDetCount(); i++)
        {
          ValueType tmp = Coeff_cross[id][i] * inverse_vec;
          lapl_total += tmp * lapl_block_sums[id][i];
          for (size_t k = 0, j = SpinBlocks[id]->getFirstElecIndex(); k < SpinBlocks[id]->getParticleCount(); k++, j++)
            myGradTmp[j] += tmp * SpinBlocks[id]->getGradRatios()(i, k);
        }

      ValueType gg = 0.0;
      for (size_t i = 0; i < P.particleCount(); i++)
        gg += dot(myGradTmp[i], myGradTmp[i]) - dot(P.G[i], myGradTmp[i]);

      if (config_data_)
      {
        const int num = config_data_->config_coeffs.size() - 1;
        int cnt       = 0;
        cnt += config_data_->terms_per_config[0];
        int ip(1);
        for (int i = 0; i < num; i++, ip++)
        {
          int kk = myParams->mirror_sign(i);
          if (kk < 0)
          {
            cnt += config_data_->terms_per_config[ip];
            continue;
          }
          ValueType q0 = 0.0;
          std::vector<ValueType> v(SpinBlocks.size());
          const WorkFloatType* restrict Config_weight_p = config_data_->term_weights.data();
          for (int k = 0; k < config_data_->terms_per_config[ip]; k++)
          {
            for (size_t id = 0; id < SpinBlocks.size(); id++)
            {
              const auto& block_grads = SpinBlocks[id]->getGradRatios();
              size_t block_config_idx           = (*coef_to_node)[id][cnt];
              ValueType tmp          = Config_weight_p[cnt] * inverse_vec;
              for (size_t other_block = 0; other_block < SpinBlocks.size(); other_block++)
              {
                if (id == other_block)
                  continue;
                const DeviceVector<ValueType>& blockRatios_otherspin = SpinBlocks[other_block]->getRefRatios();
                size_t other_config_idx                                   = (*coef_to_node)[other_block][cnt];
                tmp *= blockRatios_otherspin[other_config_idx];
              }
              q0 += tmp * lapl_block_sums[id][block_config_idx];
              for (size_t l = 0, j = SpinBlocks[id]->getFirstElecIndex(); l < SpinBlocks[id]->getParticleCount(); l++, j++)
                v[id] += tmp *
                    static_cast<ValueType>(dot(P.G[j], block_grads(block_config_idx, l)) - dot(myGradTmp[j], block_grads(block_config_idx, l)));
            }
            cnt++;
          }
          ValueType deriv_hpsi = (WorkFloatType)-0.5 * (q0 - logpsi_param_derivs[kk] * lapl_total) - logpsi_param_derivs[kk] * gg;
          for (size_t id = 0; id < SpinBlocks.size(); id++)
            deriv_hpsi -= v[id];
          param_deriv_local_op[kk] = deriv_hpsi;
        }
      }
      else
      {
        for (size_t i = 1; i < C->size(); i++)
        {
          int kk = myParams->mirror_sign(i - 1);
          if (kk < 0)
            continue;

          ValueType q0 = 0.0;
          std::vector<ValueType> v(SpinBlocks.size());
          for (size_t id = 0; id < SpinBlocks.size(); id++)
          {
            const auto& block_grads = SpinBlocks[id]->getGradRatios();
            size_t block_config_idx           = (*coef_to_node)[id][i];
            ValueType tmp          = inverse_vec;
            for (size_t other_block = 0; other_block < SpinBlocks.size(); other_block++)
            {
              if (id == other_block)
                continue;
              size_t other_config_idx = (*coef_to_node)[other_block][i];
              tmp *= SpinBlocks[other_block]->getRefRatios()[other_config_idx];
            }
            q0 += tmp * lapl_block_sums[id][block_config_idx];
            for (size_t l = 0, j = SpinBlocks[id]->getFirstElecIndex(); l < SpinBlocks[id]->getParticleCount(); l++, j++)
              v[id] += tmp *
                  static_cast<ValueType>(dot(P.G[j], block_grads(block_config_idx, l)) - dot(myGradTmp[j], block_grads(block_config_idx, l)));
          }
          ValueType deriv_hpsi = (WorkFloatType)-0.5 * (q0 - logpsi_param_derivs[kk] * lapl_total) - logpsi_param_derivs[kk] * gg;
          for (size_t id = 0; id < SpinBlocks.size(); id++)
            deriv_hpsi -= v[id];
          param_deriv_local_op[kk] = deriv_hpsi;
        }
      }
    }
  }

  evaluateBlockDerivatives(P, optimizable_params, logpsi_param_derivs, param_deriv_local_op);
}

void SlaterExpansionCached::evaluateBlockDerivatives(ParticleSystem& P,
                                                                         const TunableParamSet& optimizable_params,
                                                                         Vector<ValueType>& logpsi_param_derivs,
                                                                         Vector<ValueType>& param_deriv_local_op)
{
  for (auto const& det : SpinBlocks)
    if (!det->hasOptimizableOrbitals())
      return;

  if (!(SpinBlocks.size() != 2)) {
    SpinBlocks[0]->collectOptimizerDerivs(P, optimizable_params, logpsi_param_derivs, param_deriv_local_op, *SpinBlocks[1],
                                 static_cast<ValueType>(expansion_ratio_), *C, (*coef_to_node)[0], (*coef_to_node)[1]);
    SpinBlocks[1]->collectOptimizerDerivs(P, optimizable_params, logpsi_param_derivs, param_deriv_local_op, *SpinBlocks[0],
                                 static_cast<ValueType>(expansion_ratio_), *C, (*coef_to_node)[1], (*coef_to_node)[0]);
  } else {
    throw std::runtime_error(
        "SlaterExpansionCached::collectOptimizerDerivs only compatible with two quantum particle types.");
  }

}

void SlaterExpansionCached::collectOptimizerDerivsWF(ParticleSystem& P,
                                                      const TunableParamSet& optimizable_params,
                                                      Vector<ValueType>& logpsi_param_derivs)
{
  if (hasActiveCoeffVars())
  {
    {
      Vector<ValueType> param_grad_local;
      evaluateParamDerivs(param_grad_local);

      const size_t record_width = config_data_ ? config_data_->config_coeffs.size() - 1 : C->size() - 1;
      assert(param_grad_local.size() == record_width);
      for (int i = 0; i < record_width; i++)
      {
        int kk = myParams->mirror_sign(i);
        if (kk < 0)
          continue;
        logpsi_param_derivs[kk] = param_grad_local[i];
      }
    }
  }

  evaluateBlockDerivativesWF(P, optimizable_params, logpsi_param_derivs);
}

void SlaterExpansionCached::evaluateParamDerivs(Vector<ValueType>& logpsi_param_derivs,
                                                       std::optional<unsigned> move_block_id) const
{
  const unsigned det_index  = move_block_id.value_or(0);
  const auto& blockRatiosCur = move_block_id ? SpinBlocks[det_index]->getNewBaseDetRatios() : SpinBlocks[det_index]->getRefRatios();
  const ValueType inverse_vec = static_cast<ValueType>(WaveAmplitude(1.0) / expansion_ratio_);

  if (config_data_)
  {
    logpsi_param_derivs.resize(config_data_->config_coeffs.size() - 1);
    int cnt = config_data_->terms_per_config[0];
    for (int i = 1; i < config_data_->config_coeffs.size(); i++)
    {
      ValueType coeff_ratio = 0.0;
      for (int k = 0; k < config_data_->terms_per_config[i]; k++)
      {
        ValueType t = config_data_->term_weights[cnt] * inverse_vec * blockRatiosCur[(*coef_to_node)[det_index][cnt]];
        for (size_t id = 0; id < SpinBlocks.size(); id++)
          if (id != det_index)
            t *= SpinBlocks[id]->getRefRatios()[(*coef_to_node)[id][cnt]];
        coeff_ratio += t;
        cnt++;
      }
      logpsi_param_derivs[i - 1] = coeff_ratio;
    }
  }
  else
  {
    logpsi_param_derivs.resize(C->size() - 1);
    for (size_t i = 1; i < C->size(); i++)
    {
      ValueType coeff_ratio = inverse_vec * blockRatiosCur[(*coef_to_node)[det_index][i]];
      for (size_t id = 0; id < SpinBlocks.size(); id++)
        if (id != det_index)
          coeff_ratio *= SpinBlocks[id]->getRefRatios()[(*coef_to_node)[id][i]];
      logpsi_param_derivs[i - 1] = coeff_ratio;
    }
  }
}

void SlaterExpansionCached::computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                                            const TunableParamSet& optimizable_params,
                                                            const std::vector<ValueType>& weight_values,
                                                            const std::vector<ValueType>& coeff_ratio_vals,
                                                            Vector<ValueType>& param_deriv_local_op)
{
  if (!hasActiveCoeffVars())
    return;

  const size_t nq = coeff_ratio_vals.size();
  assert(weight_values.size() == nq);
  assert(VP.particleCount() == nq);

  const unsigned det_index = getBlockID(VP.refParticleIndex);

  Vector<ValueType> param_grad_ref, vp_logderiv;
  evaluateParamDerivs(param_grad_ref);

  const size_t record_width = config_data_ ? config_data_->config_coeffs.size() - 1 : C->size() - 1;
  assert(param_grad_ref.size() == record_width);

  ValueType weighted_total(0);
  for (size_t iat = 0; iat < nq; ++iat)
    weighted_total += weight_values[iat] * coeff_ratio_vals[iat];

  for (int i = 0; i < record_width; i++)
  {
    int kk = myParams->mirror_sign(i);
    if (kk < 0)
      continue;
    param_deriv_local_op[kk] -= weighted_total * param_grad_ref[i];
  }

  for (size_t iat = 0; iat < nq; ++iat)
  {
    SpinBlocks[det_index]->computeDetsForParticleMove(VP, iat, VP.refParticleIndex);
    const ValueType weighted_ref = weight_values[iat] * static_cast<ValueType>(SpinBlocks[det_index]->getCurrentRatio());
    evaluateParamDerivs(vp_logderiv, det_index);
    assert(vp_logderiv.size() == record_width);

    for (int i = 0; i < record_width; i++)
    {
      int kk = myParams->mirror_sign(i);
      if (kk < 0)
        continue;
      param_deriv_local_op[kk] += weighted_ref * vp_logderiv[i];
    }
  }
}

void SlaterExpansionCached::evaluateBlockDerivativesWF(ParticleSystem& P,
                                                                           const TunableParamSet& optimizable_params,
                                                                           Vector<ValueType>& logpsi_param_derivs)
{
  for (auto const& det : SpinBlocks)
    if (!det->hasOptimizableOrbitals())
      return;

  if (!(SpinBlocks.size() != 2)) {
    SpinBlocks[0]->collectOptimizerDerivsWF(P, optimizable_params, logpsi_param_derivs, *SpinBlocks[1], expansion_ratio_, *C, (*coef_to_node)[0],
                                   (*coef_to_node)[1]);
    SpinBlocks[1]->collectOptimizerDerivsWF(P, optimizable_params, logpsi_param_derivs, *SpinBlocks[0], expansion_ratio_, *C, (*coef_to_node)[1],
                                   (*coef_to_node)[0]);
  } else {
    throw std::runtime_error(
        "SlaterExpansionCached::collectOptimizerDerivsWF only compatible with two quantum particle types.");
  }
}

void SlaterExpansionCached::defineOptParams()
{
  for (size_t id = 0; id < SpinBlocks.size(); id++)
    SpinBlocks[id]->defineOptParams((*coef_to_node)[id]);
}

void SlaterExpansionCached::precomputeCoeffCross(const ParticleSystem& P, int ig)
{

  ScopedWallTimer timer_scope_guard(GroupSetupTimer);
  Coeff_cross[ig].resize(SpinBlocks[ig]->getDetCount());
  std::fill(Coeff_cross[ig].begin(), Coeff_cross[ig].end(), ValueType(0));
  for (size_t i = 0; i < C->size(); i++)
  {
    WaveAmplitude matmul = (*C)[i];
    for (size_t id = 0; id < SpinBlocks.size(); id++)
      if (id != ig)
        matmul *= SpinBlocks[id]->getRefRatios()[(*coef_to_node)[id][i]];
    Coeff_cross[ig][(*coef_to_node)[ig][i]] += matmul;
  }
  Coeff_cross[ig].syncToDevice();
}
}
