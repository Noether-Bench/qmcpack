

#include "PairJastrow.h"
#include "SpatialSets/ProbeParticleSet.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "CPU/VECTORIZED/algorithm.hpp"
#include "WorkspacePool.h"
#include "CPU/PosArrayOps.h"

namespace simlib
{

namespace
{
template<typename FunctorPtr>
FunctorPtr first_assigned(const FunctorPtr* functor_row, const int count)
{
  const auto it = std::find_if(functor_row, functor_row + count, [](const auto* p) { return p != nullptr; });
  return it != functor_row + count ? *it : nullptr;
}
} // namespace

template<typename T>
struct PairJastrowMultiWalkerMem : public ReusableObject
{
  Vector<char, PageLockedMappedAllocator<char>> batch_update_buffer;
  Vector<char, PageLockedMappedAllocator<char>> batch_ratiograd_buffer;
  Vector<char, PageLockedMappedAllocator<char>> host_device_xfer;
  Vector<T, PageLockedMappedAllocator<T>> batch_output_values;
  Table2D<T, PageLockedMappedAllocator<T>> batch_vdl;
  Vector<T, PageLockedMappedAllocator<T>> batch_proposedU;
  Vector<T, PageLockedMappedAllocator<T>> batch_currentU;
  Vector<T, AlignedMappedAllocator<T>> batch_new_old_shifts;
  SeparationTable::DeviceVector batch_virtual_dists;
  SeparationTable::PinnedByteStaging batch_dist_staging;

  PairJastrowMultiWalkerMem() : ReusableObject("PairJastrowMultiWalkerMem") {}

  PairJastrowMultiWalkerMem(const PairJastrowMultiWalkerMem&) : PairJastrowMultiWalkerMem() {}

  std::unique_ptr<ReusableObject> makeReplica() const override { return std::make_unique<PairJastrowMultiWalkerMem>(*this); }
};

template<typename T>
void PairJastrow<T>::registerResources(WorkspacePool& resource_bundle) const
{ resource_bundle.registerWorkspace(std::make_unique<PairJastrowMultiWalkerMem<WorkFloatType>>()); }

template<typename T>
void PairJastrow<T>::borrowResource(WorkspacePool& resource_bundle,
                                         const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& wfc_head          = component_ref_list.getDowncastHead<PairJastrow<T>>();
  wfc_head.batch_mem_handle_ = resource_bundle.borrowWorkspace<PairJastrowMultiWalkerMem<WorkFloatType>>();
  const size_t nw           = component_ref_list.size();
  auto& batch_proposedU           = wfc_head.batch_mem_handle_.fetchResource().batch_proposedU;
  batch_proposedU.resize(N_aligned * (DIM + 2) * nw);
  for (size_t iw = 0; iw < nw; iw++)
  {
    auto& wfc = component_ref_list.getDowncastElement<PairJastrow<T>>(iw);

    Vector<scalarT, simd_default_allocator<scalarT>> perElecU_view(batch_proposedU.data() + iw * N_aligned, N);
    perElecU_view = wfc.Uat;
    wfc.Uat.free();
    wfc.Uat.attachExternal(batch_proposedU.data() + iw * N_aligned, N);

    SoaStorage<scalarT, DIM, simd_default_allocator<scalarT>> perElecDU_view(batch_proposedU.data() + nw * N_aligned +
                                                                         iw * N_aligned * DIM,
                                                                     N, N_aligned);
    perElecDU_view = wfc.perElecGrad;
    wfc.perElecGrad.free();
    wfc.perElecGrad.attachExternal(N, N_aligned, batch_proposedU.data() + nw * N_aligned + iw * N_aligned * DIM);

    Vector<scalarT, simd_default_allocator<scalarT>> perElecD2U_view(batch_proposedU.data() + nw * N_aligned * (DIM + 1) + iw * N_aligned, N);
    perElecD2U_view = wfc.lapU;
    wfc.lapU.free();
    wfc.lapU.attachExternal(batch_proposedU.data() + nw * N_aligned * (DIM + 1) + iw * N_aligned, N);
  }
  auto& batch_resource = wfc_head.batch_mem_handle_.fetchResource();
  batch_resource.batch_currentU.resize(N_aligned * 3 * nw);
  const size_t needed_dist_size = 2 * nw * N_aligned * (DIM + 1);
  if (batch_resource.batch_new_old_shifts.size() < needed_dist_size)
    batch_resource.batch_new_old_shifts.resize(needed_dist_size);
}

template<typename T>
void PairJastrow<T>::returnResource(WorkspacePool& resource_bundle,
                                         const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& wfc_head = component_ref_list.getDowncastHead<PairJastrow<T>>();
  const size_t nw  = component_ref_list.size();
  auto& batch_proposedU  = wfc_head.batch_mem_handle_.fetchResource().batch_proposedU;
  for (size_t iw = 0; iw < nw; iw++)
  {
    auto& wfc = component_ref_list.getDowncastElement<PairJastrow<T>>(iw);

    Vector<scalarT, simd_default_allocator<scalarT>> perElecU_view(batch_proposedU.data() + iw * N_aligned, N);
    wfc.Uat.free();
    wfc.Uat.resize(N);
    wfc.Uat = perElecU_view;

    SoaStorage<scalarT, DIM, simd_default_allocator<scalarT>> perElecDU_view(batch_proposedU.data() + nw * N_aligned +
                                                                         iw * N_aligned * DIM,
                                                                     N, N_aligned);
    wfc.perElecGrad.free();
    wfc.perElecGrad.resize(N);
    wfc.perElecGrad = perElecDU_view;

    Vector<scalarT, simd_default_allocator<scalarT>> perElecD2U_view(batch_proposedU.data() + nw * N_aligned * (DIM + 1) + iw * N_aligned, N);
    wfc.lapU.free();
    wfc.lapU.resize(N);
    wfc.lapU = perElecD2U_view;
  }
  resource_bundle.returnWorkspace(wfc_head.batch_mem_handle_);
}

template<typename T>
void PairJastrow<T>::computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values)
{
  for (int k = 0; k < ratio_values.size(); ++k)
    ratio_values[k] =
        std::exp(Uat[VP.refParticleIndex] - computeLogTerm(VP.getBasePS(), VP.refParticleIndex, VP.getCrossDistTable(dist_table_idx_).distanceRowAt(k)));
}

template<typename T>
void PairJastrow<T>::batch_computeRatios(const RefListWithHead<PsiPart>& component_ref_list,
                                           const RefListWithHead<const ProbeParticleSet>& vp_group,
                                           std::vector<std::vector<ValueType>>& ratio_values) const
{
  if (!offload_enabled_)
  {
    PsiPart::batch_computeRatios(component_ref_list, vp_group, ratio_values);
    return;
  }

  if (component_ref_list.size() == 0)
    return;
  auto& wfc_head        = component_ref_list.getDowncastHead<PairJastrow<T>>();
  auto& virtual_particle_head         = vp_group.getHead();
  const auto& batch_refIdx = virtual_particle_head.getBatchRefIdx();
  auto& batch_resource            = wfc_head.batch_mem_handle_.fetchResource();
  auto& batch_output_values           = batch_resource.batch_output_values;
  const int nw            = component_ref_list.size();

  const size_t vp_total = batch_refIdx.size();
  batch_output_values.resize(vp_total);

  const auto* radial_fn_row = groupFunctors(virtual_particle_head.getBasePS().getGroupIndex(vp_group[0].refParticleIndex));
  if (const auto* pair_functor = first_assigned(radial_fn_row, GroupCount))
  {
    const auto sep_tables     = ProbeParticleSet::gatherDistTableRefs(vp_group, wfc_head.dist_table_idx_);
    const auto pos_store_list = ProbeParticleSet::gatherCoordsRefs(vp_group);
    sep_tables.getHead().batch_evalSeparations(sep_tables, pos_store_list, batch_resource.batch_virtual_dists, batch_resource.batch_dist_staging);

    pair_functor->batch_evaluateV(GroupCount, radial_fn_row, wfc_head.N, source_species_ids.data(), vp_total, batch_refIdx.data(),
                        batch_resource.batch_virtual_dists.data(), N_aligned, batch_output_values.data(), batch_resource.host_device_xfer);
  }

  size_t ivp = 0;
  for (int iw = 0; iw < nw; ++iw)
  {
    const auto& walker_U   = component_ref_list.getDowncastElement<PairJastrow<T>>(iw).Uat;
    const size_t nvp       = vp_group[iw].particleCount();
    const auto* ref_index  = batch_refIdx.data() + ivp;
    const auto* vp_u_value = batch_output_values.data() + ivp;
    for (int k = 0; k < nvp; ++k)
      ratio_values[iw][k] = std::exp(walker_U[ref_index[k]] + vp_u_value[k]);
    ivp += nvp;
  }
  assert(ivp == vp_total);
}

template<typename T>
void PairJastrow<T>::gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs)
{
  for (auto& [key, radial_fn] : UniquePairFuncs)
    optim_object_refs.push_back(*radial_fn);
}

template<typename T>
void PairJastrow<T>::declareWalkerFields(ParticleSystem& P, StateBufferType& buf)
{
  if (Wf_buffer_nbytes == 0)
  {
    Wf_buffer_nbytes = buf.current();
    buf.add(Uat.begin(), Uat.end());
    buf.add(perElecGrad.data(), perElecGrad.end());
    buf.add(lapU.begin(), lapU.end());
    Wf_buffer_nbytes = buf.current() - Wf_buffer_nbytes;
    Uat.free();
    perElecGrad.free();
    lapU.free();
  }
  else
  {
    buf.forward(Wf_buffer_nbytes);
  }
}

template<typename T>
void PairJastrow<T>::readStateFromBuffer(ParticleSystem& P, StateBufferType& buf)
{
  Uat.attachExternal(buf.lendSlice<scalarT>(N), N);
  perElecGrad.attachExternal(N, N_aligned, buf.lendSlice<scalarT>(N_aligned * DIM));
  lapU.attachExternal(buf.lendSlice<scalarT>(N), N);
}

template<typename T>
typename PairJastrow<T>::LogPsiValue PairJastrow<T>::packToBuffer(ParticleSystem& P,
                                                                       StateBufferType& buf,
                                                                       bool fullrecompute)
{
  log_amplitude_ = computeGradLap(P.G, P.L);
  buf.forward(Wf_buffer_nbytes);
  return log_amplitude_;
}

template<typename T>
void PairJastrow<T>::syncVariableIndices(const TunableParamSet& active)
{
  myParams.clear();
  for (auto& [key, radial_fn] : UniquePairFuncs)
  {
    radial_fn->myParams.resolveSlot(active);
    if (radial_fn->myParams.optimizable_var_count())
      myParams.mergeFrom(radial_fn->myParams);
  }
  myParams.resolveSlot(active);

  if (myParams.size())
  {
    OutOfRangeValue.resize(F.size());

    int paramBase = -1;
    for (int i = 0; i < myParams.size(); i++)
    {
      paramBase = myParams.ActiveSlots[i];
      if (paramBase != -1)
        break;
    }

    for (int i = 0; i < F.size(); ++i)
      if (F[i] && F[i]->myParams.ActiveSlots.size())
      {
        OutOfRangeValue[i].first  = F[i]->myParams.ActiveSlots.front() - paramBase;
        OutOfRangeValue[i].second = F[i]->myParams.ActiveSlots.size() + OutOfRangeValue[i].first;
      }
      else
        OutOfRangeValue[i].first = OutOfRangeValue[i].second = -1;
  }
}

template<typename T>
typename PairJastrow<T>::scalarT PairJastrow<T>::computeLogTerm(const ParticleSystem& P, int iat, const SeparationRow& pair_separation)
{
  scalarT curSumU(0);
  const int igt = P.SpeciesIndex[iat] * GroupCount;
  for (int jg = 0; jg < GroupCount; ++jg)
    if (F[igt + jg])
    {
      const RadialEvaluator<T>& f2(*F[igt + jg]);
      int rangeBegin = P.first(jg);
      int rangeEnd   = P.last(jg);
      curSumU += f2.sumPairValues(iat, rangeBegin, rangeEnd, pair_separation.data(), SepPacked.data());
    }
  return curSumU;
}

template<typename T>
PairJastrow<T>::PairJastrow(const std::string& obj_name, ParticleSystem& p, bool offload_enabled)
    : PsiPart(obj_name),
      N(p.particleCount()),
      GroupCount(p.species_total()),
      ndim(p.cellLattice().ndim),
      lap_factor(ndim - WorkFloatType(1)),
      offload_enabled_(offload_enabled),
      N_aligned(paddedElemCount<scalarT>(N)),
      dist_table_idx_(p.attachDistTable(
          p, offload_enabled ? DistTableMode::NO_MODES : (DistTableMode::HOST_TEMP_DATA | DistTableMode::VP_FULL_TABLE_HOST))),
      pair_kinetic_helper(p, F)
{
  if (estimator_name_.empty())
    throw std::runtime_error("PairJastrow object name cannot be empty!");

  F.resize(GroupCount * GroupCount, nullptr);

  source_species_ids.resize(N);
  int count = 0;
  for (int ig = 0; ig < GroupCount; ig++)
    for (int j = p.first(ig); j < p.last(ig); j++)
      source_species_ids[count++] = ig;
  assert(count == N);
  source_species_ids.syncToDevice();

  resizeWorkBuffers();

  KineticCorr = 0.0;
}

template<typename T>
typename PairJastrow<T>::spatialT PairJastrow<T>::sumGradientTerms(const scalarT* restrict du, const ShiftRow& pair_displacements) const
{
  spatialT per_ion_gradient;
  for (int cart_axis = 0; cart_axis < ndim; ++cart_axis)
  {
    const scalarT* restrict dX = pair_displacements.data(cart_axis);
    scalarT s                  = scalarT();

#pragma omp simd reduction(+ : s) aligned(du, dX : MC_SIMD_ALIGNMENT)
    for (int jat = 0; jat < N; ++jat)
      s += du[jat] * dX[jat];
    per_ion_gradient[cart_axis] = s;
  }
  return per_ion_gradient;
}

template<typename T>
PairJastrow<T>::~PairJastrow() = default;

template<typename T>
std::unique_ptr<PsiPart> PairJastrow<T>::makeReplica(ParticleSystem& tqp) const
{
  auto pair_copy = std::make_unique<PairJastrow<T>>(estimator_name_, tqp, offload_enabled_);
  std::map<const RadialEvaluator<T>*, RadialEvaluator<T>*> functorCloneMap;
  for (int ig = 0; ig < GroupCount; ++ig)
    for (int jg = ig; jg < GroupCount; ++jg)
    {
      int ij = ig * GroupCount + jg;
      if (F[ij] == 0)
        continue;
      typename std::map<const RadialEvaluator<T>*, RadialEvaluator<T>*>::iterator fit = functorCloneMap.find(F[ij]);
      if (fit == functorCloneMap.end())
      {
        auto fc      = std::unique_ptr<RadialEvaluator<T>>(F[ij]->makeReplica());
        functorCloneMap[F[ij]] = fc.get();
        pair_copy->addProfile(ig, jg, std::move(fc));
      }
    }
  pair_copy->KineticCorr = KineticCorr;

  pair_copy->myParams.clear();
  pair_copy->myParams.mergeFrom(myParams);
  pair_copy->OutOfRangeValue = OutOfRangeValue;

  return pair_copy;
}

template<typename T>
void PairJastrow<T>::resizeWorkBuffers()
{
  Uat.resize(N);
  perElecGrad.resize(N);
  lapU.resize(N);
  proposed_value.resize(N);
  cur_u_dr.resize(N);
  cur_u_ddr.resize(N);
  old_u_val.resize(N);
  old_u_dr.resize(N);
  old_u_ddr.resize(N);
  SepPacked.resize(N);
  SepIndices.resize(N);
}

template<typename T>
void PairJastrow<T>::addProfile(int ia, int ib, std::unique_ptr<RadialEvaluator<T>> j)
{
  assert(ia < GroupCount);
  assert(ib < GroupCount);
  if (ia == ib)
  {
    if (ia == 0)
    {
      int ij = 0;
      for (int ig = 0; ig < GroupCount; ++ig)
        for (int jg = 0; jg < GroupCount; ++jg, ++ij)
          if (F[ij] == nullptr)
            F[ij] = j.get();
    }
    else
      F[ia * GroupCount + ib] = j.get();
  }
  else
  {
    if (N == GroupCount)
      for (int ig = 0; ig < GroupCount; ++ig)
        F[ig * GroupCount + ig] = j.get();
    F[ia * GroupCount + ib] = j.get();
    F[ib * GroupCount + ia] = j.get();
  }
  std::stringstream attribute_name;
  attribute_name << ia << ib;
  UniquePairFuncs[attribute_name.str()] = std::move(j);
}

template<typename T>
void PairJastrow<T>::verifyInvariants() const
{
  if (std::any_of(F.begin(), F.end(), [](auto* ptr) { return ptr == nullptr; }))
    run_warning() << "Two-body Correlator \"" << estimator_name_ << "\" doesn't cover all the particle pairs. "
                  << "Consider fusing multiple entries if they are of the same type for optimal code performance."
                  << std::endl;
}

template<typename T>
void PairJastrow<T>::computeDerivs(const ParticleSystem& P,
                                   int iat,
                                   const SeparationRow& pair_separation,
                                   simd_vector<scalarT>& u,
                                   simd_vector<scalarT>& du,
                                   simd_vector<scalarT>& d2u,
                                   bool upperOnly)
{
  const int eval_limit = upperOnly ? iat : N;
  constexpr scalarT cnil(0);
  std::fill_n(u.data(), eval_limit, cnil);
  std::fill_n(du.data(), eval_limit, cnil);
  std::fill_n(d2u.data(), eval_limit, cnil);

  const int igt = P.SpeciesIndex[iat] * GroupCount;
  for (int jg = 0; jg < GroupCount; ++jg)
    if (F[igt + jg])
    {
      const RadialEvaluator<T>& f2(*F[igt + jg]);
      int rangeBegin = P.first(jg);
      int rangeEnd   = std::min(eval_limit, P.last(jg));
      f2.evaluateVdl(iat, rangeBegin, rangeEnd, pair_separation.data(), u.data(), du.data(), d2u.data(), SepPacked.data(), SepIndices.data());
    }
}

template<typename T>
typename PairJastrow<T>::WaveAmplitude PairJastrow<T>::ratio(ParticleSystem& P, int iat)
{
  ScopeMode = SINGLE_MOVE_RATIO;
  proposed_u_total    = computeLogTerm(P, iat, P.getSelfDistTable(dist_table_idx_).getTempSeparations());
  return std::exp(static_cast<WaveAmplitude>(Uat[iat] - proposed_u_total));
}

template<typename T>
void PairJastrow<T>::computeProposedRatios(const RefListWithHead<PsiPart>& component_ref_list,
                                           const RefListWithHead<ParticleSystem>& particle_sets,
                                           int iat,
                                           std::vector<WaveAmplitude>& ratio_values) const
{
  auto& wfc_head      = component_ref_list.getDowncastHead<PairJastrow<T>>();
  auto& p_head        = particle_sets.getHead();
  const auto& dt_head = p_head.getSelfDistTable(dist_table_idx_);
  const int nw        = component_ref_list.size();

  auto& batch_resource       = wfc_head.batch_mem_handle_.fetchResource();
  auto& batch_vdl            = batch_resource.batch_vdl;
  auto& batch_currentU       = batch_resource.batch_currentU;
  auto& batch_new_old_shifts = batch_resource.batch_new_old_shifts;
  batch_vdl.resize(nw, DIM + 2);

  dt_head.batch_evalNewOldSeparations(particle_sets, iat, batch_new_old_shifts);

  const auto* radial_fn_row = groupFunctors(p_head.SpeciesIndex[iat]);
  if (const auto* pair_functor = first_assigned(radial_fn_row, GroupCount))
    pair_functor->batch_evaluateVDL(iat, GroupCount, radial_fn_row, wfc_head.N, source_species_ids.data(), nw, batch_vdl.data(), N_aligned,
                          batch_new_old_shifts.data(), batch_currentU.data(), batch_resource.batch_ratiograd_buffer);

  for (int iw = 0; iw < nw; iw++)
  {
    auto& wfc            = component_ref_list.getDowncastElement<PairJastrow<T>>(iw);
    wfc.proposed_u_total = batch_vdl[iw][0];
    ratio_values[iw]     = std::exp(static_cast<WaveAmplitude>(wfc.Uat[iat] - wfc.proposed_u_total));
  }
}

template<typename T>
void PairJastrow<T>::batch_calcRatio(const RefListWithHead<PsiPart>& component_ref_list,
                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                      int iat,
                                      std::vector<WaveAmplitude>& ratio_values) const
{
  if (!offload_enabled_)
  {
    PsiPart::batch_calcRatio(component_ref_list, particle_sets, iat, ratio_values);
    return;
  }

  assert(this == &component_ref_list.getHead());
  computeProposedRatios(component_ref_list, particle_sets, iat, ratio_values);
}


template<typename T>
void PairJastrow<T>::computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values)
{
  const auto& dist_table_ref = P.getSelfDistTable(dist_table_idx_);
  const auto& pair_separation    = dist_table_ref.getTempSeparations();

  for (int ig = 0; ig < GroupCount; ++ig)
  {
    const int igt = ig * GroupCount;
    scalarT groupUSum(0);
    for (int jg = 0; jg < GroupCount; ++jg)
      if (F[igt + jg])
      {
        const RadialEvaluator<T>& f2(*F[igt + jg]);
        int rangeBegin = P.first(jg);
        int rangeEnd   = P.last(jg);
        groupUSum += f2.sumPairValues(-1, rangeBegin, rangeEnd, pair_separation.data(), SepPacked.data());
      }

    for (int i = P.first(ig); i < P.last(ig); ++i)
    {
      const scalarT selfTerm = F[igt + ig]->tally_walker_energies(pair_separation[i]);
      ratio_values[i]        = std::exp(Uat[i] + selfTerm - groupUSum);
    }
  }
}

template<typename T>
typename PairJastrow<T>::SpatialDeriv PairJastrow<T>::computeGradient(ParticleSystem& P, int iat)
{ return SpatialDeriv(perElecGrad[iat]); }

template<typename T>
typename PairJastrow<T>::WaveAmplitude PairJastrow<T>::ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient)
{
  ScopeMode = SINGLE_MOVE_PARTIAL;

  computeDerivs(P, iat, P.getSelfDistTable(dist_table_idx_).getTempSeparations(), proposed_value, cur_u_dr, cur_u_ddr);
  proposed_u_total = simd::reduce_sum_n(proposed_value.data(), N, scalarT());
  MoveDeltaU = Uat[iat] - proposed_u_total;
  single_move_gradient += sumGradientTerms(cur_u_dr.data(), P.getSelfDistTable(dist_table_idx_).getTempShifts());
  return std::exp(static_cast<WaveAmplitude>(MoveDeltaU));
}

template<typename T>
void PairJastrow<T>::batch_ratioAndGrad(const RefListWithHead<PsiPart>& component_ref_list,
                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                      int iat,
                                      std::vector<WaveAmplitude>& ratio_values,
                                      std::vector<SpatialDeriv>& proposed_gradients) const
{
  if (!offload_enabled_)
  {
    PsiPart::batch_ratioAndGrad(component_ref_list, particle_sets, iat, ratio_values, proposed_gradients);
    return;
  }

  assert(this == &component_ref_list.getHead());
  computeProposedRatios(component_ref_list, particle_sets, iat, ratio_values);

  const auto& batch_vdl = component_ref_list.getDowncastHead<PairJastrow<T>>().batch_mem_handle_.fetchResource().batch_vdl;
  const int nw          = component_ref_list.size();
  for (int cart_axis = 0; cart_axis < ndim; cart_axis++)
    for (int iw = 0; iw < nw; iw++)
      proposed_gradients[iw][cart_axis] -= batch_vdl[iw][cart_axis + 1];
}

template<typename T>
typename PairJastrow<T>::LogPsiValue PairJastrow<T>::computeLogValue(const ParticleSystem& P,
                                                                      ParticleSystem::ParticleDerivVec& G,
                                                                      ParticleSystem::ParticleSecondDeriv& L)
{
  rebuild_state(P);
  return log_amplitude_ = computeGradLap(G, L);
}

template<typename T>
void PairJastrow<T>::batch_computeLogValue(const RefListWithHead<PsiPart>& component_ref_list,
                                        const RefListWithHead<ParticleSystem>& particle_sets,
                                        const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                                        const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list) const

{
  if (!offload_enabled_)
  {
    PsiPart::batch_computeLogValue(component_ref_list, particle_sets, grad_list, lap_list);
    return;
  }

  assert(this == &component_ref_list.getHead());
  const std::vector<bool> recompute_flags(component_ref_list.size(), true);
  batch_rebuildState(component_ref_list, particle_sets, recompute_flags);

  for (int iw = 0; iw < component_ref_list.size(); iw++)
  {
    auto& wfc      = component_ref_list.getDowncastElement<PairJastrow<T>>(iw);
    wfc.log_amplitude_ = wfc.computeGradLap(grad_list[iw], lap_list[iw]);
  }
}

template<typename T>
typename PairJastrow<T>::FullTypes::WorkFloatType PairJastrow<T>::computeGradLap(ParticleSystem::ParticleDerivVec& G,
                                                                            ParticleSystem::ParticleSecondDeriv& L) const
{
  for (int iat = 0; iat < N; ++iat)
  {
    G[iat] += perElecGrad[iat];
    L[iat] += lapU[iat];
  }
  return -0.5 * simd::reduce_sum_n(Uat.data(), N, FullTypes::WorkFloatType());
}

template<typename T>
PsiPart::LogPsiValue PairJastrow<T>::computeLogGradLap(const ParticleSystem& P,
                                                               ParticleSystem::ParticleDerivVec& G,
                                                               ParticleSystem::ParticleSecondDeriv& L,
                                                               bool fullrecompute)
{ return log_amplitude_ = computeGradLap(G, L); }

template<typename T>
void PairJastrow<T>::batch_computeLogGradLap(const RefListWithHead<PsiPart>& component_ref_list,
                                       const RefListWithHead<ParticleSystem>& particle_sets,
                                       const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                                       const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                                       bool fullrecompute) const
{
  if (!offload_enabled_)
  {
    PsiPart::batch_computeLogGradLap(component_ref_list, particle_sets, grad_list, lap_list, fullrecompute);
    return;
  }

  assert(this == &component_ref_list.getHead());
  for (int iw = 0; iw < component_ref_list.size(); iw++)
  {
    auto& wfc      = component_ref_list.getDowncastElement<PairJastrow<T>>(iw);
    wfc.log_amplitude_ = wfc.computeGradLap(grad_list[iw], lap_list[iw]);
  }
}

template<typename T>
void PairJastrow<T>::commitMove(ParticleSystem& P, int iat, bool allow_delayed_update)
{
  const auto& dist_table_ref = P.getSelfDistTable(dist_table_idx_);
  computeDerivs(P, iat, dist_table_ref.getOldSeparations(), old_u_val, old_u_dr, old_u_ddr);
  if (ScopeMode == SINGLE_MOVE_RATIO)
  {
    const auto& pair_separation = dist_table_ref.getTempSeparations();
    computeDerivs(P, iat, pair_separation, proposed_value, cur_u_dr, cur_u_ddr);
  }

  scalarT cur_lap_u(0);
  const auto& new_displ = dist_table_ref.getTempShifts();
  const auto& old_displ = dist_table_ref.getOldShifts();
#pragma omp simd reduction(+ : cur_lap_u)
  for (int jat = 0; jat < N; jat++)
  {
    const scalarT du   = proposed_value[jat] - old_u_val[jat];
    const scalarT new_lapl_term = cur_u_ddr[jat] + lap_factor * cur_u_dr[jat];
    const scalarT dl   = old_u_ddr[jat] + lap_factor * old_u_dr[jat] - new_lapl_term;
    Uat[jat] += du;
    lapU[jat] += dl;
    cur_lap_u -= new_lapl_term;
  }
  spatialT proposed_grad_total;
  for (int cart_axis = 0; cart_axis < ndim; ++cart_axis)
  {
    const scalarT* restrict new_disp_axis    = new_displ.data(cart_axis);
    const scalarT* restrict old_disp_axis    = old_displ.data(cart_axis);
    const scalarT* restrict cur_u_dr_ptr = cur_u_dr.data();
    const scalarT* restrict old_u_dr_ptr = old_u_dr.data();
    scalarT* restrict save_grad_dim          = perElecGrad.data(cart_axis);
    scalarT cur_grad_sum                     = proposed_grad_total[cart_axis];
#pragma omp simd reduction(+ : cur_grad_sum) aligned(old_disp_axis, new_disp_axis, save_grad_dim, cur_u_dr_ptr, old_u_dr_ptr : MC_SIMD_ALIGNMENT)
    for (int jat = 0; jat < N; jat++)
    {
      const scalarT new_grad_term = cur_u_dr_ptr[jat] * new_disp_axis[jat];
      const scalarT dg   = new_grad_term - old_u_dr_ptr[jat] * old_disp_axis[jat];
      save_grad_dim[jat] -= dg;
      cur_grad_sum += new_grad_term;
    }
    proposed_grad_total[cart_axis] = cur_grad_sum;
  }
  log_amplitude_ += Uat[iat] - proposed_u_total;
  Uat[iat]   = proposed_u_total;
  perElecGrad(iat)  = proposed_grad_total;
  lapU[iat] = cur_lap_u;
}

template<typename T>
void PairJastrow<T>::batch_commitOrRevertMove(const RefListWithHead<PsiPart>& component_ref_list,
                                              const RefListWithHead<ParticleSystem>& particle_sets,
                                              int iat,
                                              const std::vector<bool>& accepted_flags,
                                              bool allow_delayed_update) const
{
  if (!offload_enabled_)
  {
    PsiPart::batch_commitOrRevertMove(component_ref_list, particle_sets, iat, accepted_flags, allow_delayed_update);
    return;
  }

  assert(this == &component_ref_list.getHead());
  auto& wfc_head = component_ref_list.getDowncastHead<PairJastrow<T>>();
  auto& p_head   = particle_sets.getHead();
  const int nw     = component_ref_list.size();

  auto& batch_resource                = wfc_head.batch_mem_handle_.fetchResource();
  auto& batch_vdl                = batch_resource.batch_vdl;
  auto& batch_proposedU             = batch_resource.batch_proposedU;
  auto& batch_currentU           = batch_resource.batch_currentU;
  auto& batch_new_old_shifts = batch_resource.batch_new_old_shifts;

  for (int iw = 0; iw < nw; iw++)
  {
    const auto* walker_vdl = batch_vdl.data(iw);
    auto& wfc              = component_ref_list.getDowncastElement<PairJastrow<T>>(iw);
    wfc.log_amplitude_ += wfc.Uat[iat] - walker_vdl[0];
  }

  const auto* radial_fn_row = groupFunctors(p_head.SpeciesIndex[iat]);
  if (const auto* pair_functor = first_assigned(radial_fn_row, GroupCount))
    pair_functor->batch_updateVDL(iat, GroupCount, radial_fn_row, wfc_head.N, source_species_ids.data(), nw, batch_vdl.data(), N_aligned,
                        batch_new_old_shifts.data(), accepted_flags, batch_proposedU.data(), batch_currentU.data(), batch_resource.batch_update_buffer);
}

template<typename T>
void PairJastrow<T>::rebuild_state(const ParticleSystem& P)
{
  const auto& dist_table_ref = P.getSelfDistTable(dist_table_idx_);
  SeparationTable::SeparationRow pair_separation(N);
  SeparationTable::ShiftRow pair_displacements(N);
  for (int ig = 0; ig < GroupCount; ++ig)
  {
    for (int iat = P.first(ig), last = P.last(ig); iat < last; ++iat)
    {
      dist_table_ref.fillSepRow(P, iat, pair_separation, pair_displacements, 0, iat);
      computeDerivs(P, iat, pair_separation, proposed_value, cur_u_dr, cur_u_ddr, true);
      Uat[iat] = simd::reduce_sum_n(proposed_value.data(), iat, scalarT());
      spatialT per_ion_gradient;
      scalarT lap(0);
      const scalarT* restrict u   = proposed_value.data();
      const scalarT* restrict du  = cur_u_dr.data();
      const scalarT* restrict d2u = cur_u_ddr.data();
#pragma omp simd reduction(+ : lap) aligned(du, d2u : MC_SIMD_ALIGNMENT)
      for (int jat = 0; jat < iat; ++jat)
        lap += d2u[jat] + lap_factor * du[jat];
      for (int cart_axis = 0; cart_axis < ndim; ++cart_axis)
      {
        const scalarT* restrict dX = pair_displacements.data(cart_axis);
        scalarT s                  = scalarT();
#pragma omp simd reduction(+ : s) aligned(du, dX : MC_SIMD_ALIGNMENT)
        for (int jat = 0; jat < iat; ++jat)
          s += du[jat] * dX[jat];
        per_ion_gradient[cart_axis] = s;
      }
      perElecGrad(iat)  = per_ion_gradient;
      lapU[iat] = -lap;
#pragma omp simd aligned(u, du, d2u : MC_SIMD_ALIGNMENT)
      for (int jat = 0; jat < iat; jat++)
      {
        Uat[jat] += u[jat];
        lapU[jat] -= d2u[jat] + lap_factor * du[jat];
      }
      for (int cart_axis = 0; cart_axis < ndim; ++cart_axis)
      {
        scalarT* restrict save_grad_dim   = perElecGrad.data(cart_axis);
        const scalarT* restrict dX = pair_displacements.data(cart_axis);
#pragma omp simd aligned(save_grad_dim, du, dX : MC_SIMD_ALIGNMENT)
        for (int jat = 0; jat < iat; jat++)
          save_grad_dim[jat] -= du[jat] * dX[jat];
      }
    }
  }
}

template<typename T>
void PairJastrow<T>::batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                      const std::vector<bool>& rebuild_state) const
{
  PsiPart::batch_rebuildState(component_ref_list, particle_sets, rebuild_state);
  if (offload_enabled_)
    component_ref_list.getDowncastHead<PairJastrow<T>>().batch_mem_handle_.fetchResource().batch_proposedU.syncToDevice();
}

template<typename T>
void PairJastrow<T>::computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out)
{
  if (ndim < 3)
    throw std::runtime_error("double check! See 2d Jastrow test.");
  log_amplitude_ = 0.0;
  const auto& same_set_table(P.getSelfDistTable(dist_table_idx_));
  scalarT uFirstDeriv, uSecondDeriv;

  FullTensor<scalarT, DIM> unit_tensor;
  hessians_out = 0.0;
  unit_tensor.setDiagonal(1.0);

  SeparationTable::SeparationRow pair_separation(N);
  SeparationTable::ShiftRow pair_displacements(N);
  for (int i = 1; i < N; ++i)
  {
    same_set_table.fillSepRow(P, i, pair_separation, pair_displacements, 0, i);
    auto ig       = P.SpeciesIndex[i];
    const int igt = ig * GroupCount;
    for (int j = 0; j < i; ++j)
    {
      auto r    = pair_separation[j];
      auto inv_radius = 1.0 / r;
      auto dr   = pair_displacements[j];
      auto jg   = P.SpeciesIndex[j];
      auto uij  = F[igt + jg]->tally_walker_energies(r, uFirstDeriv, uSecondDeriv);
      log_amplitude_ -= uij;
      auto pair_hessian = inv_radius * inv_radius * dyadicProduct(dr, dr) * (uSecondDeriv - uFirstDeriv * inv_radius) + unit_tensor * uFirstDeriv * inv_radius;
      hessians_out[i] -= pair_hessian;
      hessians_out[j] -= pair_hessian;
    }
  }
}

template<typename T>
void PairJastrow<T>::fillStrainRatios(const ProbeParticleSet& VP,
                                                   const int mu,
                                                   const int nu,
                                                   std::vector<ValueType>& ratio_values,
                                                   std::vector<ValueType>& deriv_ratios)
{
  const int refParticleIndex  = VP.refParticleIndex;
  const int ref_species_idx = VP.getBasePS().SpeciesIndex[refParticleIndex];

  const auto& basePS     = VP.getBasePS();
  const auto& ref_pair_table = basePS.getSelfDistTable(dist_table_idx_);
  const auto& virt_pair_table  = VP.getCrossDistTable(dist_table_idx_);
  SeparationTable::SeparationRow ref_elec_dists(N);
  SeparationTable::ShiftRow ref_elec_disps(N);
  ref_pair_table.fillSepRow(basePS, refParticleIndex, ref_elec_dists, ref_elec_disps, 0, N);

  const int nvp = VP.particleCount();
  ratio_values.resize(nvp);
  deriv_ratios.resize(nvp);

  ValueType Usum_ref  = ValueType(0.0);
  ValueType dUsum_ref = ValueType(0.0);

  const int ref_group_offset = ref_species_idx * GroupCount;

  for (int j = 0; j < N; ++j)
  {
    if (j == refParticleIndex)
      continue;

    RadialEvaluator<T>* func = F[ref_group_offset + basePS.SpeciesIndex[j]];
    if (func == nullptr)
      continue;

    scalarT uFirstDeriv(0.0), uSecondDeriv(0.0), uThirdDeriv(0.0);
    const scalarT r = ref_elec_dists[j];
    const PointVec dr(ref_elec_disps[j]);

    const scalarT funcValue = func->tally_walker_energies(r, uFirstDeriv, uSecondDeriv, uThirdDeriv);

    Usum_ref -= ValueType(funcValue);
    dUsum_ref -= ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
  }

  for (int k = 0; k < nvp; ++k)
  {
    ValueType S_q  = ValueType(0.0);
    ValueType dUsum_q = ValueType(0.0);

    const auto& pair_separation  = virt_pair_table.distanceRowAt(k);
    const auto& pair_displacements = virt_pair_table.getShiftRow(k);

    for (int j = 0; j < N; ++j)
    {
      if (j == refParticleIndex)
        continue;

      RadialEvaluator<T>* func = F[ref_group_offset + basePS.SpeciesIndex[j]];
      if (func == nullptr)
        continue;

      scalarT uFirstDeriv(0.0), uSecondDeriv(0.0), uThirdDeriv(0.0);
      const scalarT r      = pair_separation[j];
      const PointVec& dr = pair_displacements[j];

      const scalarT funcValue = func->tally_walker_energies(r, uFirstDeriv, uSecondDeriv, uThirdDeriv);

      S_q -= ValueType(funcValue);
      dUsum_q -= ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
    }

    ratio_values[k]  = std::exp(S_q - Usum_ref);
    deriv_ratios[k] = ratio_values[k] * (dUsum_q - dUsum_ref);
  }
}

template<typename T>
void PairJastrow<T>::fillStrainRatiosAll(
    const ProbeParticleSet& VP,
    std::vector<ValueType>& ratio_values,
    std::array<std::vector<ValueType>, CORE_DIM * CORE_DIM>& deriv_ratios)
{
  const int refParticleIndex  = VP.refParticleIndex;
  const auto& basePS     = VP.getBasePS();
  const auto& species_of = basePS.SpeciesIndex;
  const int ref_species_idx = species_of[refParticleIndex];

  const auto& ref_pair_table = basePS.getSelfDistTable(dist_table_idx_);
  const auto& virt_pair_table  = VP.getCrossDistTable(dist_table_idx_);
  SeparationTable::SeparationRow ref_elec_dists(N);
  SeparationTable::ShiftRow ref_elec_disps(N);
  ref_pair_table.fillSepRow(basePS, refParticleIndex, ref_elec_dists, ref_elec_disps, 0, N);

  const int nvp = VP.particleCount();
  ratio_values.resize(nvp);
  for (auto& d : deriv_ratios)
    d.resize(nvp);

  ValueType Usum_ref = ValueType(0.0);
  std::array<ValueType, CORE_DIM * CORE_DIM> dUsum_ref;
  dUsum_ref.fill(ValueType(0.0));

  const int ref_group_offset = ref_species_idx * GroupCount;

  for (int j = 0; j < N; ++j)
  {
    if (j == refParticleIndex)
      continue;

    RadialEvaluator<T>* func = F[ref_group_offset + species_of[j]];
    if (func == nullptr)
      continue;

    scalarT uFirstDeriv(0.0), uSecondDeriv(0.0), uThirdDeriv(0.0);
    const scalarT r = ref_elec_dists[j];
    const PointVec dr(ref_elec_disps[j]);

    const scalarT funcValue = func->tally_walker_energies(r, uFirstDeriv, uSecondDeriv, uThirdDeriv);

    Usum_ref -= ValueType(funcValue);
    for (int mu = 0; mu < CORE_DIM; ++mu)
      for (int nu = 0; nu < CORE_DIM; ++nu)
        dUsum_ref[mu * CORE_DIM + nu] -= ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
  }

  for (int k = 0; k < nvp; ++k)
  {
    ValueType S_q = ValueType(0.0);
    std::array<ValueType, CORE_DIM * CORE_DIM> dUsum_q;
    dUsum_q.fill(ValueType(0.0));

    const auto& pair_separation  = virt_pair_table.distanceRowAt(k);
    const auto& pair_displacements = virt_pair_table.getShiftRow(k);

    for (int j = 0; j < N; ++j)
    {
      if (j == refParticleIndex)
        continue;

      RadialEvaluator<T>* func = F[ref_group_offset + species_of[j]];
      if (func == nullptr)
        continue;

      scalarT uFirstDeriv(0.0), uSecondDeriv(0.0), uThirdDeriv(0.0);
      const scalarT r      = pair_separation[j];
      const PointVec& dr = pair_displacements[j];

      const scalarT funcValue = func->tally_walker_energies(r, uFirstDeriv, uSecondDeriv, uThirdDeriv);

      S_q -= ValueType(funcValue);
      for (int mu = 0; mu < CORE_DIM; ++mu)
        for (int nu = 0; nu < CORE_DIM; ++nu)
          dUsum_q[mu * CORE_DIM + nu] -= ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
    }

    const ValueType ratio_k = std::exp(S_q - Usum_ref);
    ratio_values[k]         = ratio_k;
    for (int c = 0; c < CORE_DIM * CORE_DIM; ++c)
      deriv_ratios[c][k] = ratio_k * (dUsum_q[c] - dUsum_ref[c]);
  }
}

template<typename T>
void PairJastrow<T>::collectOptimizerDerivs(ParticleSystem& P,
                                             const TunableParamSet& active,
                                             Vector<ValueType>& logpsi_param_derivs,
                                             Vector<ValueType>& param_deriv_local_op)
{
  if (myParams.size() == 0)
    return;

  collectOptimizerDerivsWF(P, active, logpsi_param_derivs);
  bool need_rebuild(false);
  std::vector<bool> recalc_flags(myParams.size(), false);
  for (int k = 0; k < myParams.size(); ++k)
  {
    int kk = myParams.mirror_sign(k);
    if (kk < 0)
      continue;
    need_rebuild  = true;
    recalc_flags[k] = true;
  }
  if (need_rebuild)
  {
    for (int k = 0; k < myParams.size(); ++k)
    {
      int kk = myParams.mirror_sign(k);
      if (kk < 0)
        continue;
      if (recalc_flags[k])
      {
        param_deriv_local_op[kk] = -WorkFloatType(0.5) * ValueType(Sum(paramLapLog[k])) - ValueType(Dot(P.G, paramGradLog[k]));
      }
    }
  }
}

template<typename T>
void PairJastrow<T>::collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& active, Vector<ValueType>& logpsi_param_derivs)
{
  if (myParams.size() == 0)
    return;

  resizeParamVectors();

  bool need_rebuild(false);
  std::vector<bool> recalc_flags(myParams.size(), false);
  for (int k = 0; k < myParams.size(); ++k)
  {
    int kk = myParams.mirror_sign(k);
    if (kk < 0)
      continue;
    need_rebuild  = true;
    recalc_flags[k] = true;
  }
  if (need_rebuild)
  {
    std::vector<bool> RecalcFlags(F.size(), false);
    for (int i = 0; i < F.size(); ++i)
    {
      if (OutOfRangeValue[i].first < 0)
      {
        RecalcFlags[i] = false;
      }
      else
      {
        bool recalcProfile(false);
        for (int rcs = OutOfRangeValue[i].first; rcs < OutOfRangeValue[i].second; rcs++)
          if (recalc_flags[rcs] == true)
            recalcProfile = true;
        RecalcFlags[i] = recalcProfile;
      }
    }
    paramLogDeriv              = 0.0;
    const size_t VarCount = myParams.size();
    for (int p = 0; p < VarCount; ++p)
    {
      paramGradLog[p] = 0.0;
      paramLapLog[p]  = 0.0;
    }
    std::vector<FixedVector<WorkFloatType, 3>> param_derivs(VarCount);
    const auto& dist_table_ref = P.getSelfDistTable(dist_table_idx_);
    constexpr WorkFloatType cunit(1);
    const size_t n  = dist_table_ref.source_spec();
    const size_t ng = P.species_total();
    SeparationTable::SeparationRow pair_separation(n);
    SeparationTable::ShiftRow pair_displacements(n);
    for (size_t i = 1; i < n; ++i)
    {
      const size_t ig = P.SpeciesIndex[i] * ng;
      dist_table_ref.fillSepRow(P, i, pair_separation, pair_displacements, 0, i);
      for (size_t j = 0; j < i; ++j)
      {
        const size_t group_pair_index = ig + P.SpeciesIndex[j];
        if (RecalcFlags[group_pair_index])
        {
          std::fill(param_derivs.begin(), param_derivs.end(), 0.0);
          if (!F[group_pair_index]->collectOptimizerDerivs(pair_separation[j], param_derivs))
            continue;
          WorkFloatType inv_radius(cunit / pair_separation[j]);
          PointVec dr(pair_displacements[j]);
          if (ndim < 3)
            dr[2] = 0;
          for (int p = OutOfRangeValue[group_pair_index].first, ip = 0; p < OutOfRangeValue[group_pair_index].second; ++p, ++ip)
          {
            WorkFloatType uFirstDeriv(inv_radius * param_derivs[ip][1]);
            WorkFloatType lap(param_derivs[ip][2] + lap_factor * uFirstDeriv);
            PointVec gr(uFirstDeriv * dr);
            paramLogDeriv[p] -= param_derivs[ip][0];
            paramGradLog[p][i] += gr;
            paramGradLog[p][j] -= gr;
            paramLapLog[p][i] -= lap;
            paramLapLog[p][j] -= lap;
          }
        }
      }
    }
    for (int k = 0; k < myParams.size(); ++k)
    {
      int kk = myParams.mirror_sign(k);
      if (kk < 0)
        continue;
      if (recalc_flags[k])
      {
        logpsi_param_derivs[kk] = paramLogDeriv[k];
      }
    }
  }
}

template<typename T>
void PairJastrow<T>::computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                                     const TunableParamSet& optimizable_params,
                                                     const std::vector<ValueType>& weight_values,
                                                     const std::vector<ValueType>& coeff_ratio_vals,
                                                     Vector<ValueType>& param_deriv_local_op)
{
  const size_t nt = VP.particleCount();
  assert(weight_values.size() == nt);
  assert(coeff_ratio_vals.size() == nt);
  if (myParams.size() == 0)
    return;

  bool need_rebuild(false);
  std::vector<bool> recalc_flags(myParams.size(), false);
  for (int k = 0; k < myParams.size(); ++k)
  {
    int kk = myParams.mirror_sign(k);
    if (kk < 0)
      continue;
    need_rebuild  = true;
    recalc_flags[k] = true;
  }

  if (need_rebuild)
  {
    std::vector<bool> RecalcFlags(F.size(), false);
    for (int i = 0; i < F.size(); ++i)
    {
      if (OutOfRangeValue[i].first < 0)
      {
        RecalcFlags[i] = false;
      }
      else
      {
        bool recalcProfile(false);
        for (int rcs = OutOfRangeValue[i].first; rcs < OutOfRangeValue[i].second; rcs++)
          if (recalc_flags[rcs] == true)
            recalcProfile = true;
        RecalcFlags[i] = recalcProfile;
      }
    }
    const size_t VarCount = myParams.size();
    std::vector<WorkFloatType> param_derivs(VarCount);
    const auto& dist_table_ref = VP.getCrossDistTable(dist_table_idx_);
    const size_t n      = dist_table_ref.source_spec();
    std::vector<ValueType> eff_weights(nt);
    ValueType weighted_total(0);
    for (size_t j = 0; j < nt; ++j)
    {
      eff_weights[j] = weight_values[j] * coeff_ratio_vals[j];
      weighted_total += eff_weights[j];
    }
    SeparationTable::SeparationRow ref_distances(n);
    SeparationTable::ShiftRow ref_displacements(n);
    VP.getBasePS().getSelfDistTable(dist_table_idx_).fillSepRow(VP.getBasePS(), VP.refParticleIndex, ref_distances, ref_displacements, 0, n);
    for (size_t i = 0; i < n; ++i)
    {
      if (i == VP.refParticleIndex)
        continue;
      const size_t group_pair_index = VP.getBasePS().SpeciesIndex[i] * VP.getBasePS().species_total() + VP.getBasePS().SpeciesIndex[VP.refParticleIndex];
      if (!RecalcFlags[group_pair_index])
        continue;
      const auto reference_row = ref_distances[i];
      std::fill(param_derivs.begin(), param_derivs.end(), 0.0);
      F[group_pair_index]->collectOptimizerDerivs(reference_row, param_derivs);
      for (int ip = 0, p = F[group_pair_index]->myParams.ActiveSlots.front(); ip < F[group_pair_index]->myParams.ActiveSlots.size(); ++ip, ++p)
        param_deriv_local_op[p] += weighted_total * param_derivs[ip];
      for (size_t j = 0; j < nt; ++j)
      {
        const ValueType wj = eff_weights[j];
        std::fill(param_derivs.begin(), param_derivs.end(), 0.0);
        F[group_pair_index]->collectOptimizerDerivs(dist_table_ref.distanceRowAt(j)[i], param_derivs);
        for (int ip = 0, p = F[group_pair_index]->myParams.ActiveSlots.front(); ip < F[group_pair_index]->myParams.ActiveSlots.size(); ++ip, ++p)
          param_deriv_local_op[p] -= wj * param_derivs[ip];
      }
    }
  }
}

template<typename T>
typename PairJastrow<T>::ValueType PairJastrow<T>::evalStrainLogDeriv(const ParticleSystem& P,
                                                                          const int mu,
                                                                          const int nu,
                                                                          ParticleSystem::ParticleDerivVec& G,
                                                                          ParticleSystem::ParticleSecondDeriv& L)
{
  ValueType stress_accum = ValueType(0.0);

  const auto& same_set_table = P.getSelfDistTable(dist_table_idx_);
  SeparationTable::SeparationRow pair_separation(N);
  SeparationTable::ShiftRow pair_displacements(N);

  for (int i = 1; i < N; ++i)
  {
    same_set_table.fillSepRow(P, i, pair_separation, pair_displacements, 0, i);

    const int igt = P.SpeciesIndex[i] * GroupCount;

    for (int j = 0; j < i; ++j)
    {
      RadialEvaluator<T>* func = F[igt + P.SpeciesIndex[j]];
      if (func == nullptr)
        continue;


      scalarT funcValue(0.0), uFirstDeriv(0.0), uSecondDeriv(0.0), uThirdDeriv(0.0);
      funcValue = func->tally_walker_energies(pair_separation[j], uFirstDeriv, uSecondDeriv, uThirdDeriv);

      const spatialT& dr   = pair_displacements[j];
      const scalarT r     = pair_separation[j];
      const scalarT inv_radius  = 1.0 / r;
      const scalarT rinv_sq = inv_radius * inv_radius;


      stress_accum -= ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
      const scalarT A = uFirstDeriv * inv_radius;
      const scalarT B = uSecondDeriv - uFirstDeriv * inv_radius;

      SpatialDeriv pair_grad_vec;
      for (int lambda = 0; lambda < CORE_DIM; ++lambda)
      {
        pair_grad_vec[lambda] = (lambda == nu ? A * dr[mu] : scalarT(0.0)) + B * dr[lambda] * dr[mu] * dr[nu] * rinv_sq;
      }

      G[i] += pair_grad_vec;
      G[j] -= pair_grad_vec;

      const scalarT lapl_of_radial = uThirdDeriv + lap_factor * (uSecondDeriv * inv_radius - uFirstDeriv * rinv_sq);

      const scalarT pair_lapl_deform = dr[mu] * dr[nu] * inv_radius * lapl_of_radial;

      L[i] -= pair_lapl_deform;
      L[j] -= pair_lapl_deform;
    }
  }
  return stress_accum;
}

template class PairJastrow<MCTraits::WorkFloatType>;
}
