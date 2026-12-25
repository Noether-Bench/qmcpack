

#include "MCWaveFunctions/Determinantal/MultiDetExpansion.h"
#include "MathKernels/DenseMatOps.h"
#include "OmpDevice/offloadBLAS.hpp"
#include "OmpDevice/offloadReductionComplex.hpp"
#include "CoreContainers/ompSumDecls.hpp"
#include <cstdint>
#include <type_traits>

using uint32_t = std::uint32_t;

namespace simlib
{
void MultiDetExpansion::fillTableMatrix_evalRatios_impl(
    int ref,
    ValueType refDet,
    ValueType* restrict ratio_values,
    const StagedMatrix<ValueType>& inverse_vec,
    const StagedMatrix<ValueType>& psi,
    StagedMatrix<ValueType>& pair_ratio_matrix,
    const DeviceVector<int>& data,
    const SoaStorage<int, 2, PageLockedMappedAllocator<int>>& index_pairs,
    const DeviceVector<WorkFloatType>& sign)
{
  {
    ScopedWallTimer relative_expr(fillTable_timer);
    const size_t num    = psi.extent(1);
    const size_t species_pair_total = index_pairs.size();
    const int* first  = index_pairs.data(0);
    const int* second = index_pairs.data(1);
    for (size_t i = 0; i < species_pair_total; ++i)
    {
      const int I        = first[i];
      const int J        = second[i];
      pair_ratio_matrix(I, J) = simd::dot(inverse_vec[I], psi[J], num);
    }
  }

  {
    ScopedWallTimer relative_expr(tableToRatios_timer);
    const int* it2       = data.data();
    const size_t values_per_walker  = sign.size();
    const size_t table_col_count = pair_ratio_matrix.cols();
    for (size_t count = 0; count < values_per_walker; ++count)
    {
      const size_t n = *it2;
      if (count != ref)
        ratio_values[count] = sign[count] * refDet *
            (n > SmallDetLimit ? small_det_evaluator_.tally_walker_energies(pair_ratio_matrix, it2 + 1, n)
                             : evalDetBySize(n, pair_ratio_matrix.data(), it2 + 1, table_col_count));
      it2 += 3 * n + 1;
    }

    ratio_values[ref] = refDet;
  }
}

template<typename T>
static void syncAllFromDevice(const RefList<T>& walker_list)
{
  for (size_t iw = 0; iw < walker_list.size(); iw++)
    walker_list[iw].get().syncFromDevice();
}

/// pair table of every walker from rows of Ainv and rows of psi
static void fillPairTables(const size_t nw,
                           const size_t species_pair_total,
                           const int* first,
                           const int* second,
                           const size_t num,
                           MCTraits::ValueType* const* orb_mat_inv_list_ptr,
                           const size_t orb_mat_inv_col_count,
                           MCTraits::ValueType* const* orb_mat_list_ptr,
                           const size_t orb_mat_col_count,
                           MCTraits::ValueType** ratio_out_list_ptr,
                           MCTraits::ValueType** pair_table_list_ptr,
                           const size_t pair_table_col_count)
{
  using ValueType = MCTraits::ValueType;
  #pragma omp target teams distribute parallel for collapse(2) \
      map(always, to: orb_mat_inv_list_ptr[:nw], orb_mat_list_ptr[:nw]) \
      map(always, to: ratio_out_list_ptr[:nw], pair_table_list_ptr[:nw]) \
      map(to:first[:species_pair_total], second[:species_pair_total])
  for (uint32_t iw = 0; iw < nw; iw++)
    for (uint32_t i = 0; i < species_pair_total; ++i)
    {
      const int I                = first[i];
      const int J                = second[i];
      const ValueType* orb_mat_inv_row = orb_mat_inv_list_ptr[iw] + I * orb_mat_inv_col_count;
      const ValueType* orb_mat_row     = orb_mat_list_ptr[iw] + J * orb_mat_col_count;
      ValueType* pair_table_row        = pair_table_list_ptr[iw] + J * pair_table_col_count;

      ValueType pair_accum = 0.0;
      for (uint32_t ind = 0; ind < num; ind++)
        pair_accum += orb_mat_inv_row[ind] * orb_mat_row[ind];
      pair_table_row[I] = -pair_accum;
    }
}

void MultiDetExpansion::batch_fillTableMatrix_evalRatios_impl(
    MultiDetBatchResource& batch_resource,
    int ref,
    const DeviceVector<ValueType>& ref_det_list,
    const RefList<StagedMatrix<ValueType>>& orb_mat_inv_list,
    const RefList<StagedMatrix<ValueType>>& trial_wf_list,
    const ExcitationTables& excitations,
    const RefList<StagedMatrix<ValueType>>& pair_table_list,
    const RefList<DeviceVector<ValueType>>& ratio_vec_list)
{
  const size_t nw                   = ratio_vec_list.size();
  auto& orb_mat_inv_deviceptr_list       = batch_resource.orb_mat_inv_deviceptr_list;
  auto& orb_mat_deviceptr_list          = batch_resource.orb_mat_deviceptr_list;
  auto& pair_table_deviceptr_list = batch_resource.pair_table_deviceptr_list;
  auto& ratio_out_deviceptr_list       = batch_resource.ratio_out_deviceptr_list;
  const size_t pair_table_col_count(pair_table_list[0].get().cols());
  const auto& data                = excitations.data;
  const auto& packed_records      = excitations.packed_records;
  const auto& index_pairs         = excitations.index_pairs;
  const auto& sign                = excitations.sign;

  {
    ScopedWallTimer relative_expr(fillTable_timer);
    const size_t species_pair_total = index_pairs.size();
    const size_t num    = trial_wf_list[0].get().extent(1);
    const size_t values_per_walker = sign.size();

    const int* first  = index_pairs.data(0);
    const int* second = index_pairs.data(1);

    orb_mat_inv_deviceptr_list.resize(nw);
    orb_mat_deviceptr_list.resize(nw);
    pair_table_deviceptr_list.resize(nw);
    ratio_out_deviceptr_list.resize(nw);

    for (size_t iw = 0; iw < nw; iw++)
    {
      orb_mat_inv_deviceptr_list[iw]       = orb_mat_inv_list[iw].get().offload_pointer();
      orb_mat_deviceptr_list[iw]          = trial_wf_list[iw].get().offload_pointer();
      pair_table_deviceptr_list[iw] = pair_table_list[iw].get().offload_pointer();
      ratio_out_deviceptr_list[iw]       = ratio_vec_list[iw].get().offload_pointer();
    }

    const size_t orb_mat_col_count(trial_wf_list[0].get().cols());
    const size_t orb_mat_inv_col_count(orb_mat_inv_list[0].get().cols());

    auto* ratio_out_list_ptr       = ratio_out_deviceptr_list.data();
    auto* pair_table_list_ptr = pair_table_deviceptr_list.data();
    const auto* orb_mat_inv_list_ptr = orb_mat_inv_deviceptr_list.data();
    const auto* orb_mat_list_ptr    = orb_mat_deviceptr_list.data();

    {
      ScopedWallTimer timer_scope_guard(device_timer);
      fillPairTables(nw, species_pair_total, first, second, num, orb_mat_inv_list_ptr, orb_mat_inv_col_count, orb_mat_list_ptr,
                     orb_mat_col_count, ratio_out_list_ptr, pair_table_list_ptr, pair_table_col_count);
    }
  }
  {
    ScopedWallTimer relative_expr(tableToRatios_timer);
    const int max_excitation_order = dets_per_rank_->size() - 1;

    size_t det_base_index  = 1;
    size_t excit_data_base = 1;
    size_t record_base     = 0;

    auto advance_offsets = [&](size_t excitation_order) {
      det_base_index += (*dets_per_rank_)[excitation_order];
      excit_data_base += (*dets_per_rank_)[excitation_order] * (3 * excitation_order + 1);
      record_base += (*dets_per_rank_)[excitation_order] * 2 * excitation_order;
    };

    auto refresh_fixed_order = [&](auto depth_tag) {
      constexpr unsigned depth = decltype(depth_tag)::value;
      if (max_excitation_order >= static_cast<int>(depth))
      {
        batch_refreshRatios<depth>(ratio_out_deviceptr_list, pair_table_deviceptr_list, pair_table_col_count,
                                   packed_records, det_base_index, record_base);
        advance_offsets(depth);
      }
    };

    batch_refreshRatios_det0(ratio_out_deviceptr_list, ref_det_list);

    refresh_fixed_order(std::integral_constant<unsigned, 1>{});
    refresh_fixed_order(std::integral_constant<unsigned, 2>{});
    refresh_fixed_order(std::integral_constant<unsigned, 3>{});
    refresh_fixed_order(std::integral_constant<unsigned, 4>{});
    refresh_fixed_order(std::integral_constant<unsigned, 5>{});

    if (max_excitation_order >= 6)
    {
      syncAllFromDevice(pair_table_list);
      for (size_t excitation_order = 6; excitation_order <= max_excitation_order; excitation_order++)
      {
        batch_refreshRatios_generic(excitation_order, det_base_index, excit_data_base, small_det_evaluator_, data, sign, pair_table_list,
                                ratio_vec_list);
        advance_offsets(excitation_order);
      }
    }
  }
}


void MultiDetExpansion::fillTableMatrix_evalRatios(
    int ref,
    const StagedMatrix<ValueType>& inverse_vec,
    const StagedMatrix<ValueType>& psi,
    const DeviceVector<int>& data,
    const SoaStorage<int, 2, PageLockedMappedAllocator<int>>& index_pairs,
    const DeviceVector<WorkFloatType>& sign,
    StagedMatrix<ValueType>& pair_ratio_matrix,
    DeviceVector<ValueType>& ratio_values)
{
  ScopedWallTimer timer_scope_guard(evalRatios_timer);
  fillTableMatrix_evalRatios_impl(ref, ValueType(1), ratio_values.data(), inverse_vec, psi, pair_ratio_matrix, data, index_pairs, sign);
}

void MultiDetExpansion::batch_fillTableMatrix_evalRatios(
    MultiDetBatchResource& batch_resource,
    int ref,
    const DeviceVector<ValueType>& ref_det_list,
    const RefList<StagedMatrix<ValueType>>& orb_mat_inv_list,
    const RefList<StagedMatrix<ValueType>>& trial_wf_list,
    const ExcitationTables& excitations,
    const RefList<StagedMatrix<ValueType>>& pair_table_list,
    const RefList<DeviceVector<ValueType>>& ratio_vec_list)
{
  ScopedWallTimer timer_scope_guard(evalRatios_timer);
  batch_fillTableMatrix_evalRatios_impl(batch_resource, ref, ref_det_list, orb_mat_inv_list, trial_wf_list, excitations,
                                        pair_table_list, ratio_vec_list);

  {
    ScopedWallTimer timer_scope_guard(toHost_timer);
    syncAllFromDevice(ratio_vec_list);
  }
}

void MultiDetExpansion::fillTableMatrix_evalGradRatios(
    int ref,
    const StagedMatrix<ValueType>& inverse_vec,
    const StagedMatrix<ValueType>& psi,
    const DeviceVector<int>& data,
    const SoaStorage<int, 2, PageLockedMappedAllocator<int>>& index_pairs,
    const DeviceVector<WorkFloatType>& sign,
    const ValueType& ref_det_grad,
    StagedMatrix<ValueType>& pair_ratio_matrix,
    int dx,
    int iat,
    Table2D<SpatialDeriv>& particle_gradient)
{
  ScopedWallTimer timer_scope_guard(evalGradRatios_timer);
  fillTableMatrix_evalRatios_impl(ref, ref_det_grad, InvertScratch.data(), inverse_vec, psi, pair_ratio_matrix, data, index_pairs, sign);
  for (size_t count = 0; count < getDetCount(); ++count)
    particle_gradient(count, iat)[dx] = InvertScratch[count];
}

/// copy the ratio list of every walker into its batch_grads row of axis dx
static void scatterGradAxis(const size_t nw,
                            const int getDetCount,
                            const int dx,
                            MCTraits::ValueType* const* Scratch_list_ptr,
                            MCTraits::ValueType* batch_grads_ptr,
                            const size_t grads_size,
                            const size_t Grads_stride)
{
  #pragma omp target teams distribute parallel for collapse(2) map(from:batch_grads_ptr[:grads_size])
  for (uint32_t iw = 0; iw < nw; iw++)
    for (uint32_t count = 0; count < getDetCount; ++count)
    {
      const MCTraits::ValueType* src_ratios = Scratch_list_ptr[iw];
      MCTraits::ValueType* grads_row        = batch_grads_ptr + (dx * nw + iw) * Grads_stride;
      grads_row[count]                      = src_ratios[count];
    }
}

void MultiDetExpansion::batch_fillTableMatrix_evalGradRatios(
    MultiDetBatchResource& batch_resource,
    int ref,
    int iat,
    int dx,
    int getDetCount,
    const DeviceVector<ValueType>& ref_det_grad_list,
    const RefList<StagedMatrix<ValueType>>& orb_mat_inv_list,
    const RefList<StagedMatrix<ValueType>>& trial_wf_list,
    const ExcitationTables& excitations,
    const RefList<DeviceVector<ValueType>>& Scratch_list,
    const RefList<StagedMatrix<ValueType>>& pair_table_list,
    PageableDeviceMatrix<ValueType>& batch_grads)
{
  ScopedWallTimer timer_scope_guard(evalGradRatios_timer);
  batch_fillTableMatrix_evalRatios_impl(batch_resource, ref, ref_det_grad_list, orb_mat_inv_list, trial_wf_list, excitations,
                                        pair_table_list, Scratch_list);

  scatterGradAxis(Scratch_list.size(), getDetCount, dx, batch_resource.ratio_out_deviceptr_list.data(), batch_grads.data(),
                  batch_grads.size(), batch_grads.cols());
}

void MultiDetExpansion::fillTableMatrix_evalOneParticleRatios(
    int ref,
    const StagedMatrix<ValueType>& inverse_vec,
    const StagedMatrix<ValueType>& psi,
    const DeviceVector<int>& data,
    const SoaStorage<int, 2, PageLockedMappedAllocator<int>>& index_pairs,
    const DeviceVector<WorkFloatType>& sign,
    StagedMatrix<ValueType>& pair_ratio_matrix,
    int iat,
    Table2D<ValueType>& ratio_values)
{
  const ValueType refDet = ratio_values(ref, iat);
  fillTableMatrix_evalRatios_impl(ref, refDet, InvertScratch.data(), inverse_vec, psi, pair_ratio_matrix, data, index_pairs, sign);
  for (size_t count = 0; count < getDetCount(); ++count)
    ratio_values(count, iat) = InvertScratch[count];
}

static void checkOffloadStatus(const int status, const std::string& routine)
{
  if (status != 0)
    throw std::runtime_error("In MultiDetExpansion offloadBLAS::" + routine + " failed.");
}

static void restoreTransposedColumn(const int nw,
                                    const size_t OrbitalTotal,
                                    const int LocalRowIndex,
                                    MCTraits::ValueType** orbMat_list_ptr,
                                    const size_t orbMat_cols,
                                    MCTraits::ValueType** TransOrbMat_list_devptr,
                                    const size_t TransOrbMat_cols)
{
  #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(TransOrbMat_list_devptr) \
      map(always, to:orbMat_list_ptr[:nw])
  for (uint32_t iw = 0; iw < nw; iw++)
    for (uint32_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat_list_devptr[iw][i * TransOrbMat_cols + LocalRowIndex] = orbMat_list_ptr[iw][i + orbMat_cols * LocalRowIndex];
}

static void gatherOccupiedAndRatios(const int nw,
                                    const int ParticleCount,
                                    const size_t* detConfigsOcc_ptr,
                                    const int LocalRowIndex,
                                    MCTraits::ValueType** orbVal_list_devptr,
                                    MCTraits::ValueType** orbMatInv_temp_list_devptr,
                                    const size_t orbMatInv_cols,
                                    MCTraits::ValueType** orbVal_temp_list_ptr,
                                    MCTraits::ValueType* moveRatio_list_ptr,
                                    MCTraits::ValueType* pivot_scale_list_ptr)
{
  using ValueType = MCTraits::ValueType;
  #pragma omp target teams distribute map(always, from:moveRatio_list_ptr[:nw]) \
      is_device_ptr(orbVal_list_devptr, orbMatInv_temp_list_devptr)
  for (uint32_t iw = 0; iw < nw; iw++)
  {
    ValueType detRatio = 0.0;
    #pragma omp parallel for reduction(+ : detRatio)
    for (uint32_t jc = 0; jc < ParticleCount; jc++)
    {
      const size_t J             = detConfigsOcc_ptr[jc] - 1;
      orbVal_temp_list_ptr[iw][jc] = orbVal_list_devptr[iw][J];
      size_t ic                  = jc * orbMatInv_cols;
      detRatio += (orbMatInv_temp_list_devptr[iw] + LocalRowIndex)[ic] * orbVal_temp_list_ptr[iw][jc];
    }
    moveRatio_list_ptr[iw]     = detRatio;
    pivot_scale_list_ptr[iw] = ValueType(-1) / detRatio;
  }
}

void MultiDetExpansion::batch_computeDetsForParticleMove(const RefListWithHead<MultiDetExpansion>& spin_block_list,
                                                       const RefListWithHead<ParticleSystem>& particle_list,
                                                       int iat)
{
  const int nw                      = spin_block_list.size();
  MultiDetExpansion& det_head = spin_block_list.getHead();
  RefListWithHead<ORBITALSet> base_orbital_list(*det_head.getOrbitalSetRef());

  ScopedWallTimer timer_scope_guard(det_head.detRatioParticleMove_timer);

  RefList<DeviceVector<ValueType>> orbitalVec_list, new_ref_ratios_list;
  RefList<StagedMatrix<ValueType>> TransOrbMat_list, orbMat_list, pair_table_list;
  RefList<StagedMatrix<ValueType>> orbMatInv_temp_list, slaterInverse_list;

  base_orbital_list.reserve(nw);
  orbitalVec_list.reserve(nw);
  slaterInverse_list.reserve(nw);
  orbMatInv_temp_list.reserve(nw);
  pair_table_list.reserve(nw);
  TransOrbMat_list.reserve(nw);
  orbMat_list.reserve(nw);
  new_ref_ratios_list.reserve(nw);

  for (size_t iw = 0; iw < nw; iw++)
  {
    MultiDetExpansion& det = (spin_block_list[iw]);
    det.ScopeMode             = SINGLE_MOVE_PARTIAL;
    base_orbital_list.push_back(*det.Phi);
    orbitalVec_list.push_back(det.orbitalVec);
    slaterInverse_list.push_back(det.detInverse);
    orbMat_list.push_back(det.slaterMat);
    orbMatInv_temp_list.push_back(det.orbMatInv_temp);
    new_ref_ratios_list.push_back(det.new_base_det_ratios_);
    pair_table_list.push_back(det.pair_ratio_matrix);
    TransOrbMat_list.push_back(det.TransOrbMat);
  }


  det_head.ScopeMode  = SINGLE_MOVE_RATIO;
  const int LocalRowIndex = iat - det_head.StartSlot;

  {
    ScopedWallTimer timer_scope_guard(det_head.evalOrbVal_timer);
    for (size_t iw = 0; iw < nw; iw++)
    {
      MultiDetExpansion& det = (spin_block_list[iw]);
      Vector<ValueType> orbVal_list_host_view(orbitalVec_list[iw].get().data(), orbitalVec_list[iw].get().size());
      det.getOrbitalSetRef()->evaluateValuesOnly(particle_list[iw], iat, orbVal_list_host_view);
      {
        ScopedWallTimer timer_scope_guard(det.toDevice_timer);
        orbitalVec_list[iw].get().syncToDevice();
      }
    }
  }

  int placeholder_handle        = 0;
  const auto orbMatInv_rows = slaterInverse_list[0].get().rows();
  const auto orbMatInv_cols = slaterInverse_list[0].get().cols();
  const auto TransOrbMat_cols   = TransOrbMat_list[0].get().cols();
  const auto orbMat_cols    = orbMat_list[0].get().cols();
  const auto TransOrbMat_rows   = TransOrbMat_list[0].get().rows();
  const auto ParticleCount     = det_head.ParticleCount;
  const auto OrbitalTotal  = det_head.OrbitalTotal;
  const auto& detConfigs   = *det_head.expansionConfigs;

  auto& batch_resource             = det_head.batch_scratch_handle_.fetchResource();
  auto* orbVal_list_devptr   = batch_resource.orbital_values_deviceptr_list.offload_pointer();
  auto* orbVal_temp_list_ptr = batch_resource.orbital_values_temp_deviceptr_list.data();

  auto* orbMatInv_list_devptr      = batch_resource.inverse_deviceptr_list.offload_pointer();
  auto* orbMatInv_temp_list_devptr = batch_resource.inverse_temp_deviceptr_list.offload_pointer();

  auto* TransOrbMat_list_devptr = batch_resource.transposed_deviceptr_list.offload_pointer();
  auto* orbMat_list_ptr     = batch_resource.value_matrix_deviceptr_list.data();

  auto& moveRatio_list = batch_resource.moveRatio_list;
  moveRatio_list.resize(nw);
  auto* moveRatio_list_ptr = moveRatio_list.data();

  auto& pivot_scale_list = batch_resource.pivot_scale_list;
  pivot_scale_list.resize(nw);
  auto* pivot_scale_list_ptr = pivot_scale_list.data();

  auto* detConfigsOcc_ptr = det_head.base_det_occup->data();

  {
    checkOffloadStatus(offloadBLAS::batch_vector_copy(placeholder_handle, orbMatInv_rows * orbMatInv_cols, orbMatInv_list_devptr, 1,
                                    orbMatInv_temp_list_devptr, 1, nw), "copy_batched_segments");

    checkOffloadStatus(offloadBLAS::copy_batched_segments(placeholder_handle, det_head.OrbitalTotal, orbVal_list_devptr, 0, 1,
                                           TransOrbMat_list_devptr, LocalRowIndex, TransOrbMat_cols, nw), "copy_batched_segments");

    gatherOccupiedAndRatios(nw, ParticleCount, detConfigsOcc_ptr, LocalRowIndex, orbVal_list_devptr, orbMatInv_temp_list_devptr,
                            orbMatInv_cols, orbVal_temp_list_ptr, moveRatio_list_ptr, pivot_scale_list_ptr);

    det_head.batch_rankOneColUpdate(det_head.batch_scratch_handle_, LocalRowIndex, orbMatInv_rows, pivot_scale_list,
                                    batch_resource.orbital_values_temp_deviceptr_list,
                                    batch_resource.inverse_temp_deviceptr_list);
    {
      ScopedWallTimer timer_scope_guard(det_head.toHost_timer);
      for (size_t iw = 0; iw < nw; iw++)
        orbMatInv_temp_list[iw].get().syncFromDevice();
    }

    auto& ref_det_list = batch_resource.one_vec;
    const ExcitationTables excitations{*det_head.detTable, *det_head.packedRecords, *det_head.excitPairs, *det_head.DetSignList};
    det_head.batch_fillTableMatrix_evalRatios(det_head.batch_scratch_handle_, det_head.BaseDetIndex, ref_det_list,
                                              orbMatInv_temp_list, TransOrbMat_list, excitations, pair_table_list,
                                              new_ref_ratios_list);

    restoreTransposedColumn(nw, OrbitalTotal, LocalRowIndex, orbMat_list_ptr, orbMat_cols, TransOrbMat_list_devptr,
                            TransOrbMat_cols);
  }

  for (size_t iw = 0; iw < nw; iw++)
  {
    MultiDetExpansion& det = (spin_block_list[iw]);
    det.moveRatio               = moveRatio_list_ptr[iw];
  }
}

void MultiDetExpansion::computeDetsForParticleMove(const ParticleSystem& P, int iat, int refParticleIndex)
{
  ScopedWallTimer timer_scope_guard(detRatioParticleMove_timer);

  ScopeMode = SINGLE_MOVE_RATIO;
  {
    ScopedWallTimer value_eval_stopwatch(evalOrbVal_timer);
    Vector<ValueType> orbitalVec_host_view(orbitalVec.data(), orbitalVec.size());
    Phi->evaluateValuesOnly(P, iat, orbitalVec_host_view);
  }
  const int LocalRowIndex = (refParticleIndex < 0 ? iat : refParticleIndex) - StartSlot;
  assert(LocalRowIndex >= 0 && LocalRowIndex < EndSlot - StartSlot);
  const auto& detConfigs = *expansionConfigs;
  auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
  {
    ScopedWallTimer invert_tensor(inverse_update_timer);
    orbMatInv_temp = detInverse;
    for (size_t i = 0; i < ParticleCount; i++)
      orbVal_temp[i] = orbitalVec[*(it++)];
    moveRatio = ColumnUpdateRatio(orbMatInv_temp, orbVal_temp, LocalRowIndex);
    RankOneColumnUpdate(orbMatInv_temp, orbVal_temp, update_scratch_a, scratchRow, LocalRowIndex, moveRatio);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, LocalRowIndex) = orbitalVec[i];
  }
  fillTableMatrix_evalRatios(BaseDetIndex, orbMatInv_temp, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                   pair_ratio_matrix, new_base_det_ratios_);
  for (size_t i = 0; i < OrbitalTotal; i++)
    TransOrbMat(i, LocalRowIndex) = slaterMat(LocalRowIndex, i);
}

void MultiDetExpansion::computeDetsAndGradsForParticleMove(const ParticleSystem& P, int iat)
{
  ScopedWallTimer timer_scope_guard(computeDetsAndGradsForParticleMove_timer);
  ScopeMode = SINGLE_MOVE_PARTIAL;
  {
    ScopedWallTimer timer_scope_guard(evalOrbVdl_timer);
    Vector<ValueType> orbitalVec_host_view(orbitalVec.data(), orbitalVec.size());
    Vector<SpatialDeriv> gradVec_host_view(gradVec.data(), gradVec.size());
    Vector<ValueType> laplacianVec_host_view(laplacianVec.data(), laplacianVec.size());
    Phi->evaluateVdl(P, iat, orbitalVec_host_view, gradVec_host_view, laplacianVec_host_view);
  }
  const int LocalRowIndex = iat - StartSlot;
  const auto& detConfigs  = *expansionConfigs;
  assert(LocalRowIndex >= 0 && LocalRowIndex < EndSlot - StartSlot);

  SpatialDeriv refRatioGrad;
  {
    ScopedWallTimer invert_tensor(inverse_update_timer);
    orbMatInv_temp = detInverse;
    auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
    for (size_t i = 0; i < ParticleCount; i++)
    {
      orbVal_temp[i] = orbitalVec[*it];
      refRatioGrad += orbMatInv_temp(i, LocalRowIndex) * gradVec[*it];
      it++;
    }
    moveRatio = ColumnUpdateRatio(orbMatInv_temp, orbVal_temp, LocalRowIndex);
    RankOneColumnUpdate(orbMatInv_temp, orbVal_temp, update_scratch_a, scratchRow, LocalRowIndex, moveRatio);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, LocalRowIndex) = orbitalVec[i];
  }
  fillTableMatrix_evalRatios(BaseDetIndex, orbMatInv_temp, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                   pair_ratio_matrix, new_base_det_ratios_);
  for (size_t cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
  {
    {
      ScopedWallTimer invert_tensor(inverse_update_timer);
      grad_inverse = detInverse;
      auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
      for (size_t i = 0; i < ParticleCount; i++)
        orbVal_temp[i] = gradVec[*(it++)][cart_axis];
      RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, LocalRowIndex, refRatioGrad[cart_axis]);
      for (size_t i = 0; i < OrbitalTotal; i++)
        TransOrbMat(i, LocalRowIndex) = gradVec[i][cart_axis];
    }
    fillTableMatrix_evalGradRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                         refRatioGrad[cart_axis] / moveRatio, pair_ratio_matrix, cart_axis, LocalRowIndex, new_grad_ratios);
  }
  for (int i = 0; i < OrbitalTotal; i++)
    TransOrbMat(i, LocalRowIndex) = slaterMat(LocalRowIndex, i);
}

void MultiDetExpansion::computeDetsAndGradsForParticleMoveWithSpin(const ParticleSystem& P, int iat)
{
  assert(P.usesSpinor() == spinor_mode_);
  ScopedWallTimer timer_scope_guard(computeDetsAndGradsForParticleMove_timer);
  ScopeMode = SINGLE_MOVE_PARTIAL;
  {
    ScopedWallTimer value_eval_stopwatch(evalOrbVdl_timer);
    Vector<ValueType> orbitalVec_host_view(orbitalVec.data(), orbitalVec.size());
    Vector<SpatialDeriv> gradVec_host_view(gradVec.data(), gradVec.size());
    Vector<ValueType> laplacianVec_host_view(laplacianVec.data(), laplacianVec.size());
    Phi->evaluateVDL_spin(P, iat, orbitalVec_host_view, gradVec_host_view, laplacianVec_host_view, spinDerivVec);
  }
  const int LocalRowIndex = iat - StartSlot;
  assert(LocalRowIndex >= 0 && LocalRowIndex < EndSlot - StartSlot);
  const auto& detConfigs = *expansionConfigs;
  SpatialDeriv refRatioGrad;
  ValueType refSpinRatioGrad = 0.0;
  {
    ScopedWallTimer invert_tensor(inverse_update_timer);
    orbMatInv_temp = detInverse;
    auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
    for (size_t i = 0; i < ParticleCount; i++)
    {
      orbVal_temp[i] = orbitalVec[*it];
      refRatioGrad += orbMatInv_temp(i, LocalRowIndex) * gradVec[*it];
      refSpinRatioGrad += orbMatInv_temp(i, LocalRowIndex) * spinDerivVec[*it];
      it++;
    }
    moveRatio                                          = ColumnUpdateRatio(orbMatInv_temp, orbVal_temp, LocalRowIndex);
    new_spin_ratios(BaseDetIndex, LocalRowIndex) = refSpinRatioGrad / moveRatio;
    RankOneColumnUpdate(orbMatInv_temp, orbVal_temp, update_scratch_a, scratchRow, LocalRowIndex, moveRatio);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, LocalRowIndex) = orbitalVec[i];
  }
  fillTableMatrix_evalRatios(BaseDetIndex, orbMatInv_temp, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                   pair_ratio_matrix, new_base_det_ratios_);
  for (size_t cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
  {
    {
      ScopedWallTimer invert_tensor(inverse_update_timer);
      grad_inverse = detInverse;
      auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
      for (size_t i = 0; i < ParticleCount; i++)
        orbVal_temp[i] = gradVec[*(it++)][cart_axis];
      RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, LocalRowIndex, refRatioGrad[cart_axis]);
      for (size_t i = 0; i < OrbitalTotal; i++)
        TransOrbMat(i, LocalRowIndex) = gradVec[i][cart_axis];
    }
    fillTableMatrix_evalGradRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                         refRatioGrad[cart_axis] / moveRatio, pair_ratio_matrix, cart_axis, LocalRowIndex, new_grad_ratios);
  }

  {
    ScopedWallTimer invert_tensor(inverse_update_timer);
    grad_inverse = detInverse;
    auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
    for (size_t i = 0; i < ParticleCount; i++)
      orbVal_temp[i] = spinDerivVec[*(it++)];
    RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, LocalRowIndex, refSpinRatioGrad);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, LocalRowIndex) = spinDerivVec[i];
  }
  fillTableMatrix_evalOneParticleRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable, *excitPairs,
                                                         *DetSignList, pair_ratio_matrix, LocalRowIndex, new_spin_ratios);

  for (int i = 0; i < OrbitalTotal; i++)
    TransOrbMat(i, LocalRowIndex) = slaterMat(LocalRowIndex, i);
}

static void gatherOccupiedRatiosAndGrads(const int nw,
                                         const size_t ParticleCount,
                                         const size_t* detConfigsOcc_ptr,
                                         const int LocalRowIndex,
                                         MCTraits::ValueType** orbVal_list_devptr,
                                         MCTraits::SpatialDeriv** orbGrad_list_ptr,
                                         MCTraits::ValueType** orbMatInv_temp_list_devptr,
                                         const size_t orbMatInv_cols,
                                         MCTraits::ValueType** orbVal_temp_list_ptr,
                                         MCTraits::SpatialDeriv* refRatioGrad_list_ptr,
                                         MCTraits::ValueType* moveRatio_list_ptr,
                                         MCTraits::ValueType* pivot_scale_list_ptr)
{
  using ValueType    = MCTraits::ValueType;
  using SpatialDeriv = MCTraits::SpatialDeriv;
  #pragma omp target teams distribute is_device_ptr(orbVal_list_devptr, orbMatInv_temp_list_devptr) \
      map(always, from:moveRatio_list_ptr[:nw])
  for (uint32_t iw = 0; iw < nw; iw++)
  {
    SpatialDeriv refRatioGrad_local(0);
    #pragma omp parallel for reduction(+ : refRatioGrad_local)
    for (uint32_t i = 0; i < ParticleCount; i++)
    {
      const size_t J            = detConfigsOcc_ptr[i] - 1;
      orbVal_temp_list_ptr[iw][i] = orbVal_list_devptr[iw][J];
      refRatioGrad_local += orbMatInv_temp_list_devptr[iw][i * orbMatInv_cols + LocalRowIndex] * orbGrad_list_ptr[iw][J];
    }
    refRatioGrad_list_ptr[iw][0] = refRatioGrad_local[0];
    refRatioGrad_list_ptr[iw][1] = refRatioGrad_local[1];
    refRatioGrad_list_ptr[iw][2] = refRatioGrad_local[2];

    ValueType detRatio = 0.0;
    #pragma omp parallel for reduction(+ : detRatio)
    for (uint32_t jc = 0; jc < orbMatInv_cols; jc += 1)
    {
      const size_t ic = jc * orbMatInv_cols;
      detRatio += (orbMatInv_temp_list_devptr[iw] + LocalRowIndex)[ic] * orbVal_temp_list_ptr[iw][jc];
    }
    moveRatio_list_ptr[iw]     = detRatio;
    pivot_scale_list_ptr[iw] = ValueType(-1) / detRatio;
  }
}

void MultiDetExpansion::batch_computeDetsAndGradsForParticleMove(
    const RefListWithHead<MultiDetExpansion>& spin_block_list,
    const RefListWithHead<ParticleSystem>& particle_list,
    int iat,
    PageableDeviceMatrix<ValueType>& batch_grads)
{
  const int nw                      = spin_block_list.size();
  MultiDetExpansion& det_head = spin_block_list.getHead();
  RefListWithHead<ORBITALSet> base_orbital_list(*det_head.getOrbitalSetRef());

  ScopedWallTimer timer_scope_guard(det_head.computeDetsAndGradsForParticleMove_timer);
  int placeholder_handle = 0;
  const size_t OrbitalTotal(det_head.OrbitalTotal);
  const size_t ParticleCount(det_head.ParticleCount);

  RefList<DeviceVector<ValueType>> orbitalVec_list, orbVal_temp_list, new_ref_ratios_list, Scratch_list;
  RefList<DeviceVector<ValueType>> orbLapl_list;

  RefList<StagedMatrix<ValueType>> orbMatInv_temp_list, slaterInverse_list, orbGradMatInv_list;
  RefList<StagedMatrix<ValueType>> pair_table_list, orbMat_list, TransOrbMat_list;

  RefList<DeviceVector<SpatialDeriv>> orbGrad_list;

  base_orbital_list.reserve(nw);
  orbitalVec_list.reserve(nw);
  orbGrad_list.reserve(nw);
  orbLapl_list.reserve(nw);
  orbVal_temp_list.reserve(nw);
  orbMatInv_temp_list.reserve(nw);
  slaterInverse_list.reserve(nw);
  orbMat_list.reserve(nw);

  TransOrbMat_list.reserve(nw);
  new_ref_ratios_list.reserve(nw);
  pair_table_list.reserve(nw);
  orbGradMatInv_list.reserve(nw);
  Scratch_list.reserve(nw);

  auto& batch_resource            = det_head.batch_scratch_handle_.fetchResource();
  auto& refRatioGrad_list = batch_resource.refRatioGrad_list;
  auto& ref_det_grad_list    = batch_resource.ref_det_grad_list;
  refRatioGrad_list.resize(nw);
  ref_det_grad_list.resize(nw);

  det_head.ScopeMode  = SINGLE_MOVE_PARTIAL;
  const int LocalRowIndex = iat - det_head.StartSlot;

  for (size_t iw = 0; iw < nw; iw++)
  {
    MultiDetExpansion& det = (spin_block_list[iw]);
    det.ScopeMode             = SINGLE_MOVE_PARTIAL;
    base_orbital_list.push_back(*det.Phi);
    orbitalVec_list.push_back(det.orbitalVec);
    orbGrad_list.push_back(det.gradVec);
    orbLapl_list.push_back(det.laplacianVec);
    orbVal_temp_list.push_back(det.orbVal_temp);
    slaterInverse_list.push_back(det.detInverse);
    orbMat_list.push_back(det.slaterMat);
    orbMatInv_temp_list.push_back(det.orbMatInv_temp);
    new_ref_ratios_list.push_back(det.new_base_det_ratios_);
    TransOrbMat_list.push_back(det.TransOrbMat);
    pair_table_list.push_back(det.pair_ratio_matrix);
    orbGradMatInv_list.push_back(det.grad_inverse);
    Scratch_list.push_back(det.InvertScratch);
  }

  {
    ScopedWallTimer timer_scope_guard(det_head.evalOrbVdl_timer);
    for (size_t iw = 0; iw < nw; iw++)
    {
      MultiDetExpansion& det = (spin_block_list[iw]);
      Vector<ValueType> orbVal_list_host_view(orbitalVec_list[iw].get().data(), orbitalVec_list[iw].get().size());
      Vector<SpatialDeriv> orbGrad_list_host_view(orbGrad_list[iw].get().data(), orbGrad_list[iw].get().size());
      Vector<ValueType> orbLapl_list_host_view(orbLapl_list[iw].get().data(), orbLapl_list[iw].get().size());
      det.Phi->evaluateVdl(particle_list[iw], iat, orbVal_list_host_view, orbGrad_list_host_view, orbLapl_list_host_view);

      {
        ScopedWallTimer timer_scope_guard(det_head.toDevice_timer);
        orbitalVec_list[iw].get().syncToDevice();
        orbGrad_list[iw].get().syncToDevice();
      }
    }
  }

  const auto orbMatInv_rows   = slaterInverse_list[0].get().rows();
  const auto orbMatInv_cols   = slaterInverse_list[0].get().cols();
  const auto TransOrbMat_num_cols = TransOrbMat_list[0].get().cols();
  const auto orbMat_num_cols  = orbMat_list[0].get().cols();
  const auto& detConfigs     = *det_head.expansionConfigs;

  auto* orbVal_list_devptr         = batch_resource.orbital_values_deviceptr_list.offload_pointer();
  auto* orbVal_temp_list_ptr       = batch_resource.orbital_values_temp_deviceptr_list.data();
  auto* TransOrbMat_list_devptr        = batch_resource.transposed_deviceptr_list.offload_pointer();
  auto* orbMat_list_ptr            = batch_resource.value_matrix_deviceptr_list.data();
  auto* orbMatInv_list_devptr      = batch_resource.inverse_deviceptr_list.offload_pointer();
  auto* orbGradMatInv_list_devptr     = batch_resource.grad_inverse_deviceptr_list.offload_pointer();
  auto* orbMatInv_temp_list_devptr = batch_resource.inverse_temp_deviceptr_list.offload_pointer();

  auto& moveRatio_list = batch_resource.moveRatio_list;
  moveRatio_list.resize(nw);
  auto* moveRatio_list_ptr = moveRatio_list.data();

  auto& pivot_scale_list = batch_resource.pivot_scale_list;
  pivot_scale_list.resize(nw);
  auto* pivot_scale_list_ptr = pivot_scale_list.data();

  auto* ref_det_grad_list_ptr = ref_det_grad_list.data();
  auto* detConfigsOcc_ptr = det_head.base_det_occup->data();

  auto* orbGrad_list_ptr        = batch_resource.grad_vec_deviceptr_list.data();
  auto* refRatioGrad_list_ptr = refRatioGrad_list.data();

  {
    checkOffloadStatus(offloadBLAS::batch_vector_copy(placeholder_handle, orbMatInv_rows * orbMatInv_cols, orbMatInv_list_devptr, 1,
                                    orbMatInv_temp_list_devptr, 1, nw), "copy_batched_segments");


    gatherOccupiedRatiosAndGrads(nw, ParticleCount, detConfigsOcc_ptr, LocalRowIndex, orbVal_list_devptr, orbGrad_list_ptr,
                                 orbMatInv_temp_list_devptr, orbMatInv_cols, orbVal_temp_list_ptr, refRatioGrad_list_ptr,
                                 moveRatio_list_ptr, pivot_scale_list_ptr);

    checkOffloadStatus(offloadBLAS::copy_batched_segments(placeholder_handle, det_head.OrbitalTotal, orbVal_list_devptr, 0, 1,
                                           TransOrbMat_list_devptr, LocalRowIndex, TransOrbMat_num_cols, nw), "copy_batched_segments");


    det_head.batch_rankOneColUpdate(det_head.batch_scratch_handle_, LocalRowIndex, orbMatInv_rows, pivot_scale_list,
                                    batch_resource.orbital_values_temp_deviceptr_list,
                                    batch_resource.inverse_temp_deviceptr_list);

    {
      ScopedWallTimer timer_scope_guard(det_head.toHost_timer);
      for (size_t iw = 0; iw < nw; iw++)
        orbMatInv_temp_list[iw].get().syncFromDevice();
    }

    auto& ref_det_list = batch_resource.one_vec;
    const ExcitationTables excitations{*det_head.detTable, *det_head.packedRecords, *det_head.excitPairs, *det_head.DetSignList};
    det_head.batch_fillTableMatrix_evalRatios(det_head.batch_scratch_handle_, det_head.BaseDetIndex, ref_det_list,
                                              orbMatInv_temp_list, TransOrbMat_list, excitations, pair_table_list,
                                              new_ref_ratios_list);

    for (size_t cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    {
      checkOffloadStatus(offloadBLAS::batch_vector_copy(placeholder_handle, orbMatInv_rows * orbMatInv_cols, orbMatInv_list_devptr, 1,
                                      orbGradMatInv_list_devptr, 1, nw), "copy_batched_segments");

      #pragma omp target teams distribute map(to: refRatioGrad_list_ptr[:nw])
      for (uint32_t iw = 0; iw < nw; iw++)
      {
        pivot_scale_list_ptr[iw] = ValueType(-1) / refRatioGrad_list_ptr[iw][cart_axis];

        for (uint32_t i = 0; i < ParticleCount; i++)
        {
          const size_t J            = detConfigsOcc_ptr[i] - 1;
          orbVal_temp_list_ptr[iw][i] = orbGrad_list_ptr[iw][J][cart_axis];
        }
      }

      det_head.batch_rankOneColUpdate(det_head.batch_scratch_handle_, LocalRowIndex, orbMatInv_rows, pivot_scale_list,
                                      batch_resource.orbital_values_temp_deviceptr_list,
                                      batch_resource.grad_inverse_deviceptr_list);

      #pragma omp target teams distribute map(to:orbGrad_list_ptr[:nw], moveRatio_list_ptr[:nw]) \
          map(always,from:ref_det_grad_list_ptr[:nw]) \
          is_device_ptr(TransOrbMat_list_devptr)
      for (uint32_t iw = 0; iw < nw; iw++)
      {
        ref_det_grad_list_ptr[iw] = -refRatioGrad_list_ptr[iw][cart_axis] / moveRatio_list_ptr[iw];
        for (uint32_t i = 0; i < OrbitalTotal; i++)
          TransOrbMat_list_devptr[iw][i * TransOrbMat_num_cols + LocalRowIndex] = orbGrad_list_ptr[iw][i][cart_axis];
      }

      det_head.batch_fillTableMatrix_evalGradRatios(det_head.batch_scratch_handle_, det_head.BaseDetIndex,
                                                         LocalRowIndex, cart_axis, det_head.getDetCount(), ref_det_grad_list,
                                                         orbGradMatInv_list, TransOrbMat_list, excitations, Scratch_list,
                                                         pair_table_list, batch_grads);
    }

    restoreTransposedColumn(nw, OrbitalTotal, LocalRowIndex, orbMat_list_ptr, orbMat_num_cols, TransOrbMat_list_devptr,
                            TransOrbMat_num_cols);
  }

  for (size_t iw = 0; iw < nw; iw++)
  {
    MultiDetExpansion& det = (spin_block_list[iw]);
    det.moveRatio               = moveRatio_list[iw];
  }
}

void MultiDetExpansion::computeGrads(ParticleSystem& P, int iat)
{
  const int LocalRowIndex = iat - StartSlot;
  assert(LocalRowIndex >= 0 && LocalRowIndex < EndSlot - StartSlot);

  const auto& detConfigs = *expansionConfigs;
  for (size_t cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
  {
    grad_inverse         = detInverse;
    auto it          = detConfigs[BaseDetIndex].occupied_flags.begin();
    ValueType gradientRatio = 0.0;
    for (size_t i = 0; i < ParticleCount; i++)
    {
      orbVal_temp[i] = gradMat(LocalRowIndex, *it)[cart_axis];
      gradientRatio += detInverse(i, LocalRowIndex) * gradMat(LocalRowIndex, *it)[cart_axis];
      it++;
    }
    RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, LocalRowIndex, gradientRatio);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, LocalRowIndex) = gradMat(LocalRowIndex, i)[cart_axis];
    fillTableMatrix_evalGradRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                         gradientRatio, pair_ratio_matrix, cart_axis, LocalRowIndex, particle_gradient);
  }
  for (size_t i = 0; i < OrbitalTotal; i++)
    TransOrbMat(i, LocalRowIndex) = slaterMat(LocalRowIndex, i);
}

void MultiDetExpansion::computeGradsWithSpin(ParticleSystem& P, int iat)
{
  assert(P.usesSpinor() == spinor_mode_);
  const int LocalRowIndex = iat - StartSlot;
  assert(LocalRowIndex >= 0 && LocalRowIndex < EndSlot - StartSlot);

  const auto& detConfigs = *expansionConfigs;
  for (size_t cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
  {
    grad_inverse         = detInverse;
    auto it          = detConfigs[BaseDetIndex].occupied_flags.begin();
    ValueType gradientRatio = 0.0;
    for (size_t i = 0; i < ParticleCount; i++)
    {
      orbVal_temp[i] = gradMat(LocalRowIndex, *it)[cart_axis];
      gradientRatio += detInverse(i, LocalRowIndex) * gradMat(LocalRowIndex, *it)[cart_axis];
      it++;
    }
    RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, LocalRowIndex, gradientRatio);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, LocalRowIndex) = gradMat(LocalRowIndex, i)[cart_axis];
    fillTableMatrix_evalGradRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                         gradientRatio, pair_ratio_matrix, cart_axis, LocalRowIndex, particle_gradient);
  }

  grad_inverse          = detInverse;
  auto it           = detConfigs[BaseDetIndex].occupied_flags.begin();
  ValueType ratioSpinGrad = 0.0;
  for (size_t i = 0; i < ParticleCount; i++)
  {
    orbVal_temp[i] = spin_matrix(LocalRowIndex, *it);
    ratioSpinGrad += detInverse(i, LocalRowIndex) * spin_matrix(LocalRowIndex, *it);
    it++;
  }
  spin_gradient_out(BaseDetIndex, LocalRowIndex) = ratioSpinGrad;
  RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, LocalRowIndex, ratioSpinGrad);
  for (size_t i = 0; i < OrbitalTotal; i++)
    TransOrbMat(i, LocalRowIndex) = spin_matrix(LocalRowIndex, i);
  fillTableMatrix_evalOneParticleRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable, *excitPairs,
                                                         *DetSignList, pair_ratio_matrix, LocalRowIndex, spin_gradient_out);

  for (size_t i = 0; i < OrbitalTotal; i++)
    TransOrbMat(i, LocalRowIndex) = slaterMat(LocalRowIndex, i);
}

/// row LocalRowIndex of orbGradMat along cart_axis at the occupied columns, and its dot with column LocalRowIndex of Ainv
static void gatherGradAxisAndRatio(const int nw,
                                   const size_t ParticleCount,
                                   const size_t* detConfigsOcc_ptr,
                                   const int LocalRowIndex,
                                   const size_t cart_axis,
                                   MCTraits::SpatialDeriv** orbGradMat_list_ptr,
                                   const size_t orbGradMat_cols,
                                   MCTraits::ValueType** orbMatInv_list_devptr,
                                   const size_t orbMatInv_cols,
                                   MCTraits::ValueType** orbVal_temp_list_ptr,
                                   MCTraits::ValueType* ratioGrad_list_ptr,
                                   MCTraits::ValueType* pivot_scale_list_ptr)
{
  using ValueType = MCTraits::ValueType;
  #pragma omp target teams distribute  map(always, to: orbVal_temp_list_ptr[:nw]) \
      map(always, to: orbGradMat_list_ptr[:nw])
  for (uint32_t iw = 0; iw < nw; iw++)
    for (uint32_t i = 0; i < ParticleCount; i++)
    {
      size_t J                  = detConfigsOcc_ptr[i] - 1;
      orbVal_temp_list_ptr[iw][i] = orbGradMat_list_ptr[iw][LocalRowIndex * orbGradMat_cols + J][cart_axis];
    }

  #pragma omp target teams distribute is_device_ptr(orbMatInv_list_devptr) \
      map(always, from: ratioGrad_list_ptr[:nw])
  for (uint32_t iw = 0; iw < nw; iw++)
  {
    ValueType ratioGrad_local(0);
    #pragma omp parallel for reduction(+ : ratioGrad_local)
    for (uint32_t i = 0; i < ParticleCount; i++)
    {
      size_t J = detConfigsOcc_ptr[i] - 1;
      ratioGrad_local += orbMatInv_list_devptr[iw][i * orbMatInv_cols + LocalRowIndex] *
          orbGradMat_list_ptr[iw][LocalRowIndex * orbGradMat_cols + J][cart_axis];
    }
    ratioGrad_list_ptr[iw]     = -ratioGrad_local;
    pivot_scale_list_ptr[iw] = ValueType(-1) / ratioGrad_local;
  }
}

void MultiDetExpansion::batch_computeGrads(const RefListWithHead<MultiDetExpansion>& spin_block_list,
                                             const RefListWithHead<ParticleSystem>& particle_list,
                                             int iat,
                                             PageableDeviceMatrix<ValueType>& batch_grads)
{
  const int nw                      = spin_block_list.size();
  MultiDetExpansion& det_head = spin_block_list.getHead();
  const int LocalRowIndex            = iat - det_head.StartSlot;
  int placeholder_handle                  = 0;
  const size_t OrbitalTotal(det_head.OrbitalTotal);
  const size_t ParticleCount(det_head.ParticleCount);

  ScopedWallTimer timer_scope_guard(det_head.computeGrads_timer);

  RefList<StagedMatrix<ValueType>> orbGradMatInv_list, slaterInverse_list;
  RefList<StagedMatrix<SpatialDeriv>> gradMat_list;
  RefList<DeviceVector<ValueType>> orbVal_temp_list, Scratch_list;
  RefList<StagedMatrix<ValueType>> pair_table_list, TransOrbMat_list, orbMat_list;

  slaterInverse_list.reserve(nw);
  orbGradMatInv_list.reserve(nw);
  gradMat_list.reserve(nw);
  orbVal_temp_list.reserve(nw);
  pair_table_list.reserve(nw);
  TransOrbMat_list.reserve(nw);
  orbMat_list.reserve(nw);
  Scratch_list.reserve(nw);

  for (size_t iw = 0; iw < nw; iw++)
  {
    MultiDetExpansion& det = (spin_block_list[iw]);
    slaterInverse_list.push_back(det.detInverse);
    orbGradMatInv_list.push_back(det.grad_inverse);
    orbVal_temp_list.push_back(det.orbVal_temp);
    gradMat_list.push_back(det.gradMat);
    TransOrbMat_list.push_back(det.TransOrbMat);
    orbMat_list.push_back(det.slaterMat);
    pair_table_list.push_back(det.pair_ratio_matrix);
    Scratch_list.push_back(det.InvertScratch);
  }

  const auto orbMatInv_rows = slaterInverse_list[0].get().rows();
  const auto orbMatInv_cols = slaterInverse_list[0].get().cols();
  const auto TransOrbMat_cols   = TransOrbMat_list[0].get().cols();
  const auto orbMat_cols    = orbMat_list[0].get().cols();
  const auto orbGradMat_cols   = gradMat_list[0].get().cols();
  const auto orbGradMat_rows   = gradMat_list[0].get().rows();
  const auto& detConfigs   = *det_head.expansionConfigs;

  auto& batch_resource      = det_head.batch_scratch_handle_.fetchResource();
  auto& ratioGrad_list = batch_resource.moveRatio_list;
  ratioGrad_list.resize(nw);
  auto* ratioGrad_list_ptr = ratioGrad_list.data();

  auto& pivot_scale_list = batch_resource.pivot_scale_list;
  pivot_scale_list.resize(nw);
  auto* pivot_scale_list_ptr = pivot_scale_list.data();

  auto* orbMatInv_list_devptr  = batch_resource.inverse_deviceptr_list.offload_pointer();
  auto* orbGradMatInv_list_devptr = batch_resource.grad_inverse_deviceptr_list.offload_pointer();
  auto* TransOrbMat_list_devptr    = batch_resource.transposed_deviceptr_list.data();
  auto* orbMat_list_ptr        = batch_resource.value_matrix_deviceptr_list.data();
  auto* orbVal_temp_list_ptr   = batch_resource.orbital_values_temp_deviceptr_list.data();
  auto* orbGradMat_list_ptr       = batch_resource.grad_matrix_deviceptr_list.data();
  auto* detConfigsOcc_ptr   = det_head.base_det_occup->data();
  const ExcitationTables excitations{*det_head.detTable, *det_head.packedRecords, *det_head.excitPairs, *det_head.DetSignList};

  {
    for (size_t cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    {
      checkOffloadStatus(offloadBLAS::batch_vector_copy(placeholder_handle, orbMatInv_rows * orbMatInv_cols, orbMatInv_list_devptr,
                                                        1, orbGradMatInv_list_devptr, 1, nw),
                         "copy_batched_segments");

      gatherGradAxisAndRatio(nw, ParticleCount, detConfigsOcc_ptr, LocalRowIndex, cart_axis, orbGradMat_list_ptr,
                             orbGradMat_cols, orbMatInv_list_devptr, orbMatInv_cols, orbVal_temp_list_ptr, ratioGrad_list_ptr,
                             pivot_scale_list_ptr);

      det_head.batch_rankOneColUpdate(det_head.batch_scratch_handle_, LocalRowIndex, orbMatInv_rows, pivot_scale_list,
                                      batch_resource.orbital_values_temp_deviceptr_list,
                                      batch_resource.grad_inverse_deviceptr_list);

      #pragma omp target teams distribute parallel for collapse(2) map(to:orbGradMat_list_ptr[:nw]) \
          map(always, to: TransOrbMat_list_devptr[:nw])
      for (uint32_t iw = 0; iw < nw; iw++)
        for (uint32_t i = 0; i < OrbitalTotal; i++)
          TransOrbMat_list_devptr[iw][i * TransOrbMat_cols + LocalRowIndex] =
              orbGradMat_list_ptr[iw][orbGradMat_cols * LocalRowIndex + i][cart_axis];


      det_head.batch_fillTableMatrix_evalGradRatios(det_head.batch_scratch_handle_, det_head.BaseDetIndex,
                                                         LocalRowIndex, cart_axis, det_head.getDetCount(), ratioGrad_list,
                                                         orbGradMatInv_list, TransOrbMat_list, excitations, Scratch_list,
                                                         pair_table_list, batch_grads);
    }

    #pragma omp target teams distribute parallel for collapse(2) map(from:TransOrbMat_list_devptr[:nw]) \
        map(always,to:orbMat_list_ptr[:nw])
    for (uint32_t iw = 0; iw < nw; iw++)
      for (uint32_t i = 0; i < OrbitalTotal; i++)
        TransOrbMat_list_devptr[iw][i * TransOrbMat_cols + LocalRowIndex] = orbMat_list_ptr[iw][i + orbMat_cols * LocalRowIndex];
  }
}

void MultiDetExpansion::batch_refreshRatios_generic(int excitation_order,
                                                    const size_t det_base_index,
                                                    const size_t excit_data_base,
                                                    LuDetWorkspace<ValueType>& det_evaluator,
                                                    const DeviceVector<int>& data,
                                                    const DeviceVector<WorkFloatType>& sign,
                                                    const RefList<StagedMatrix<ValueType>>& pair_table_list,
                                                    const RefList<DeviceVector<ValueType>>& ratio_vec_list) const
{
  const size_t nw = ratio_vec_list.size();
  const int* it2  = data.data() + excit_data_base;
  for (size_t iw = 0; iw < nw; iw++)
    for (size_t count = 0; count < (*dets_per_rank_)[excitation_order]; ++count)
    {
      size_t det_index                 = det_base_index + count;
      ratio_vec_list[iw].get()[det_index] = sign[det_index] * ratio_vec_list[iw].get()[0] *
          det_evaluator.tally_synced_table(pair_table_list[iw].get(), it2 + 1 + count * (3 * excitation_order + 1), excitation_order);
    }
}

void MultiDetExpansion::batch_refreshRatios_det0(const DeviceVector<ValueType*>& ratio_out_deviceptr_list,
                                                 const DeviceVector<ValueType>& ref_det_list) const
{
  ScopedWallTimer timer_scope_guard(refreshRatios_timer);

  const size_t nw           = ratio_out_deviceptr_list.size();
  auto* ratio_out_list_ptr     = ratio_out_deviceptr_list.data();
  const auto* ref_det_list_ptr = ref_det_list.data();

  #pragma omp target teams distribute parallel for map(always, to: ref_det_list_ptr[:nw])
  for (uint32_t iw = 0; iw < nw; iw++)
  {
    // the reference ratio leads the ratio list of every walker
    ValueType* walker_ratios = ratio_out_list_ptr[iw];
    walker_ratios[0]         = ref_det_list_ptr[iw];
  }
}

template<unsigned EXCITATION_DEPTH>
void MultiDetExpansion::batch_refreshRatios(const DeviceVector<ValueType*>& ratio_out_deviceptr_list,
                                            const DeviceVector<ValueType*>& pair_table_deviceptr_list,
                                            const size_t pair_table_width,
                                            const DeviceVector<int>& packed_records,
                                            const size_t det_base_index,
                                            const size_t record_base) const
{
  const size_t nw        = ratio_out_deviceptr_list.size();
  const size_t ext_det_count  = (*dets_per_rank_)[EXCITATION_DEPTH];

  ScopedWallTimer timer_scope_guard(refreshRatios_timer);

  auto* ratio_out_list_ptr             = ratio_out_deviceptr_list.data();
  const int* record_ptr                 = packed_records.data();
  const auto* pair_table_list_ptr = pair_table_deviceptr_list.data();

  #pragma omp target teams distribute parallel for collapse(2)
  for (uint32_t count = 0; count < ext_det_count; ++count)
    for (uint32_t iw = 0; iw < nw; iw++)
    {
      const int* fields = record_ptr + record_base + count;
      const int lead    = fields[0];
      ValueType minor[EXCITATION_DEPTH * EXCITATION_DEPTH];
      for (unsigned a = 0; a < EXCITATION_DEPTH; a++)
      {
        const int col              = a == 0 && lead < 0 ? ~lead : fields[a * ext_det_count];
        const ValueType* table_row = pair_table_list_ptr[iw] + col * pair_table_width;
        for (unsigned i = 0; i < EXCITATION_DEPTH; i++)
          minor[i * EXCITATION_DEPTH + a] = -table_row[fields[(EXCITATION_DEPTH + i) * ext_det_count]];
      }
      ratio_out_list_ptr[iw][det_base_index + count] = (lead < 0 ? WorkFloatType(-1) : WorkFloatType(1)) *
          ratio_out_list_ptr[iw][0] * minorDeterminant<EXCITATION_DEPTH>(minor);
    }
}

void MultiDetExpansion::batch_rankOneColUpdate(MultiDetBatchResource& batch_resource,
                                               const int move_col,
                                               const size_t orbMatInv_rows,
                                               const DeviceVector<ValueType>& pivot_scale_list,
                                               const DeviceVector<ValueType*>& orbital_values_deviceptr_list,
                                               const DeviceVector<ValueType*>& inverse_deviceptr_list) const
{
  ScopedWallTimer timer_scope_guard(inverse_update_timer);

  constexpr ValueType cunit(1);

  const size_t nw = pivot_scale_list.size();

  ValueType* zero_ptr      = batch_resource.zero_vec.offload_pointer();
  ValueType* one_ptr       = batch_resource.one_vec.offload_pointer();

  int placeholder_handle = 0;

  auto* orbVal_list_devptr         = orbital_values_deviceptr_list.offload_pointer();
  auto* orbMatInv_list_devptr      = inverse_deviceptr_list.offload_pointer();
  auto* scratchCol_list_ptr          = batch_resource.update_scratch_a_deviceptr_list.offload_pointer();
  auto* scratchRow_list_ptr          = batch_resource.update_scratch_b_deviceptr_list.offload_pointer();
  auto* pivot_scale_list_devptr = pivot_scale_list.offload_pointer();

  checkOffloadStatus(offloadBLAS::batch_matvec(placeholder_handle, 'N', orbMatInv_rows, orbMatInv_rows, pivot_scale_list_devptr,
                                               orbMatInv_list_devptr, orbMatInv_rows, orbVal_list_devptr, 1, zero_ptr,
                                               scratchCol_list_ptr, 1, nw),
                     "batch_matvec");

  #pragma omp target teams distribute parallel for is_device_ptr(scratchCol_list_ptr, pivot_scale_list_devptr)
  for (uint32_t iw = 0; iw < nw; iw++)
    scratchCol_list_ptr[iw][move_col] = -cunit - pivot_scale_list_devptr[iw];

  checkOffloadStatus(offloadBLAS::copy_batched_segments(placeholder_handle, orbMatInv_rows, orbMatInv_list_devptr, move_col,
                                                        orbMatInv_rows, scratchRow_list_ptr, 0, 1, nw),
                     "copy_batched_segments");

  checkOffloadStatus(offloadBLAS::batch_rank1_update(placeholder_handle, orbMatInv_rows, orbMatInv_rows, one_ptr,
                                                     scratchCol_list_ptr, 1, scratchRow_list_ptr, 1, orbMatInv_list_devptr,
                                                     orbMatInv_rows, nw),
                     "batch_rank1_update");
}

}
