

#include "MultiDetExpansion.h"
#include "MCWaveFunctions/Determinantal/occ_config.h"
#ifndef MC_COMPLEX
#include "MCWaveFunctions/OrbitalSets/RotatedOrbitals.h"
#endif
#include "Transport/MpiContext.h"
#include "MathKernels/InvDetKernels.h"
#include "CPU/BLAS.hpp"
#include "OmpDevice/offloadBLAS.hpp"
#include "MathKernels/DenseMatOps.h"
#include <algorithm>
#include <numeric>
#include <vector>


namespace simlib
{
void MultiDetExpansion::sortAndTabulateDets(const int base_det_id,
                                          const std::vector<occ_config>& input_configs,
                                          const std::vector<size_t>& config_node_unsorted,
                                          std::vector<size_t>& config_node_sorted)
{
  auto& ref                        = input_configs[base_det_id];
  auto& sorted_configs          = *expansionConfigs;
  auto& data                       = *detTable;
  auto& index_pairs                      = *excitPairs;
  auto& sign                       = *DetSignList;
  auto& dets_per_rank = *dets_per_rank_;

  const size_t nci = input_configs.size();
  std::vector<std::pair<int, int>> local_pair_list;

  size_t peak_excitation_level = 0;
  std::vector<size_t> pos(ParticleCount);
  std::vector<size_t> ocp(ParticleCount);
  std::vector<size_t> uno(ParticleCount);
  std::map<int, std::vector<int>> excitDataMap;
  std::map<int, std::vector<int>> excitIndexMap;
  std::vector<WorkFloatType> raw_signs(nci, 0);
  for (size_t i = 0; i < nci; i++)
  {
    size_t nex;
    raw_signs[i] = ref.excitationSign(input_configs[i], nex, pos, ocp, uno);
    peak_excitation_level     = std::max(nex, peak_excitation_level);
    excitDataMap[nex].push_back(nex);
    excitIndexMap[nex].push_back(i);
    for (int k = 0; k < nex; k++)
      excitDataMap[nex].push_back(pos[k]);
    for (int k = 0; k < nex; k++)
      excitDataMap[nex].push_back(uno[k]);
    for (int k = 0; k < nex; k++)
      excitDataMap[nex].push_back(ocp[k]);
    for (int k1 = 0; k1 < nex; k1++)
      for (int k2 = 0; k2 < nex; k2++)
      {
        std::pair<int, int> workspace_buf(pos[k1], uno[k2]);
        if (find(local_pair_list.begin(), local_pair_list.end(), workspace_buf) == local_pair_list.end())
          local_pair_list.push_back(workspace_buf);
      }
  }
  index_pairs.resize(local_pair_list.size());
  int* first  = index_pairs.data(0);
  int* second = index_pairs.data(1);

  for (size_t i = 0; i < local_pair_list.size(); i++)
  {
    first[i]  = local_pair_list[i].first;
    second[i] = local_pair_list[i].second;
  }


  run_log() << "Number of terms in pairs array: " << index_pairs.size() << std::endl;
  dets_per_rank.resize(peak_excitation_level + 1, 0);
  std::vector<size_t> sorted_to_orig;
  std::vector<size_t> input_to_sorted(nci, 0);

  std::vector<int> flat_det_data;
  flat_det_data.clear();
  data.clear();

  for (const auto& [nex, input_det_indices] : excitIndexMap)
  {
    flat_det_data.insert(flat_det_data.end(), excitDataMap[nex].begin(), excitDataMap[nex].end());
    sorted_to_orig.insert(sorted_to_orig.end(), input_det_indices.begin(), input_det_indices.end());
    dets_per_rank[nex] = input_det_indices.size();
  }
  data.resize(flat_det_data.size());
  for (size_t i = 0; i < flat_det_data.size(); i++)
    data[i] = flat_det_data[i];

  assert(sorted_to_orig.size() == nci);

  auto& packed = *packedRecords;
  packed.clear();
  {
    std::vector<int> packed_host;
    size_t rank_base = 0;
    for (const auto& [nex, input_det_indices] : excitIndexMap)
    {
      const size_t rank_count = input_det_indices.size();
      const auto& records     = excitDataMap[nex];
      packed_host.resize(rank_base + 2 * nex * rank_count);
      for (size_t idet = 0; idet < rank_count; idet++)
      {
        const int* record = records.data() + idet * (3 * nex + 1) + 1;
        for (int k = 0; k < nex; k++)
        {
          packed_host[rank_base + k * rank_count + idet]         = record[nex + k];
          packed_host[rank_base + (nex + k) * rank_count + idet] = record[k];
        }
        if (nex > 0 && raw_signs[input_det_indices[idet]] < 0)
          packed_host[rank_base + idet] = ~packed_host[rank_base + idet];
      }
      rank_base = packed_host.size();
    }
    packed.resize(packed_host.size());
    std::copy(packed_host.begin(), packed_host.end(), packed.begin());
  }

  sorted_configs.resize(nci);
  sign.resize(nci);
  for (size_t i = 0; i < nci; i++)
  {
    input_to_sorted[sorted_to_orig[i]] = i;
    sorted_configs[i]              = input_configs[sorted_to_orig[i]];
    sign[i]                           = raw_signs[sorted_to_orig[i]];
  }

  auto& base_det_occup_ref(*base_det_occup);
  base_det_occup_ref.resize(ParticleCount);
  for (size_t i = 0; i < ParticleCount; i++)
    base_det_occup_ref[i] = input_configs[base_det_id].occupied_flags[i] + 1;

  {
    ScopedWallTimer timer_scope_guard(toDevice_timer);
    index_pairs.syncToDevice();
    packed.syncToDevice();
    base_det_occup_ref.syncToDevice();
  }
  config_node_sorted.resize(config_node_unsorted.size());
  for (int i = 0; i < config_node_unsorted.size(); i++)
    config_node_sorted[i] = input_to_sorted[config_node_unsorted[i]];


  resize();
}

MultiDetExpansion::MultiDetExpansion(const MultiDetExpansion& s)
    : ScopeMode(s.ScopeMode),
      matrix_invert_timer(s.matrix_invert_timer),
      fillTable_timer(s.fillTable_timer),
      tableToRatios_timer(s.tableToRatios_timer),
      walker_eval_timer(s.walker_eval_timer),
      evalOrbVal_timer(s.evalOrbVal_timer),
      evalOrbVdl_timer(s.evalOrbVdl_timer),
      inverse_update_timer(s.inverse_update_timer),
      evalRatios_timer(s.evalRatios_timer),
      evalGradRatios_timer(s.evalGradRatios_timer),
      refreshRatios_timer(s.refreshRatios_timer),
      detRatioParticleMove_timer(s.detRatioParticleMove_timer),
      computeDetsAndGradsForParticleMove_timer(s.computeDetsAndGradsForParticleMove_timer),
      computeGrads_timer(s.computeGrads_timer),
      device_timer(s.device_timer),
      toDevice_timer(s.toDevice_timer),
      toHost_timer(s.toHost_timer),
      index_to_elecs(s.index_to_elecs),
      Phi(s.Phi->makeReplica()),
      OrbitalTotal(Phi->getOrbitalExtent()),
      StartSlot(s.StartSlot),
      ParticleCount(s.ParticleCount),
      EndSlot(s.EndSlot),
      expansionConfigs(s.expansionConfigs),
      base_det_occup(s.base_det_occup),
      spinor_mode_(s.spinor_mode_),
      detTable(s.detTable),
      packedRecords(s.packedRecords),
      excitPairs(s.excitPairs),
      DetSignList(s.DetSignList),
      dets_per_rank_(s.dets_per_rank_)
{ resize(); }

MultiDetExpansion::MultiDetExpansion(std::unique_ptr<ORBITALSet>&& spos, bool spinor_flag, int first, int nel)
    : matrix_invert_timer(allocGlobalTimer(impl_type_name_ + "::invertRefDet")),
      fillTable_timer(allocGlobalTimer(impl_type_name_ + "::buildTable")),
      tableToRatios_timer(allocGlobalTimer(impl_type_name_ + "::table2ratios")),
      walker_eval_timer(allocGlobalTimer(impl_type_name_ + "::evalWalker")),
      evalOrbVal_timer(allocGlobalTimer(impl_type_name_ + "::evalOrbValue")),
      evalOrbVdl_timer(allocGlobalTimer(impl_type_name_ + "::evalOrbVGL")),
      inverse_update_timer(allocGlobalTimer(impl_type_name_ + "::updateRefDetInv")),
      evalRatios_timer(allocGlobalTimer(impl_type_name_ + "::calcRatios")),
      evalGradRatios_timer(allocGlobalTimer(impl_type_name_ + "::calcGradRatios")),
      refreshRatios_timer(allocGlobalTimer(impl_type_name_ + "::updateRatios")),
      detRatioParticleMove_timer(allocGlobalTimer(impl_type_name_ + "::evaluateDet")),
      computeDetsAndGradsForParticleMove_timer(allocGlobalTimer(impl_type_name_ + "::evaluateDetAndGrad")),
      computeGrads_timer(allocGlobalTimer(impl_type_name_ + "::valueAndGradient")),
      device_timer(allocGlobalTimer(impl_type_name_ + "::offload")),
      toDevice_timer(allocGlobalTimer(impl_type_name_ + "::transferH2D")),
      toHost_timer(allocGlobalTimer(impl_type_name_ + "::transferD2H")),
      Phi(std::move(spos)),
      OrbitalTotal(Phi->getOrbitalExtent()),
      StartSlot(first),
      ParticleCount(nel),
      EndSlot(first + nel),
      spinor_mode_(spinor_flag)
{
  expansionConfigs                = std::make_shared<std::vector<occ_config>>();
  base_det_occup                = std::make_shared<DeviceVector<size_t>>();
  detTable                     = std::make_shared<DeviceVector<int>>();
  packedRecords                = std::make_shared<DeviceVector<int>>();
  excitPairs                 = std::make_shared<SoaStorage<int, 2, PageLockedMappedAllocator<int>>>();
  DetSignList                    = std::make_shared<DeviceVector<WorkFloatType>>();
  dets_per_rank_ = std::make_shared<std::vector<int>>();
}

void MultiDetExpansion::commitMove(ParticleSystem& P, int iat, bool allow_delayed_update)
{
  const int LocalRowIndex = iat - StartSlot;
  assert(LocalRowIndex >= 0 && LocalRowIndex < EndSlot - StartSlot);
  assert(P.usesSpinor() == spinor_mode_);
  if (moveRatio == ValueType(0))
  {
    std::ostringstream msg;
    msg << "MultiDetExpansion::commitMove moveRatio is " << moveRatio << "! Report a bug." << std::endl;
    throw std::runtime_error(msg.str());
  }
  base_log_psi_ += valueToLogPsi(moveRatio);
  moveRatio = ValueType(1);
  switch (ScopeMode)
  {
  case SINGLE_MOVE_RATIO:
    detInverse = orbMatInv_temp;
    for (int i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, LocalRowIndex) = orbitalVec[i];
    std::copy(orbitalVec.begin(), orbitalVec.end(), slaterMat[iat - StartSlot]);
    std::copy(new_base_det_ratios_.begin(), new_base_det_ratios_.end(), base_det_ratios_.begin());
    {
      ScopedWallTimer timer_scope_guard(toDevice_timer);
      base_det_ratios_.syncToDevice();
      TransOrbMat.syncToDevice();
      detInverse.syncToDevice();
      slaterMat.syncToDevice();
      gradMat.syncToDevice();
    }
    break;
  case SINGLE_MOVE_PARTIAL:
    detInverse = orbMatInv_temp;
    for (int i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, LocalRowIndex) = orbitalVec[i];
    std::copy(new_base_det_ratios_.begin(), new_base_det_ratios_.end(), base_det_ratios_.begin());
    std::copy(orbitalVec.begin(), orbitalVec.end(), slaterMat[LocalRowIndex]);
    std::copy(gradVec.begin(), gradVec.end(), gradMat[LocalRowIndex]);
    std::copy(laplacianVec.begin(), laplacianVec.end(), laplacianMat[LocalRowIndex]);
    {
      ScopedWallTimer timer_scope_guard(toDevice_timer);
      base_det_ratios_.syncToDevice();
      TransOrbMat.syncToDevice();
      detInverse.syncToDevice();
      slaterMat.syncToDevice();
      gradMat.syncToDevice();
    }
    if (spinor_mode_)
      std::copy(spinDerivVec.begin(), spinDerivVec.end(), spin_matrix[LocalRowIndex]);
    break;
  default:
    detInverse = orbMatInv_temp;
    for (int i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, LocalRowIndex) = orbitalVec[i];

    std::copy(new_base_det_ratios_.begin(), new_base_det_ratios_.end(), base_det_ratios_.begin());
    std::copy(new_grad_ratios.begin(), new_grad_ratios.end(), particle_gradient.begin());
    std::copy(new_lapl_ratios.begin(), new_lapl_ratios.end(), lapl_ratios.begin());
    std::copy(orbitalVec.begin(), orbitalVec.end(), slaterMat[LocalRowIndex]);
    std::copy(gradVec.begin(), gradVec.end(), gradMat[LocalRowIndex]);
    std::copy(laplacianVec.begin(), laplacianVec.end(), laplacianMat[LocalRowIndex]);
    {
      ScopedWallTimer timer_scope_guard(toDevice_timer);
      base_det_ratios_.syncToDevice();
      TransOrbMat.syncToDevice();
      detInverse.syncToDevice();
      slaterMat.syncToDevice();
      gradMat.syncToDevice();
    }
    if (spinor_mode_)
    {
      std::copy(new_spin_ratios.begin(), new_spin_ratios.end(), spin_gradient_out.begin());
      std::copy(spinDerivVec.begin(), spinDerivVec.end(), spin_matrix[LocalRowIndex]);
    }
    break;
  }
}

void MultiDetExpansion::revertMove(int iat)
{
  const int LocalRowIndex = iat - StartSlot;
  assert(LocalRowIndex >= 0 && LocalRowIndex < EndSlot - StartSlot);
  orbMatInv_temp = detInverse;
  for (int i = 0; i < OrbitalTotal; i++)
    TransOrbMat(i, LocalRowIndex) = slaterMat(LocalRowIndex, i);
  {
    ScopedWallTimer timer_scope_guard(toDevice_timer);
    TransOrbMat.syncToDevice();
  }
  moveRatio = ValueType(1);
}

void MultiDetExpansion::batch_commitOrRevertMove(const RefListWithHead<MultiDetExpansion>& component_ref_list,
                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                 int iat,
                                                 const std::vector<bool>& accepted_flags)
{
  const int nw = component_ref_list.size();
  assert(accepted_flags.size() == nw);
  const int accepted_tally = std::count(accepted_flags.begin(), accepted_flags.end(), true);
  const int num_rejected = nw - accepted_tally;

  std::vector<int> all_walkers(nw);
  std::iota(all_walkers.begin(), all_walkers.end(), 0);
  std::vector<int> accepted_walkers(accepted_tally);
  std::vector<int> rejected_walkers(num_rejected);
  std::partition_copy(all_walkers.begin(), all_walkers.end(), accepted_walkers.begin(), rejected_walkers.begin(),
                      [&accepted_flags](const int iw) { return accepted_flags[iw]; });

  MultiDetExpansion& wfc_head = component_ref_list.getHead();
  ParticleSystem& p_head             = particle_sets.getHead();
  const int det_count                    = wfc_head.getDetCount();
  const int orbital_total                    = wfc_head.OrbitalTotal;
  const int nel                     = wfc_head.ParticleCount;
  auto& batch_resource                      = wfc_head.batch_scratch_handle_.fetchResource();

  const int LocalRowIndex = iat - wfc_head.StartSlot;
  assert(LocalRowIndex >= 0 && LocalRowIndex < wfc_head.EndSlot - wfc_head.StartSlot);
  assert(p_head.usesSpinor() == wfc_head.spinor_mode_);
  int handle = 0;
  const auto zero_ratio_walker =
      std::find_if(accepted_walkers.begin(), accepted_walkers.end(), [&component_ref_list](const int iw) {
        return component_ref_list.getDowncastElement<MultiDetExpansion>(iw).moveRatio == ValueType(0);
      });
  if (zero_ratio_walker != accepted_walkers.end())
  {
    auto& wfc = component_ref_list.getDowncastElement<MultiDetExpansion>(*zero_ratio_walker);
    std::ostringstream msg;
    msg << "MultiDetExpansion::commitMove moveRatio is " << wfc.moveRatio << " for walker " << *zero_ratio_walker
        << "! Report a bug." << std::endl;
    throw std::runtime_error(msg.str());
  }

  for (auto& accepted_walker : accepted_walkers)
  {
    auto& wfc = component_ref_list.getDowncastElement<MultiDetExpansion>(accepted_walker);
    wfc.base_log_psi_ += valueToLogPsi(wfc.moveRatio);
    wfc.moveRatio = ValueType(1);
  }

  auto commit_value_rows = [&](MultiDetExpansion& wfc) {
    BLAS::copy(nel * nel, wfc.orbMatInv_temp.data(), 1, wfc.detInverse.data(), 1);
    BLAS::copy(orbital_total, wfc.orbitalVec.data(), 1, wfc.TransOrbMat.data() + LocalRowIndex, nel);
    BLAS::copy(orbital_total, wfc.orbitalVec.data(), 1, wfc.slaterMat.data() + LocalRowIndex * orbital_total, 1);
    BLAS::copy(det_count, wfc.new_base_det_ratios_.data(), 1, wfc.base_det_ratios_.data(), 1);
  };

  switch (wfc_head.ScopeMode)
  {
  case SINGLE_MOVE_RATIO:
    {
      for (const int accepted_walker : accepted_walkers)
      {
        auto& wfc = component_ref_list.getDowncastElement<MultiDetExpansion>(accepted_walker);
        commit_value_rows(wfc);
      }
    }
    break;

  case SINGLE_MOVE_PARTIAL:
    {
      for (const int accepted_walker : accepted_walkers)
      {
        auto& wfc = component_ref_list.getDowncastElement<MultiDetExpansion>(accepted_walker);
        commit_value_rows(wfc);
        BLAS::copy(orbital_total * DIM, wfc.gradVec.data()->data(), 1,
                   wfc.gradMat.data()->data() + LocalRowIndex * orbital_total * DIM, 1);
        BLAS::copy(orbital_total, wfc.laplacianVec.data(), 1, wfc.laplacianMat.data() + LocalRowIndex * orbital_total, 1);
        if (wfc_head.spinor_mode_)
          BLAS::copy(orbital_total, wfc.spinDerivVec.data(), 1, wfc.spin_matrix.data() + LocalRowIndex * orbital_total, 1);
      }
    }
    break;

  default:
    {
      for (const int accepted_walker : accepted_walkers)
      {
        auto& wfc = component_ref_list.getDowncastElement<MultiDetExpansion>(accepted_walker);
        commit_value_rows(wfc);
        BLAS::copy(orbital_total * DIM, wfc.gradVec.data()->data(), 1,
                   wfc.gradMat.data()->data() + LocalRowIndex * orbital_total * DIM, 1);
        BLAS::copy(orbital_total, wfc.laplacianVec.data(), 1, wfc.laplacianMat.data() + LocalRowIndex * orbital_total, 1);
        BLAS::copy(det_count * nel * DIM, wfc.new_grad_ratios.data()->data(), 1, wfc.particle_gradient.data()->data(), 1);
        BLAS::copy(det_count * nel, wfc.new_lapl_ratios.data(), 1, wfc.lapl_ratios.data(), 1);
        if (wfc_head.spinor_mode_)
        {
          BLAS::copy(orbital_total, wfc.spinDerivVec.data(), 1, wfc.spin_matrix.data() + LocalRowIndex * orbital_total, 1);
          BLAS::copy(det_count * nel, wfc.new_spin_ratios.data(), 1, wfc.spin_gradient_out.data(), 1);
        }
      }
    }
    break;
  }

  for (auto& accepted_walker : accepted_walkers)
  {
    auto& wfc = component_ref_list.getDowncastElement<MultiDetExpansion>(accepted_walker);
    wfc.base_det_ratios_.syncToDevice();
    wfc.TransOrbMat.syncToDevice();
    wfc.detInverse.syncToDevice();
    wfc.slaterMat.syncToDevice();
    wfc.gradMat.syncToDevice();
  }

  for (const int rejected_walker : rejected_walkers)
  {
    auto& wfc = component_ref_list.getDowncastElement<MultiDetExpansion>(rejected_walker);
    BLAS::copy(nel * nel, wfc.detInverse.data(), 1, wfc.orbMatInv_temp.data(), 1);
    BLAS::copy(orbital_total, wfc.slaterMat.data() + LocalRowIndex * orbital_total, 1, wfc.TransOrbMat.data() + LocalRowIndex, nel);
  }

  for (auto& rejected_walker : rejected_walkers)
  {
    auto& wfc    = component_ref_list.getDowncastElement<MultiDetExpansion>(rejected_walker);
    wfc.moveRatio = ValueType(1);
    wfc.TransOrbMat.syncToDevice();
  }
}

MultiDetExpansion::LogPsiValue MultiDetExpansion::packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute)
{
  assert(P.usesSpinor() == spinor_mode_);
  if (spinor_mode_)
    refreshForWalkerMoveWithSpin(P, (fullrecompute || ScopeMode == SINGLE_MOVE_RATIO));
  else
    refreshForWalkerMove(P, (fullrecompute || ScopeMode == SINGLE_MOVE_RATIO));
  buf.put(slaterMat.head_ptr(), slaterMat.tail_ptr());
  buf.put(GradMatrixBegin, GradMatrixEnd);
  buf.put(laplacianMat.head_ptr(), laplacianMat.tail_ptr());
  buf.put(detInverse.head_ptr(), detInverse.tail_ptr());
  buf.put(base_log_psi_);
  buf.put(base_det_ratios_.head_ptr(), base_det_ratios_.tail_ptr());
  buf.put(GradRatiosBegin, GradRatiosEnd);
  buf.put(lapl_ratios.head_ptr(), lapl_ratios.tail_ptr());
  if (spinor_mode_)
  {
    buf.put(spin_matrix.head_ptr(), spin_matrix.tail_ptr());
    buf.put(spin_gradient_out.head_ptr(), spin_gradient_out.tail_ptr());
  }
  return 1.0;
}

void MultiDetExpansion::readStateFromBuffer(ParticleSystem& P, StateBufferType& buf)
{
  assert(P.usesSpinor() == spinor_mode_);
  buf.get(slaterMat.head_ptr(), slaterMat.tail_ptr());
  buf.get(GradMatrixBegin, GradMatrixEnd);
  buf.get(laplacianMat.head_ptr(), laplacianMat.tail_ptr());
  buf.get(detInverse.head_ptr(), detInverse.tail_ptr());
  buf.get(base_log_psi_);
  buf.get(base_det_ratios_.head_ptr(), base_det_ratios_.tail_ptr());
  buf.get(GradRatiosBegin, GradRatiosEnd);
  buf.get(lapl_ratios.head_ptr(), lapl_ratios.tail_ptr());
  if (spinor_mode_)
  {
    buf.get(spin_matrix.head_ptr(), spin_matrix.tail_ptr());
    buf.get(spin_gradient_out.head_ptr(), spin_gradient_out.tail_ptr());
  }
  orbMatInv_temp = detInverse;
  int n1       = slaterMat.extent(0);
  int n2       = slaterMat.extent(1);
  for (int i = 0; i < n1; i++)
    for (int j = 0; j < n2; j++)
      TransOrbMat(j, i) = slaterMat(i, j);
}

void MultiDetExpansion::refreshForWalkerMove(const ParticleSystem& P, bool recomputeAll)
{
  ScopedWallTimer timer_scope_guard(walker_eval_timer);
  if (recomputeAll)
  {
    Table2D<ValueType> value_matrix_host_view(slaterMat.data(), slaterMat.rows(), slaterMat.cols());
    Table2D<SpatialDeriv> grad_matrix_host_view(gradMat.data(), gradMat.rows(), gradMat.cols());
    Table2D<ValueType> lapl_matrix_host_view(laplacianMat.data(), laplacianMat.rows(), laplacianMat.cols());
    Phi->evaluate_by_particle(P, StartSlot, EndSlot, value_matrix_host_view, grad_matrix_host_view, lapl_matrix_host_view);
    {
      ScopedWallTimer timer_scope_guard(toDevice_timer);
      slaterMat.syncToDevice();
      gradMat.syncToDevice();
    }
  }


  const auto& detConfigs = *expansionConfigs;

  {
    ScopedWallTimer timer_scope_guard(matrix_invert_timer);
    auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
    for (size_t i = 0; i < ParticleCount; i++)
    {
      for (size_t j = 0; j < ParticleCount; j++)
        detInverse(j, i) = slaterMat(j, *it);
      it++;
    }

    for (size_t i = 0; i < ParticleCount; i++)
      for (size_t j = 0; j < OrbitalTotal; j++)
        TransOrbMat(j, i) = slaterMat(i, j);

    std::complex<WorkFloatType> baseLogPsi;
    InvertAndLogDet(detInverse.data(), ParticleCount, ParticleCount, InvertScratch.data(), LuPivots.data(), baseLogPsi);
    base_log_psi_ = baseLogPsi;
  }

  const WorkFloatType base_sign = (*DetSignList)[BaseDetIndex];
  fillTableMatrix_evalRatios(BaseDetIndex, detInverse, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                   pair_ratio_matrix, base_det_ratios_);


  for (size_t iat = 0; iat < ParticleCount; iat++)
  {
    auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
    SpatialDeriv ratioGradAccum;
    ValueType laplRatioSum = 0.0;
    for (size_t i = 0; i < ParticleCount; i++)
    {
      ratioGradAccum += detInverse(i, iat) * gradMat(iat, *it);
      laplRatioSum += detInverse(i, iat) * laplacianMat(iat, *it);
      it++;
    }
    lapl_ratios(BaseDetIndex, iat) = laplRatioSum;
    for (size_t cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    {
      grad_inverse = detInverse;
      it       = detConfigs[BaseDetIndex].occupied_flags.begin();
      for (size_t i = 0; i < ParticleCount; i++)
        orbVal_temp[i] = gradMat(iat, *(it++))[cart_axis];
      RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, iat, ratioGradAccum[cart_axis]);
      for (size_t i = 0; i < OrbitalTotal; i++)
        TransOrbMat(i, iat) = gradMat(iat, i)[cart_axis];
      fillTableMatrix_evalGradRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                           ratioGradAccum[cart_axis], pair_ratio_matrix, cart_axis, iat, particle_gradient);
    }
    grad_inverse = detInverse;
    it       = detConfigs[BaseDetIndex].occupied_flags.begin();
    for (size_t i = 0; i < ParticleCount; i++)
      orbVal_temp[i] = laplacianMat(iat, *(it++));
    RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, iat, laplRatioSum);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, iat) = laplacianMat(iat, i);
    fillTableMatrix_evalOneParticleRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable,
                                                           *excitPairs, *DetSignList, pair_ratio_matrix, iat, lapl_ratios);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, iat) = slaterMat(iat, i);
  }

  {
    ScopedWallTimer timer_scope_guard(toDevice_timer);
    base_det_ratios_.syncToDevice();
    detInverse.syncToDevice();
    TransOrbMat.syncToDevice();
  }

  orbMatInv_temp = detInverse;
}

void MultiDetExpansion::refreshForWalkerMoveWithSpin(const ParticleSystem& P, bool recomputeAll)
{
  ScopedWallTimer timer_scope_guard(walker_eval_timer);
  if (recomputeAll)
  {
    Table2D<ValueType> value_matrix_host_view(slaterMat.data(), slaterMat.rows(), slaterMat.cols());
    Table2D<SpatialDeriv> grad_matrix_host_view(gradMat.data(), gradMat.rows(), gradMat.cols());
    Table2D<ValueType> lapl_matrix_host_view(laplacianMat.data(), laplacianMat.rows(), laplacianMat.cols());
    Phi->evaluate_spin_logdet_untransposed(P, StartSlot, EndSlot, value_matrix_host_view, grad_matrix_host_view, lapl_matrix_host_view,
                                   spin_matrix);
    {
      ScopedWallTimer timer_scope_guard(toDevice_timer);
      slaterMat.syncToDevice();
      gradMat.syncToDevice();
    }
  }


  const auto& detConfigs = *expansionConfigs;
  std::complex<WorkFloatType> baseLogPsi;

  {
    ScopedWallTimer timer_scope_guard(matrix_invert_timer);
    auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
    for (size_t i = 0; i < ParticleCount; i++)
    {
      for (size_t j = 0; j < ParticleCount; j++)
        detInverse(j, i) = slaterMat(j, *it);
      it++;
    }
    for (size_t i = 0; i < ParticleCount; i++)
    {
      for (size_t j = 0; j < OrbitalTotal; j++)
        TransOrbMat(j, i) = slaterMat(i, j);
    }
    InvertAndLogDet(detInverse.data(), ParticleCount, ParticleCount, InvertScratch.data(), LuPivots.data(), baseLogPsi);
    base_log_psi_ = baseLogPsi;
  }
  const WorkFloatType base_sign = (*DetSignList)[BaseDetIndex];
  fillTableMatrix_evalRatios(BaseDetIndex, detInverse, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                   pair_ratio_matrix, base_det_ratios_);

  for (size_t iat = 0; iat < ParticleCount; iat++)
  {
    auto it(detConfigs[BaseDetIndex].occupied_flags.begin());
    SpatialDeriv ratioGradAccum;
    ValueType laplRatioSum     = 0.0;
    ValueType spinRatioSum = 0.0;
    for (size_t i = 0; i < ParticleCount; i++)
    {
      ratioGradAccum += detInverse(i, iat) * gradMat(iat, *it);
      laplRatioSum += detInverse(i, iat) * laplacianMat(iat, *it);
      spinRatioSum += detInverse(i, iat) * spin_matrix(iat, *it);
      it++;
    }
    lapl_ratios(BaseDetIndex, iat)     = laplRatioSum;
    spin_gradient_out(BaseDetIndex, iat) = spinRatioSum;
    for (size_t cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    {
      grad_inverse = detInverse;
      it       = detConfigs[BaseDetIndex].occupied_flags.begin();
      for (size_t i = 0; i < ParticleCount; i++)
        orbVal_temp[i] = gradMat(iat, *(it++))[cart_axis];
      RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, iat, ratioGradAccum[cart_axis]);
      for (size_t i = 0; i < OrbitalTotal; i++)
        TransOrbMat(i, iat) = gradMat(iat, i)[cart_axis];
      fillTableMatrix_evalGradRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable, *excitPairs, *DetSignList,
                                           ratioGradAccum[cart_axis], pair_ratio_matrix, cart_axis, iat, particle_gradient);
    }
    grad_inverse = detInverse;
    it       = detConfigs[BaseDetIndex].occupied_flags.begin();
    for (size_t i = 0; i < ParticleCount; i++)
      orbVal_temp[i] = laplacianMat(iat, *(it++));
    RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, iat, laplRatioSum);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, iat) = laplacianMat(iat, i);
    fillTableMatrix_evalOneParticleRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable,
                                                           *excitPairs, *DetSignList, pair_ratio_matrix, iat, lapl_ratios);

    grad_inverse = detInverse;
    it       = detConfigs[BaseDetIndex].occupied_flags.begin();
    for (size_t i = 0; i < ParticleCount; i++)
      orbVal_temp[i] = spin_matrix(iat, *(it++));
    RankOneColumnUpdate(grad_inverse, orbVal_temp, update_scratch_a, scratchRow, iat, spinRatioSum);
    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, iat) = spin_matrix(iat, i);
    fillTableMatrix_evalOneParticleRatios(BaseDetIndex, grad_inverse, TransOrbMat, *detTable,
                                                           *excitPairs, *DetSignList, pair_ratio_matrix, iat, spin_gradient_out);

    for (size_t i = 0; i < OrbitalTotal; i++)
      TransOrbMat(i, iat) = slaterMat(iat, i);
  }

  {
    ScopedWallTimer timer_scope_guard(toDevice_timer);
    base_det_ratios_.syncToDevice();
    detInverse.syncToDevice();
    TransOrbMat.syncToDevice();
  }
  orbMatInv_temp = detInverse;
}

std::unique_ptr<ORBITALSet> MultiDetExpansion::cloneOrbitalSet() const { return Phi->makeReplica(); }

MultiDetExpansion::~MultiDetExpansion() = default;

void MultiDetExpansion::registerResources(WorkspacePool& resource_bundle) const
{ resource_bundle.registerWorkspace(std::make_unique<MultiDetBatchResource>()); }

void MultiDetExpansion::borrowResource(WorkspacePool& resource_bundle,
                                            const RefListWithHead<MultiDetExpansion>& component_ref_list) const
{
  auto& wfc_head          = component_ref_list.getDowncastHead<MultiDetExpansion>();
  wfc_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<MultiDetBatchResource>();
  auto& batch_resource              = wfc_head.batch_scratch_handle_.fetchResource();

  const size_t nw = component_ref_list.size();
  batch_resource.ensureBatchCapacity(nw);

  auto& orbital_values_temp_deviceptr_list    = batch_resource.orbital_values_temp_deviceptr_list;
  auto& inverse_temp_deviceptr_list = batch_resource.inverse_temp_deviceptr_list;
  auto& grad_inverse_deviceptr_list     = batch_resource.grad_inverse_deviceptr_list;
  auto& update_scratch_a_deviceptr_list       = batch_resource.update_scratch_a_deviceptr_list;
  auto& update_scratch_b_deviceptr_list       = batch_resource.update_scratch_b_deviceptr_list;

  auto& orbital_values_deviceptr_list    = batch_resource.orbital_values_deviceptr_list;
  auto& grad_vec_deviceptr_list   = batch_resource.grad_vec_deviceptr_list;
  auto& transposed_deviceptr_list   = batch_resource.transposed_deviceptr_list;
  auto& value_matrix_deviceptr_list    = batch_resource.value_matrix_deviceptr_list;
  auto& inverse_deviceptr_list = batch_resource.inverse_deviceptr_list;
  auto& grad_matrix_deviceptr_list   = batch_resource.grad_matrix_deviceptr_list;

  orbital_values_temp_deviceptr_list.resize(nw);
  inverse_temp_deviceptr_list.resize(nw);
  grad_inverse_deviceptr_list.resize(nw);
  update_scratch_a_deviceptr_list.resize(nw);
  update_scratch_b_deviceptr_list.resize(nw);

  orbital_values_deviceptr_list.resize(nw);
  grad_vec_deviceptr_list.resize(nw);
  transposed_deviceptr_list.resize(nw);
  value_matrix_deviceptr_list.resize(nw);
  inverse_deviceptr_list.resize(nw);
  grad_matrix_deviceptr_list.resize(nw);

  for (size_t iw = 0; iw < nw; iw++)
  {
    auto& det                       = component_ref_list.getDowncastElement<MultiDetExpansion>(iw);
    orbital_values_temp_deviceptr_list[iw]    = det.orbVal_temp.offload_pointer();
    inverse_temp_deviceptr_list[iw] = det.orbMatInv_temp.offload_pointer();
    grad_inverse_deviceptr_list[iw]     = det.grad_inverse.offload_pointer();
    update_scratch_a_deviceptr_list[iw]       = det.update_scratch_a.offload_pointer();
    update_scratch_b_deviceptr_list[iw]       = det.scratchRow.offload_pointer();

    orbital_values_deviceptr_list[iw]    = det.orbitalVec.offload_pointer();
    grad_vec_deviceptr_list[iw]   = det.gradVec.offload_pointer();
    transposed_deviceptr_list[iw]   = det.TransOrbMat.offload_pointer();
    value_matrix_deviceptr_list[iw]    = det.slaterMat.offload_pointer();
    inverse_deviceptr_list[iw] = det.detInverse.offload_pointer();
    grad_matrix_deviceptr_list[iw]   = det.gradMat.offload_pointer();
  }

  orbital_values_temp_deviceptr_list.syncToDevice();
  inverse_temp_deviceptr_list.syncToDevice();
  grad_inverse_deviceptr_list.syncToDevice();
  update_scratch_a_deviceptr_list.syncToDevice();
  update_scratch_b_deviceptr_list.syncToDevice();

  orbital_values_deviceptr_list.syncToDevice();
  grad_vec_deviceptr_list.syncToDevice();
  transposed_deviceptr_list.syncToDevice();
  value_matrix_deviceptr_list.syncToDevice();
  inverse_deviceptr_list.syncToDevice();
  grad_matrix_deviceptr_list.syncToDevice();
}

void MultiDetExpansion::returnResource(WorkspacePool& resource_bundle,
                                            const RefListWithHead<MultiDetExpansion>& component_ref_list) const
{
  auto& wfc_head = component_ref_list.getDowncastHead<MultiDetExpansion>();
  resource_bundle.returnWorkspace(wfc_head.batch_scratch_handle_);
}

void MultiDetExpansion::resize()
{
  const int nel = ParticleCount;
  assert(ParticleCount > 0);
  const int DetTermCount = getDetCount();
  assert(DetTermCount > 0);

  orbVal_temp.resize(nel);
  orbitalVec.resize(OrbitalTotal);
  gradVec.resize(OrbitalTotal);
  laplacianVec.resize(OrbitalTotal);
  slaterMat.resize(nel, OrbitalTotal);
  gradMat.resize(nel, OrbitalTotal);
  laplacianMat.resize(nel, OrbitalTotal);
  TransOrbMat.resize(OrbitalTotal, nel);
  detInverse.resize(nel, nel);
  grad_inverse.resize(nel, nel);
  orbMatInv_temp.resize(nel, nel);
  InvertScratch.resize(std::max(nel, DetTermCount));
  LuPivots.resize(nel);
  update_scratch_a.resize(nel);
  scratchRow.resize(nel);
  base_det_ratios_.resize(DetTermCount);
  new_base_det_ratios_.resize(DetTermCount);
  particle_gradient.resize(DetTermCount, nel);
  new_grad_ratios.resize(DetTermCount, nel);
  lapl_ratios.resize(DetTermCount, nel);
  new_lapl_ratios.resize(DetTermCount, nel);
  pair_ratio_matrix.resize(OrbitalTotal, OrbitalTotal);
  small_det_evaluator_.resize(nel);

  if (spinor_mode_)
  {
    spinDerivVec.resize(OrbitalTotal);
    spin_matrix.resize(nel, OrbitalTotal);
    spin_gradient_out.resize(DetTermCount, nel);
    new_spin_ratios.resize(DetTermCount, nel);
  }
}

void MultiDetExpansion::registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const
{ twf.registerOrbitalGroup(P, P.getGroupIndex(StartSlot), Phi.get()); }

void MultiDetExpansion::declareWalkerFields(ParticleSystem& P, StateBufferType& buf)
{
  assert(P.usesSpinor() == spinor_mode_);

  GradRatiosBegin = &(particle_gradient(0, 0)[0]);
  GradRatiosEnd  = GradRatiosBegin + ParticleCount * DIM * getDetCount();
  GradMatrixBegin = &(gradMat(0, 0)[0]);
  GradMatrixEnd  = GradMatrixBegin + ParticleCount * OrbitalTotal * DIM;

  buf.add(slaterMat.head_ptr(), slaterMat.tail_ptr());
  buf.add(GradMatrixBegin, GradMatrixEnd);
  buf.add(laplacianMat.head_ptr(), laplacianMat.tail_ptr());
  buf.add(detInverse.head_ptr(), detInverse.tail_ptr());
  buf.add(base_log_psi_);
  buf.add(base_det_ratios_.head_ptr(), base_det_ratios_.tail_ptr());
  buf.add(GradRatiosBegin, GradRatiosEnd);
  buf.add(lapl_ratios.head_ptr(), lapl_ratios.tail_ptr());
  if (spinor_mode_)
  {
    buf.add(spin_matrix.head_ptr(), spin_matrix.tail_ptr());
    buf.add(spin_gradient_out.head_ptr(), spin_gradient_out.tail_ptr());
  }
}

int MultiDetExpansion::tally_occupancies(const DeviceVector<int>& data,
                                         const size_t nel,
                                         const size_t nmo,
                                         std::vector<int>& occupancy_out)
{
  size_t it = 0;
  int count = 0;
  while (it < data.size())
  {
    int k = data[it];
    if (!(count == 0)) {
      for (int i = 0; i < k; i++)
      {
        occupancy_out[data[it + 1 + i]]++;
        occupancy_out[data[it + 1 + k + i]]++;
      }
      it += 3 * k + 1;
      count++;
    } else {
      it += 3 * k + 1;
      count++;
    }
  }
  return count;
}

void MultiDetExpansion::defineOptParams(const std::vector<size_t>& coef_to_node)
{
  if (!hasOptimizableOrbitals())
    return;

  const size_t nel = ParticleCount;
  const size_t nmo = OrbitalTotal;
  std::vector<int> occupancy_counts(nmo, 0);

  const size_t unique_det_count = tally_occupancies(*detTable, nel, nmo, occupancy_counts);

  index_to_elecs.resize(unique_det_count);
  for (int i(0); i < coef_to_node.size(); i++)
  {
    index_to_elecs[coef_to_node[i]].push_back(i);
  }

  std::vector<std::pair<int, int>> active_rotation_list;
  std::vector<std::pair<int, int>> passive_rot_pairs;

  for (int i = 0; i < nmo; i++)
    for (int j = i + 1; j < nmo; j++)
    {
      bool frozen_i(!occupancy_counts[i] and i <= nel - 1);
      bool frozen_j(!occupancy_counts[j] and j <= nel - 1);
      bool vacant_i(!occupancy_counts[i] and i > nel - 1);
      bool vacant_j(!occupancy_counts[j] and j > nel - 1);
      if (!(!((frozen_i and frozen_j) or (vacant_i and vacant_j)))) {
        passive_rot_pairs.push_back(std::pair<int, int>(i, j));
      } else {
        active_rotation_list.push_back(
            std::pair<
                int,
                int>(i,
                     j));
      }
    }

  std::vector<std::pair<int, int>> full_rot_pairs;

  full_rot_pairs = active_rotation_list;
  full_rot_pairs.insert(full_rot_pairs.end(), passive_rot_pairs.begin(), passive_rot_pairs.end());


#ifndef MC_COMPLEX
  RotatedOrbitals* rotated_orbitals = dynamic_cast<RotatedOrbitals*>(Phi.get());
  if (rotated_orbitals)
    rotated_orbitals->defineOptParams(active_rotation_list, full_rot_pairs);
#endif
}

void MultiDetExpansion::collectOptimizerDerivs(ParticleSystem& P,
                                                const TunableParamSet& optimizable_params,
                                                Vector<ValueType>& logpsi_param_derivs,
                                                Vector<ValueType>& param_deriv_local_op,
                                                const MultiDetExpansion& pseudo_down,
                                                const ValueType& waveValueNow,
                                                const std::vector<ValueType>& Amplitude,
                                                const std::vector<size_t>& coeff_to_up_det,
                                                const std::vector<size_t>& coeff_to_dn_det)
{
  if (!hasOptimizableOrbitals())
    return;

  const DeviceVector<ValueType>& uniqueVals_up = getRefRatios();
  const DeviceVector<ValueType>& uniqueVals_dn = pseudo_down.getRefRatios();
  const Table2D<SpatialDeriv>& grad_mat_up             = particle_gradient;
  const Table2D<SpatialDeriv>& grad_mat_dn             = pseudo_down.particle_gradient;
  const Table2D<ValueType>& lapl_mat_up            = lapl_ratios;
  const Table2D<ValueType>& lapl_mat_dn            = pseudo_down.lapl_ratios;
  const StagedMatrix<ValueType>& slater_mat_up         = slaterMat;
  const StagedMatrix<ValueType>& slater_mat_dn         = pseudo_down.slaterMat;
  const StagedMatrix<ValueType>& slater_inv_up      = detInverse;
  const StagedMatrix<ValueType>& slater_inv_dn      = pseudo_down.detInverse;
  const StagedMatrix<SpatialDeriv>& Basis_gradients        = gradMat;
  const StagedMatrix<ValueType>& orbital_lapl_mat       = laplacianMat;
  std::vector<int> host_det_table(detTable->size());
  for (size_t i = 0; i < detTable->size(); i++)
    host_det_table[i] = (*detTable)[i];


  const size_t N1  = StartSlot;
  const size_t N2  = pseudo_down.StartSlot;
  const size_t NP1 = ParticleCount;
  const size_t NP2 = pseudo_down.ParticleCount;
  Vector<ValueType> base_det_ratios_up_host_view(const_cast<ValueType*>(uniqueVals_up.data()), uniqueVals_up.size());
  Vector<ValueType> base_det_ratios_down_host_view(const_cast<ValueType*>(uniqueVals_dn.data()), uniqueVals_dn.size());
  Table2D<ValueType> value_matrix_up_host_view(const_cast<ValueType*>(slater_mat_up.data()), slater_mat_up.rows(), slater_mat_up.cols());
  Table2D<ValueType> value_matrix_down_host_view(const_cast<ValueType*>(slater_mat_dn.data()), slater_mat_dn.rows(), slater_mat_dn.cols());
  Table2D<ValueType> inverse_up_host_view(const_cast<ValueType*>(slater_inv_up.data()), slater_inv_up.rows(), slater_inv_up.cols());
  Table2D<ValueType> inverse_down_host_view(const_cast<ValueType*>(slater_inv_dn.data()), slater_inv_dn.rows(), slater_inv_dn.cols());
  Table2D<SpatialDeriv> grad_matrix_alias_host_view(const_cast<SpatialDeriv*>(Basis_gradients.data()), Basis_gradients.rows(), Basis_gradients.cols());
  Table2D<ValueType> lapl_matrix_alias_host_view(const_cast<ValueType*>(orbital_lapl_mat.data()), orbital_lapl_mat.rows(), orbital_lapl_mat.cols());
  Phi->collectOptimizerDerivs(P, optimizable_params, logpsi_param_derivs, param_deriv_local_op, waveValueNow, Amplitude, coeff_to_up_det, coeff_to_dn_det,
                           base_det_ratios_up_host_view, base_det_ratios_down_host_view, grad_mat_up, grad_mat_dn, lapl_mat_up, lapl_mat_dn,
                           value_matrix_up_host_view, value_matrix_down_host_view, inverse_up_host_view, inverse_down_host_view, grad_matrix_alias_host_view,
                           lapl_matrix_alias_host_view, host_det_table, N1, N2, NP1, NP2, index_to_elecs);
}

void MultiDetExpansion::collectOptimizerDerivsWF(ParticleSystem& P,
                                                  const TunableParamSet& optimizable_params,
                                                  Vector<ValueType>& logpsi_param_derivs,
                                                  const MultiDetExpansion& pseudo_down,
                                                  const WaveAmplitude& waveValueNow,
                                                  const std::vector<ValueType>& Amplitude,
                                                  const std::vector<size_t>& coeff_to_up_det,
                                                  const std::vector<size_t>& coeff_to_dn_det)
{
  if (!hasOptimizableOrbitals())
    return;

  const DeviceVector<ValueType>& uniqueVals_up = getRefRatios();
  const DeviceVector<ValueType>& uniqueVals_dn = pseudo_down.getRefRatios();
  const StagedMatrix<ValueType>& slater_mat_up         = slaterMat;
  const StagedMatrix<ValueType>& slater_mat_dn         = pseudo_down.slaterMat;
  const StagedMatrix<ValueType>& slater_inv_up      = detInverse;
  const StagedMatrix<ValueType>& slater_inv_dn      = pseudo_down.detInverse;

  std::vector<int> host_det_table(detTable->size());
  for (size_t i = 0; i < detTable->size(); i++)
    host_det_table[i] = (*detTable)[i];
  Vector<ValueType> base_det_ratios_up_host_view(const_cast<ValueType*>(uniqueVals_up.data()), uniqueVals_up.size());
  Vector<ValueType> base_det_ratios_down_host_view(const_cast<ValueType*>(uniqueVals_dn.data()), uniqueVals_dn.size());
  Table2D<ValueType> value_matrix_up_host_view(const_cast<ValueType*>(slater_mat_up.data()), slater_mat_up.rows(), slater_mat_up.cols());
  Table2D<ValueType> value_matrix_down_host_view(const_cast<ValueType*>(slater_mat_dn.data()), slater_mat_dn.rows(), slater_mat_dn.cols());
  Table2D<ValueType> inverse_up_host_view(const_cast<ValueType*>(slater_inv_up.data()), slater_inv_up.rows(), slater_inv_up.cols());
  Table2D<ValueType> inverse_down_host_view(const_cast<ValueType*>(slater_inv_dn.data()), slater_inv_dn.rows(), slater_inv_dn.cols());
  Phi->collectOptimizerDerivsWF(P, optimizable_params, logpsi_param_derivs, waveValueNow, Amplitude, coeff_to_up_det, coeff_to_dn_det, base_det_ratios_up_host_view,
                             base_det_ratios_down_host_view, value_matrix_up_host_view, value_matrix_down_host_view, inverse_up_host_view,
                             inverse_down_host_view, host_det_table, index_to_elecs);
}

}
