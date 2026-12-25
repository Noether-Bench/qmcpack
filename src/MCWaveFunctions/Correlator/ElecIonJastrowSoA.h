#ifndef SIMLIB_ONEBODYJASTROW_OPTIMIZED_SOA_H
#define SIMLIB_ONEBODYJASTROW_OPTIMIZED_SOA_H

#include <map>
#include <numeric>
#include "ConfigDefs.h"
#include <WorkspaceHandle.h>
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/ProbeParticleSet.h"
#include "CPU/PosArrayOps.h"
#include "MCWaveFunctions/PsiPart.h"
#include "MiscTools/mc_run_state.h"
#include "MiscTools/IterHelpers.h"
#include "CPU/VECTORIZED/simd_default_allocator.hpp"
#include "CPU/VECTORIZED/algorithm.hpp"

#include "RadialEvaluator.h"

namespace simlib
{

template<typename T>
struct ElecIonJastrowBatchMem;

template<typename T>
class ElecIonJastrowSoA : public PsiPart
{
  using scalarT = T;
  using spatialT = FixedVector<scalarT, CORE_DIM>;
  using SeparationRow  = SeparationTable::SeparationRow;
  using ShiftRow = SeparationTable::ShiftRow;

  using ElecGradVec  = Vector<FullTypes::SpatialDeriv>;
  using ElecValueVec = Vector<FullTypes::ValueType>;

  const bool offload_enabled_;

  const int distTableID;
  const int IonPopulation;
  const int NumElec;
  const int GroupCount;
  const ParticleSystem& IonSet;
  Vector<int, PageLockedMappedAllocator<int>> source_species_ids;

  TunableParamSet myParams;

  scalarT movedValue;
  scalarT movedLap;
  spatialT movedGrad;

  Vector<scalarT> Vat;
  simd_vector<scalarT> U, dU, d2U, d3U;
  simd_vector<scalarT> SepPacked;
  simd_vector<int> SepIndices;
  Vector<spatialT> GradientVec;
  Vector<scalarT> Lap;
  std::vector<RadialEvaluator<T>*> ElecIonProfiles;
  std::vector<RadialEvaluator<T>*> GroupProfiles;

  std::vector<std::pair<int, int>> OutOfRangeValue;
  Vector<WorkFloatType> paramLogDeriv;
  std::vector<ElecGradVec> paramGradLog;
  std::vector<ElecValueVec> paramLapLog;

  WorkspaceHandle<ElecIonJastrowBatchMem<WorkFloatType>> batch_mem_handle_;

  void resizeParamVectors()
  {
    paramLogDeriv.resize(myParams.size());
    paramGradLog.resize(myParams.size(), ElecGradVec(NumElec));
    paramLapLog.resize(myParams.size(), ElecValueVec(NumElec));
  }

  inline FullTypes::WorkFloatType computeGradLap(ParticleSystem::ParticleDerivVec& G, ParticleSystem::ParticleSecondDeriv& L) const
  {
    for (size_t iat = 0; iat < NumElec; ++iat)
    {
      G[iat] += GradientVec[iat];
      L[iat] -= Lap[iat];
    }
    return -simd::reduce_sum_n(Vat.data(), NumElec, FullTypes::WorkFloatType());
  }

  inline LogPsiValue computeLogGradLap(const ParticleSystem& P,
                             ParticleSystem::ParticleDerivVec& G,
                             ParticleSystem::ParticleSecondDeriv& L,
                             bool fullrecompute = false) override
  { return log_amplitude_ = computeGradLap(G, L); }

  inline scalarT accumulateGradLap(const simd_vector<scalarT>& du, const simd_vector<scalarT>& d2u, const ShiftRow& pair_displacements, spatialT& per_ion_gradient) const
  {
    scalarT lap(0);
    constexpr scalarT lap_factor = CORE_DIM - WorkFloatType(1);
    for (int jat = 0; jat < IonPopulation; ++jat)
      lap += d2u[jat] + lap_factor * du[jat];
    for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
    {
      const scalarT* restrict dX = pair_displacements.data(cart_axis);
      scalarT s                  = scalarT();
      for (int jat = 0; jat < IonPopulation; ++jat)
        s += du[jat] * dX[jat];
      per_ion_gradient[cart_axis] = s;
    }
    return lap;
  }

  inline scalarT computeLogTerm(const SeparationRow& pair_separation)
  {
    scalarT valueSum(0);
    for (int jg = 0; jg < GroupCount; ++jg)
    {
      if (ElecIonUniqueProfiles[jg] != nullptr)
        valueSum +=
            ElecIonUniqueProfiles[jg]->sumPairValues(-1, IonSet.first(jg), IonSet.last(jg), pair_separation.data(), SepPacked.data());
    }
    return valueSum;
  }

  inline void computeDerivs(const ParticleSystem& P, int iat, const SeparationRow& pair_separation)
  {
    constexpr scalarT cnil(0);
    std::fill_n(U.data(), IonPopulation, cnil);
    std::fill_n(dU.data(), IonPopulation, cnil);
    std::fill_n(d2U.data(), IonPopulation, cnil);

    for (int jg = 0; jg < GroupCount; ++jg)
    {
      if (ElecIonUniqueProfiles[jg] == nullptr)
        continue;
      ElecIonUniqueProfiles[jg]->evaluateVdl(-1, IonSet.first(jg), IonSet.last(jg), pair_separation.data(), U.data(), dU.data(), d2U.data(),
                                        SepPacked.data(), SepIndices.data());
    }
  }

protected:
  std::vector<std::unique_ptr<RadialEvaluator<T>>> ElecIonUniqueProfiles;

public:
  ElecIonJastrowSoA(const std::string& obj_name, const ParticleSystem& ion_pset_ptr, ParticleSystem& els, bool offload_enabled);

  ElecIonJastrowSoA(const ElecIonJastrowSoA& rhs) = delete;

  ~ElecIonJastrowSoA();

  std::string classIdentifier() const override { return "ElecIonJastrowSoA"; }

  void initialize(const ParticleSystem& els)
  {
    ElecIonProfiles.resize(IonPopulation, nullptr);
    GroupProfiles.resize(GroupCount, nullptr);
    ElecIonUniqueProfiles.resize(IonSet.speciesRegistry().particleCount());
    Vat.resize(NumElec);
    GradientVec.resize(NumElec);
    Lap.resize(NumElec);

    U.resize(IonPopulation);
    dU.resize(IonPopulation);
    d2U.resize(IonPopulation);
    d3U.resize(IonPopulation);
    SepPacked.resize(IonPopulation);
    SepIndices.resize(IonPopulation);
  }

  void addProfile(int source_group_id, std::unique_ptr<RadialEvaluator<T>> newProfile, int target_type = -1)
  {
    for (int i = 0; i < ElecIonProfiles.size(); i++)
      if (IonSet.getGroupIndex(i) == source_group_id)
        ElecIonProfiles[i] = newProfile.get();
    GroupProfiles[source_group_id]    = newProfile.get();
    ElecIonUniqueProfiles[source_group_id] = std::move(newProfile);
  }

  void verifyInvariants() const override;

  const auto& getProfiles() const { return ElecIonProfiles; }

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;

  void returnResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;

  void rebuild_state(const ParticleSystem& P) override
  {
    const auto& ei_table(P.getCrossDistTable(distTableID));
    for (int iat = 0; iat < NumElec; ++iat)
    {
      computeDerivs(P, iat, ei_table.distanceRowAt(iat));
      Vat[iat] = simd::reduce_sum_n(U.data(), IonPopulation, scalarT());
      Lap[iat] = accumulateGradLap(dU, d2U, ei_table.getShiftRow(iat), GradientVec[iat]);
    }
  }

  LogPsiValue computeLogValue(const ParticleSystem& P,
                       ParticleSystem::ParticleDerivVec& G,
                       ParticleSystem::ParticleSecondDeriv& L) override
  {
    rebuild_state(P);
    return log_amplitude_ = computeGradLap(G, L);
  }

  void computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out) override
  {
    const auto& ei_table(P.getCrossDistTable(distTableID));
    scalarT uFirstDeriv, uSecondDeriv;

    FullTensor<scalarT, DIM> unit_tensor;
    hessians_out = 0.0;
    unit_tensor.setDiagonal(1.0);

    for (int iel = 0; iel < NumElec; ++iel)
    {
      const auto& pair_separation  = ei_table.distanceRowAt(iel);
      const auto& pair_displacements = ei_table.getShiftRow(iel);
      for (int iat = 0; iat < IonPopulation; iat++)
      {
        int gid    = IonSet.getGroupIndex(iat);
        auto* func = ElecIonUniqueProfiles[gid].get();
        if (func != nullptr)
        {
          WorkFloatType r    = pair_separation[iat];
          WorkFloatType inv_radius = 1.0 / r;
          PointVec dr    = pair_displacements[iat];
          func->tally_walker_energies(r, uFirstDeriv, uSecondDeriv);
          hessians_out[iel] -= inv_radius * inv_radius * dyadicProduct(dr, dr) * (uSecondDeriv - uFirstDeriv * inv_radius) + unit_tensor * uFirstDeriv * inv_radius;
        }
      }
    }
  }

  WaveAmplitude ratio(ParticleSystem& P, int iat) override
  {
    ScopeMode = SINGLE_MOVE_RATIO;
    movedValue      = computeLogTerm(P.getCrossDistTable(distTableID).getTempSeparations());
    return std::exp(static_cast<WaveAmplitude>(Vat[iat] - movedValue));
  }

  inline void computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values) override
  {
    for (int k = 0; k < ratio_values.size(); ++k)
      ratio_values[k] = std::exp(Vat[VP.refParticleIndex] - computeLogTerm(VP.getCrossDistTable(distTableID).distanceRowAt(k)));
  }

  void batch_computeRatios(const RefListWithHead<PsiPart>& component_ref_list,
                         const RefListWithHead<const ProbeParticleSet>& vp_group,
                         std::vector<std::vector<ValueType>>& ratio_values) const override;

  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& active,
                           Vector<ValueType>& logpsi_param_derivs,
                           Vector<ValueType>& param_deriv_local_op) override
  {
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

  void collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& active, Vector<ValueType>& logpsi_param_derivs) override
  {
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
      const size_t VarCount = myParams.size();
      for (int p = 0; p < VarCount; ++p)
      {
        paramGradLog[p] = 0.0;
        paramLapLog[p]  = 0.0;
      }
      paramLogDeriv = 0.0;

      const auto& dist_table_ref = P.getCrossDistTable(distTableID);
      std::vector<FixedVector<WorkFloatType, 3>> param_derivs(VarCount);

      constexpr WorkFloatType cunit(1);
      constexpr WorkFloatType lap_factor(CORE_DIM - cunit);
      const size_t ns = dist_table_ref.source_spec();
      const size_t nt = P.particleCount();

      simd_vector<int> adj_src(nt);
      simd_vector<WorkFloatType> pair_separation(nt);
      std::vector<PointVec> pair_displacements(nt);

      for (size_t i = 0; i < ns; ++i)
      {
        RadialEvaluator<T>* func = ElecIonProfiles[i];
        if (func == nullptr)
          continue;
        int first(OutOfRangeValue[i].first);
        int last(OutOfRangeValue[i].second);
        bool recalcProfile(false);
        for (int rcs = first; rcs < last; rcs++)
          if (recalc_flags[rcs] == true)
            recalcProfile = true;
        if (recalcProfile)
        {
          for (size_t j = 0; j < nt; ++j)
          {
            std::fill(param_derivs.begin(), param_derivs.end(), 0);
            auto pair_separation = P.getCrossDistTable(distTableID).distanceRowAt(j)[i];
            if (!func->collectOptimizerDerivs(pair_separation, param_derivs))
              continue;
            WorkFloatType inv_radius(cunit / pair_separation);
            const PointVec& dr = P.getCrossDistTable(distTableID).getShiftRow(j)[i];
            for (int p = first, ip = 0; p < last; ++p, ++ip)
            {
              paramLogDeriv[p] -= param_derivs[ip][0];
              WorkFloatType uFirstDeriv(inv_radius * param_derivs[ip][1]);
              paramGradLog[p][j] += uFirstDeriv * dr;
              paramLapLog[p][j] -= param_derivs[ip][2] + lap_factor * uFirstDeriv;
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
          logpsi_param_derivs[kk] = ValueType(paramLogDeriv[k]);
        }
      }
    }
  }

  void computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values) override
  {
    const auto& pair_separation = P.getCrossDistTable(distTableID).getTempSeparations();
    movedValue            = scalarT(0);
    for (int jg = 0; jg < GroupCount; ++jg)
    {
      if (ElecIonUniqueProfiles[jg] != nullptr)
        movedValue += ElecIonUniqueProfiles[jg]->sumPairValues(-1, IonSet.first(jg), IonSet.last(jg), pair_separation.data(), SepPacked.data());
    }

    for (int i = 0; i < NumElec; ++i)
      ratio_values[i] = std::exp(Vat[i] - movedValue);
  }

  SpatialDeriv computeGradient(ParticleSystem& P, int iat) override { return SpatialDeriv(GradientVec[iat]); }

  WaveAmplitude ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient) override
  {
    ScopeMode = SINGLE_MOVE_PARTIAL;

    computeDerivs(P, iat, P.getCrossDistTable(distTableID).getTempSeparations());
    movedLap = accumulateGradLap(dU, d2U, P.getCrossDistTable(distTableID).getTempShifts(), movedGrad);
    movedValue  = simd::reduce_sum_n(U.data(), IonPopulation, scalarT());
    single_move_gradient += movedGrad;
    return std::exp(static_cast<WaveAmplitude>(Vat[iat] - movedValue));
  }

  inline void revertMove(int iat) override {}

  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false) override
  {
    if (ScopeMode == SINGLE_MOVE_RATIO)
    {
      computeDerivs(P, iat, P.getCrossDistTable(distTableID).getTempSeparations());
      movedLap = accumulateGradLap(dU, d2U, P.getCrossDistTable(distTableID).getTempShifts(), movedGrad);
    }

    log_amplitude_ += Vat[iat] - movedValue;
    Vat[iat]  = movedValue;
    GradientVec[iat] = movedGrad;
    Lap[iat]  = movedLap;
  }


  inline void declareWalkerFields(ParticleSystem& P, StateBufferType& buf) override
  {
    if (Wf_buffer_nbytes == 0)
    {
      Wf_buffer_nbytes = buf.current();
      buf.add(Vat.begin(), Vat.end());
      buf.add(GradientVec.begin(), GradientVec.end());
      buf.add(Lap.begin(), Lap.end());
      Wf_buffer_nbytes = buf.current() - Wf_buffer_nbytes;
      Vat.free();
      GradientVec.free();
      Lap.free();
    }
    else
    {
      buf.forward(Wf_buffer_nbytes);
    }
  }

  inline LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false) override
  {
    log_amplitude_ = computeGradLap(P.G, P.L);
    buf.forward(Wf_buffer_nbytes);
    return log_amplitude_;
  }

  inline void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf) override
  {
    Vat.attachExternal(buf.lendSlice<scalarT>(NumElec), NumElec);
    GradientVec.attachExternal(buf.lendSlice<spatialT>(NumElec), NumElec);
    Lap.attachExternal(buf.lendSlice<scalarT>(NumElec), NumElec);
  }

  std::unique_ptr<PsiPart> makeReplica(ParticleSystem& tqp) const override
  {
    auto elec_ion_copy = std::make_unique<ElecIonJastrowSoA<T>>(estimator_name_, IonSet, tqp, offload_enabled_);
    for (size_t i = 0, n = ElecIonUniqueProfiles.size(); i < n; ++i)
    {
      if (ElecIonUniqueProfiles[i] != nullptr)
      {
        auto fc = std::unique_ptr<RadialEvaluator<T>>(ElecIonUniqueProfiles[i]->makeReplica());
        elec_ion_copy->addProfile(i, std::move(fc));
      }
    }
    elec_ion_copy->myParams = myParams;
    elec_ion_copy->OutOfRangeValue = OutOfRangeValue;
    return elec_ion_copy;
  }

  bool hasOptimizableOrbitals() const override { return true; }

  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) override
  {
    for (auto& radial_fn : ElecIonUniqueProfiles)
      if (radial_fn)
        optim_object_refs.push_back(*radial_fn);
  }

  void syncVariableIndices(const TunableParamSet& active) override
  {
    myParams.clear();
    for (int i = 0; i < ElecIonUniqueProfiles.size(); ++i)
    {
      if (ElecIonUniqueProfiles[i])
      {
        ElecIonUniqueProfiles[i]->myParams.resolveSlot(active);
        myParams.mergeFrom(ElecIonUniqueProfiles[i]->myParams);
      }
    }
    myParams.resolveSlot(active);
    const size_t VarCount = myParams.size();
    if (VarCount)
    {
      OutOfRangeValue.resize(ElecIonProfiles.size());
      int paramBase = myParams.ActiveSlots[0];
      for (int i = 0; i < ElecIonProfiles.size(); ++i)
      {
        if (ElecIonProfiles[i] != nullptr)
        {
          OutOfRangeValue[i].first  = ElecIonProfiles[i]->myParams.ActiveSlots.front() - paramBase;
          OutOfRangeValue[i].second = ElecIonProfiles[i]->myParams.ActiveSlots.size() + OutOfRangeValue[i].first;
        }
      }
    }
    for (size_t i = 0, n = ElecIonUniqueProfiles.size(); i < n; ++i)
      if (ElecIonUniqueProfiles[i] != nullptr)
        ElecIonUniqueProfiles[i]->syncVariableIndices(active);
  }


  void computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                   const TunableParamSet& optimizable_params,
                                   const std::vector<ValueType>& weight_values,
                                   const std::vector<ValueType>& coeff_ratio_vals,
                                   Vector<ValueType>& param_deriv_local_op) override
  {
    const size_t nt = VP.particleCount();
    assert(weight_values.size() == nt);
    assert(coeff_ratio_vals.size() == nt);

    bool need_rebuild(false);
    std::vector<bool> recalc_flags(myParams.size(), false);
    for (int k = 0; k < myParams.size(); ++k)
    {
      const int kk = myParams.mirror_sign(k);
      if (kk < 0)
        continue;
      need_rebuild  = true;
      recalc_flags[k] = true;
    }

    if (need_rebuild)
    {
      const size_t VarCount = myParams.size();
      const auto& dist_table_ref  = VP.getCrossDistTable(distTableID);
      std::vector<WorkFloatType> param_derivs(VarCount);

      const size_t ns = dist_table_ref.source_spec();

      std::vector<ValueType> eff_weights(nt);
      ValueType weighted_total(0);
      for (size_t j = 0; j < nt; ++j)
      {
        eff_weights[j] = weight_values[j] * coeff_ratio_vals[j];
        weighted_total += eff_weights[j];
      }

      const auto& reference_row = VP.getBasePS().getCrossDistTable(distTableID).distanceRowAt(VP.refParticleIndex);

      for (size_t i = 0; i < ns; ++i)
      {
        RadialEvaluator<T>* func = ElecIonProfiles[i];
        if (func == nullptr)
          continue;
        int first(OutOfRangeValue[i].first);
        int last(OutOfRangeValue[i].second);
        bool recalcProfile(false);
        for (int rcs = first; rcs < last; rcs++)
          if (recalc_flags[rcs] == true)
            recalcProfile = true;
        if (recalcProfile)
        {
          std::fill(param_derivs.begin(), param_derivs.end(), 0);
          func->collectOptimizerDerivs(reference_row[i], param_derivs);
          for (int ip = 0, p = func->myParams.ActiveSlots.front(); ip < func->myParams.ActiveSlots.size(); ++ip, ++p)
            param_deriv_local_op[p] += weighted_total * param_derivs[ip];
          for (size_t j = 0; j < nt; ++j)
          {
            const ValueType wj = eff_weights[j];
            std::fill(param_derivs.begin(), param_derivs.end(), 0);
            func->collectOptimizerDerivs(dist_table_ref.distanceRowAt(j)[i], param_derivs);
            for (int ip = 0, p = func->myParams.ActiveSlots.front(); ip < func->myParams.ActiveSlots.size(); ++ip, ++p)
              param_deriv_local_op[p] -= wj * param_derivs[ip];
          }
        }
      }
    }
  }

  inline SpatialDeriv computeSourceGradient(ParticleSystem& P, ParticleSystem& emitter, int src_idx) override
  {
    SpatialDeriv grad_result(0.0);
    const auto& ei_table(P.getCrossDistTable(distTableID));
    for (int iat = 0; iat < NumElec; ++iat)
    {
      const auto& pair_separation  = ei_table.distanceRowAt(iat);
      const auto& pair_displacements = ei_table.getShiftRow(iat);
      int gid           = emitter.getGroupIndex(src_idx);
      WorkFloatType r        = pair_separation[src_idx];
      WorkFloatType inv_radius     = 1.0 / r;
      PointVec dr        = pair_displacements[src_idx];

      if (ElecIonUniqueProfiles[gid] != nullptr)
      {
        U[src_idx] = ElecIonUniqueProfiles[gid]->tally_walker_energies(pair_separation[src_idx], dU[src_idx], d2U[src_idx], d3U[src_idx]);
        grad_result -= dU[src_idx] * inv_radius * dr;
      }
    }
    return grad_result;
  }

  inline SpatialDeriv computeSourceGradient(ParticleSystem& P,
                                 ParticleSystem& emitter,
                                 int src_idx,
                                 FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
                                 FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim) override
  {
    SpatialDeriv grad_result(0.0);
    const auto& ei_table(P.getCrossDistTable(distTableID));
    for (int iat = 0; iat < NumElec; ++iat)
    {
      const auto& pair_separation  = ei_table.distanceRowAt(iat);
      const auto& pair_displacements = ei_table.getShiftRow(iat);
      int gid           = emitter.getGroupIndex(src_idx);
      WorkFloatType r        = pair_separation[src_idx];
      WorkFloatType inv_radius     = 1.0 / r;
      PointVec dr        = pair_displacements[src_idx];

      if (ElecIonUniqueProfiles[gid] != nullptr)
      {
        U[src_idx] = ElecIonUniqueProfiles[gid]->tally_walker_energies(pair_separation[src_idx], dU[src_idx], d2U[src_idx], d3U[src_idx]);
      }
      else
      {
        RUN_ABORT("J1OrbitalSoa::evaluateSourceDerivatives:  ElecIonUniqueProfiles[gid]==nullptr")
      }

      grad_result -= dU[src_idx] * inv_radius * dr;

      scalarT grad_radial = (d2U[src_idx] - dU[src_idx] * inv_radius);
      scalarT lapl_radial = d3U[src_idx] + 2 * inv_radius * grad_radial;

      for (int cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
      {
        second_grads[cart_axis][iat] += dr[cart_axis] * dr * inv_radius * inv_radius * grad_radial;
        second_grads[cart_axis][iat][cart_axis] += inv_radius * dU[src_idx];

        lapl_per_dim[cart_axis][iat] -= lapl_radial * inv_radius * dr[cart_axis];
      }
    }
    return grad_result;
  }

  inline ValueType evalStrainLogDeriv(const ParticleSystem& P,
                                  const int mu,
                                  const int nu,
                                  ParticleSystem::ParticleDerivVec& G,
                                  ParticleSystem::ParticleSecondDeriv& L) override
  {
    ValueType stress_accum = ValueType(0.0);

    const auto& ei_table = P.getCrossDistTable(distTableID);

    constexpr scalarT lap_factor = CORE_DIM - WorkFloatType(1);

    for (int iel = 0; iel < NumElec; ++iel)
    {
      const auto& pair_separation  = ei_table.distanceRowAt(iel);
      const auto& pair_displacements = ei_table.getShiftRow(iel);

      for (int iat = 0; iat < IonPopulation; ++iat)
      {
        const int gid = IonSet.getGroupIndex(iat);
        auto* func    = ElecIonUniqueProfiles[gid].get();
        if (func == nullptr)
          continue;

        scalarT uFirstDeriv(0.0), uSecondDeriv(0.0), uThirdDeriv(0.0);
        func->tally_walker_energies(pair_separation[iat], uFirstDeriv, uSecondDeriv, uThirdDeriv);

        const spatialT& dr   = pair_displacements[iat];
        const scalarT r     = pair_separation[iat];
        const scalarT inv_radius  = 1.0 / r;
        const scalarT rinv_sq = inv_radius * inv_radius;

        const scalarT A = uFirstDeriv * inv_radius;
        const scalarT B = uSecondDeriv - uFirstDeriv * inv_radius;

        stress_accum += ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
        for (int lambda = 0; lambda < CORE_DIM; ++lambda)
        {
          G[iel][lambda] += (lambda == nu ? A * dr[mu] : scalarT(0.0)) + B * dr[lambda] * dr[mu] * dr[nu] * rinv_sq;
        }

        const scalarT lapl_of_radial = uThirdDeriv + lap_factor * (uSecondDeriv * inv_radius - uFirstDeriv * rinv_sq);

        L[iel] -= dr[mu] * dr[nu] * inv_radius * lapl_of_radial;
      }
    }

    return -stress_accum;
  }


  inline void fillStrainRatios(const ProbeParticleSet& VP,
                                        const int mu,
                                        const int nu,
                                        std::vector<ValueType>& ratio_values,
                                        std::vector<ValueType>& deriv_ratios) override
  {
    const int refParticleIndex = VP.refParticleIndex;

    const auto& reference_dists  = VP.getBasePS().getCrossDistTable(distTableID).distanceRowAt(refParticleIndex);
    const auto& reference_displs = VP.getBasePS().getCrossDistTable(distTableID).getShiftRow(refParticleIndex);

    ValueType dJ_reference = ValueType(0.0);
    for (int iat = 0; iat < IonPopulation; ++iat)
    {
      const int gid = IonSet.getGroupIndex(iat);
      auto* func    = ElecIonUniqueProfiles[gid].get();
      if (func == nullptr)
        continue;

      scalarT uFirstDeriv = 0, uSecondDeriv = 0, uThirdDeriv = 0;
      func->tally_walker_energies(reference_dists[iat], uFirstDeriv, uSecondDeriv, uThirdDeriv);

      const spatialT& dr = reference_displs[iat];
      const scalarT r   = reference_dists[iat];

      dJ_reference -= ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
    }

    const auto& virtual_table = VP.getCrossDistTable(distTableID);

    for (int k = 0; k < ratio_values.size(); ++k)
    {
      const auto& pair_separation  = virtual_table.distanceRowAt(k);
      const auto& pair_displacements = virtual_table.getShiftRow(k);

      const ValueType J_q = computeLogTerm(pair_separation);
      ratio_values[k]           = std::exp(Vat[refParticleIndex] - J_q);

      ValueType dJ_probe = ValueType(0.0);
      for (int iat = 0; iat < IonPopulation; ++iat)
      {
        const int gid = IonSet.getGroupIndex(iat);
        auto* func    = ElecIonUniqueProfiles[gid].get();
        if (func == nullptr)
          continue;

        scalarT uFirstDeriv = 0, uSecondDeriv = 0, uThirdDeriv = 0;
        func->tally_walker_energies(pair_separation[iat], uFirstDeriv, uSecondDeriv, uThirdDeriv);

        const spatialT& dr = pair_displacements[iat];
        const scalarT r   = pair_separation[iat];

        dJ_probe -= ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
      }

      deriv_ratios[k] = ratio_values[k] * (dJ_probe - dJ_reference);
    }
  }

  inline void fillStrainRatiosAll(const ProbeParticleSet& VP,
                                           std::vector<ValueType>& ratio_values,
                                           std::array<std::vector<ValueType>, CORE_DIM * CORE_DIM>& deriv_ratios) override
  {
    const int refParticleIndex = VP.refParticleIndex;

    const auto& reference_dists  = VP.getBasePS().getCrossDistTable(distTableID).distanceRowAt(refParticleIndex);
    const auto& reference_displs = VP.getBasePS().getCrossDistTable(distTableID).getShiftRow(refParticleIndex);

    std::array<ValueType, CORE_DIM * CORE_DIM> dJ_reference;
    dJ_reference.fill(ValueType(0.0));
    for (int iat = 0; iat < IonPopulation; ++iat)
    {
      const int gid = IonSet.getGroupIndex(iat);
      auto* func    = ElecIonUniqueProfiles[gid].get();
      if (func == nullptr)
        continue;

      scalarT uFirstDeriv = 0, uSecondDeriv = 0, uThirdDeriv = 0;
      func->tally_walker_energies(reference_dists[iat], uFirstDeriv, uSecondDeriv, uThirdDeriv);

      const spatialT& dr = reference_displs[iat];
      const scalarT r   = reference_dists[iat];

      for (int mu = 0; mu < CORE_DIM; ++mu)
        for (int nu = 0; nu < CORE_DIM; ++nu)
          dJ_reference[mu * CORE_DIM + nu] -= ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
    }

    const auto& virtual_table = VP.getCrossDistTable(distTableID);

    for (int k = 0; k < ratio_values.size(); ++k)
    {
      const auto& pair_separation  = virtual_table.distanceRowAt(k);
      const auto& pair_displacements = virtual_table.getShiftRow(k);

      const ValueType J_q = computeLogTerm(pair_separation);
      ratio_values[k]           = std::exp(Vat[refParticleIndex] - J_q);

      std::array<ValueType, CORE_DIM * CORE_DIM> dJ_probe;
      dJ_probe.fill(ValueType(0.0));
      for (int iat = 0; iat < IonPopulation; ++iat)
      {
        const int gid = IonSet.getGroupIndex(iat);
        auto* func    = ElecIonUniqueProfiles[gid].get();
        if (func == nullptr)
          continue;

        scalarT uFirstDeriv = 0, uSecondDeriv = 0, uThirdDeriv = 0;
        func->tally_walker_energies(pair_separation[iat], uFirstDeriv, uSecondDeriv, uThirdDeriv);

        const spatialT& dr = pair_displacements[iat];
        const scalarT r   = pair_separation[iat];

        for (int mu = 0; mu < CORE_DIM; ++mu)
          for (int nu = 0; nu < CORE_DIM; ++nu)
            dJ_probe[mu * CORE_DIM + nu] -= ValueType(dr[mu] * dr[nu] * uFirstDeriv / r);
      }

      for (int c = 0; c < CORE_DIM * CORE_DIM; ++c)
        deriv_ratios[c][k] = ratio_values[k] * (dJ_probe[c] - dJ_reference[c]);
    }
  }
};

extern template class ElecIonJastrowSoA<MCTraits::WorkFloatType>;
}
#endif
