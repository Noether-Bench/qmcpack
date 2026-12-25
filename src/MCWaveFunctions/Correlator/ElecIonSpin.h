#ifndef SIMLIB_ONEBODYSPINJASTROW_OPTIMIZED_SOA_H
#define SIMLIB_ONEBODYSPINJASTROW_OPTIMIZED_SOA_H
#include "ConfigDefs.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/ProbeParticleSet.h"
#include "CPU/PosArrayOps.h"
#include "MCWaveFunctions/PsiPart.h"
#include "RadialEvaluator.h"
#include "MiscTools/mc_run_state.h"
#include "MiscTools/IterHelpers.h"
#include "CPU/VECTORIZED/simd_default_allocator.hpp"
#include "CPU/VECTORIZED/algorithm.hpp"
#include <map>
#include <numeric>

namespace simlib
{
template<typename T>
struct ElecIonSpin : public PsiPart
{
  using scalarT = T;
  using spatialT = FixedVector<scalarT, CORE_DIM>;
  using SeparationRow  = SeparationTable::SeparationRow;
  using ShiftRow = SeparationTable::ShiftRow;

  using ElecGradVec  = Vector<FullTypes::SpatialDeriv>;
  using ElecValueVec = Vector<FullTypes::ValueType>;

  const int distTableID;
  const int IonPopulation;
  const int NumElec;
  const int GroupCount;
  const int TargetGroupCount;
  const ParticleSystem& IonSet;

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
  std::vector<std::unique_ptr<RadialEvaluator<T>>> ElecIonUniqueProfiles;

  std::vector<std::pair<int, int>> OutOfRangeValue;
  Vector<WorkFloatType> paramLogDeriv;
  std::vector<ElecGradVec> paramGradLog;
  std::vector<ElecValueVec> paramLapLog;

  void resizeParamVectors()
  {
    paramLogDeriv.resize(myParams.size());
    paramGradLog.resize(myParams.size(), ElecGradVec(NumElec));
    paramLapLog.resize(myParams.size(), ElecValueVec(NumElec));
  }

  ElecIonSpin(const std::string& obj_name, const ParticleSystem& ion_pset_ptr, ParticleSystem& els, bool offload_enabled)
      : PsiPart(obj_name),
        distTableID(els.attachDistTable(ion_pset_ptr, DistTableMode::VP_FULL_TABLE_HOST)),
        IonPopulation(ion_pset_ptr.particleCount()),
        NumElec(els.particleCount()),
        GroupCount(ion_pset_ptr.species_total()),
        TargetGroupCount(els.species_total()),
        IonSet(ion_pset_ptr)
  {
    if (estimator_name_.empty())
      throw std::runtime_error("ElecIonSpin object name cannot be empty!");
    initialize(els);
  }

  ElecIonSpin(const ElecIonSpin& rhs) = delete;

  ElecIonSpin(const ElecIonSpin& rhs, ParticleSystem& tqp)
      : PsiPart(rhs.estimator_name_),
        distTableID(rhs.distTableID),
        IonPopulation(rhs.IonPopulation),
        NumElec(rhs.NumElec),
        GroupCount(rhs.GroupCount),
        TargetGroupCount(rhs.TargetGroupCount),
        IonSet(rhs.IonSet)
  {
    initialize(tqp);
    for (int i = 0; i < GroupCount; i++)
      for (int j = 0; j < TargetGroupCount; j++)
        if (rhs.ElecIonUniqueProfiles[i * TargetGroupCount + j])
        {
          auto fc = std::unique_ptr<RadialEvaluator<T>>(rhs.ElecIonUniqueProfiles[i * TargetGroupCount + j]->makeReplica());
          addProfile(i, std::move(fc), j);
        }
    myParams = rhs.myParams;
    OutOfRangeValue = rhs.OutOfRangeValue;
  }

  std::string classIdentifier() const override { return "ElecIonSpin"; }

  void initialize(ParticleSystem& els)
  {
    ElecIonUniqueProfiles.resize(GroupCount * TargetGroupCount);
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
    assert(target_type < TargetGroupCount);
    if (target_type == -1)
      throw std::runtime_error(
          "ElecIonSpin::addProfile is not compatible with spin independent Correlator factors (target_type == -1");
    else
      ElecIonUniqueProfiles[source_group_id * TargetGroupCount + target_type] = std::move(newProfile);
  }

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
        auto gid   = IonSet.getGroupIndex(iat) * TargetGroupCount + P.getGroupIndex(iel);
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
    movedValue      = computeLogTerm(P, iat, P.getCrossDistTable(distTableID).getTempSeparations());
    return std::exp(static_cast<WaveAmplitude>(Vat[iat] - movedValue));
  }

  inline void computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values) override
  {
    for (int k = 0; k < ratio_values.size(); ++k)
      ratio_values[k] =
          std::exp(Vat[VP.refParticleIndex] - computeLogTerm(VP.getBasePS(), VP.refParticleIndex, VP.getCrossDistTable(distTableID).distanceRowAt(k)));
  }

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
        for (size_t j = 0; j < nt; ++j)
        {
          const auto profile_idx = IonSet.getGroupIndex(i) * TargetGroupCount + P.getGroupIndex(j);
          const int first(OutOfRangeValue[profile_idx].first);
          const int last(OutOfRangeValue[profile_idx].second);
          bool recalcProfile(false);
          for (int rcs = first; rcs < last; rcs++)
            if (recalc_flags[rcs] == true)
              recalcProfile = true;
          if (recalcProfile)
          {
            auto* func = ElecIonUniqueProfiles[profile_idx].get();
            if (func == nullptr)
              continue;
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


  inline scalarT computeLogTerm(const ParticleSystem& P, int iat, const SeparationRow& pair_separation)
  {
    scalarT valueSum(0);
    for (int jg = 0; jg < GroupCount; ++jg)
    {
      auto gid = jg * TargetGroupCount + P.getGroupIndex(iat);
      if (ElecIonUniqueProfiles[gid])
        valueSum +=
            ElecIonUniqueProfiles[gid]->sumPairValues(-1, IonSet.first(jg), IonSet.last(jg), pair_separation.data(), SepPacked.data());
    }
    return valueSum;
  }

  void computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values) override
  {
    const auto& pair_separation = P.getCrossDistTable(distTableID).getTempSeparations();
    movedValue            = scalarT(0);
    for (int ig = 0; ig < GroupCount; ++ig)
    {
      for (int jg = 0; jg < TargetGroupCount; ++jg)
      {
        auto gid = ig * TargetGroupCount + jg;
        if (ElecIonUniqueProfiles[gid] != nullptr)
          movedValue +=
              ElecIonUniqueProfiles[gid]->sumPairValues(-1, IonSet.first(ig), IonSet.last(ig), pair_separation.data(), SepPacked.data());
      }
    }

    for (int i = 0; i < NumElec; ++i)
      ratio_values[i] = std::exp(Vat[i] - movedValue);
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

  inline void computeDerivs(const ParticleSystem& P, int iat, const SeparationRow& pair_separation)
  {
    constexpr scalarT cnil(0);
    std::fill_n(U.data(), IonPopulation, cnil);
    std::fill_n(dU.data(), IonPopulation, cnil);
    std::fill_n(d2U.data(), IonPopulation, cnil);

    for (int jg = 0; jg < GroupCount; ++jg)
    {
      auto gid = TargetGroupCount * jg + P.getGroupIndex(iat);
      if (ElecIonUniqueProfiles[gid])
        ElecIonUniqueProfiles[gid]->evaluateVdl(-1, IonSet.first(jg), IonSet.last(jg), pair_separation.data(), U.data(), dU.data(),
                                           d2U.data(), SepPacked.data(), SepIndices.data());
    }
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
    auto cloned_ElecIonSpin = std::make_unique<ElecIonSpin<T>>(*this, tqp);
    return cloned_ElecIonSpin;
  }

  bool hasOptimizableOrbitals() const override { return true; }

  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) override
  {
    for (auto& radial_fn : ElecIonUniqueProfiles)
      optim_object_refs.push_back(*radial_fn);
  }

  void syncVariableIndices(const TunableParamSet& active) override
  {
    myParams.clear();
    for (auto& ElecIonUniqueProfile : ElecIonUniqueProfiles)
    {
      if (ElecIonUniqueProfile)
      {
        ElecIonUniqueProfile->myParams.resolveSlot(active);
        myParams.mergeFrom(ElecIonUniqueProfile->myParams);
      }
    }
    myParams.resolveSlot(active);
    const size_t VarCount = myParams.size();
    myParams.print(std::cout);
    if (VarCount)
    {
      OutOfRangeValue.resize(ElecIonUniqueProfiles.size());
      int paramBase = -1;
      for (int i = 0; i < myParams.size(); i++)
      {
        paramBase = myParams.ActiveSlots[i];
        if (paramBase != -1)
          break;
      }

      for (int i = 0; i < ElecIonUniqueProfiles.size(); ++i)
      {
        if (ElecIonUniqueProfiles[i] && ElecIonUniqueProfiles[i]->myParams.ActiveSlots.size())
        {
          OutOfRangeValue[i].first  = ElecIonUniqueProfiles[i]->myParams.ActiveSlots.front() - paramBase;
          OutOfRangeValue[i].second = ElecIonUniqueProfiles[i]->myParams.ActiveSlots.size() + OutOfRangeValue[i].first;
        }
        else
        {
          OutOfRangeValue[i].first = OutOfRangeValue[i].second = -1;
        }
      }
    }
    for (auto& ElecIonUniqueProfile : ElecIonUniqueProfiles)
      if (ElecIonUniqueProfile != nullptr)
        ElecIonUniqueProfile->syncVariableIndices(active);
  }


  inline SpatialDeriv computeSourceGradient(ParticleSystem& P, ParticleSystem& emitter, int src_idx) override
  {
    SpatialDeriv grad_result(0.0);
    const auto& ei_table(P.getCrossDistTable(distTableID));
    for (int iat = 0; iat < NumElec; ++iat)
    {
      const auto& pair_separation  = ei_table.distanceRowAt(iat);
      const auto& pair_displacements = ei_table.getShiftRow(iat);
      WorkFloatType r        = pair_separation[src_idx];
      WorkFloatType inv_radius     = 1.0 / r;
      PointVec dr        = pair_displacements[src_idx];
      auto gid          = emitter.getGroupIndex(src_idx) * TargetGroupCount + P.getGroupIndex(iat);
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
      WorkFloatType r        = pair_separation[src_idx];
      WorkFloatType inv_radius     = 1.0 / r;
      PointVec dr        = pair_displacements[src_idx];
      auto gid          = emitter.getGroupIndex(src_idx) * TargetGroupCount + P.getGroupIndex(iat);
      if (ElecIonUniqueProfiles[gid] != nullptr)
        U[src_idx] = ElecIonUniqueProfiles[gid]->tally_walker_energies(pair_separation[src_idx], dU[src_idx], d2U[src_idx], d3U[src_idx]);
      else
        throw std::runtime_error("J1OrbitalSoa::evaluateSourceDerivatives:  ElecIonUniqueProfiles[gid]==nullptr");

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
};


}
#endif
