

#ifndef SIMLIB_EEIJASTROW_OPTIMIZED_SOA_H
#define SIMLIB_EEIJASTROW_OPTIMIZED_SOA_H
#include "ConfigDefs.h"
#include "MCWaveFunctions/PsiPart.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/ProbeParticleSet.h"
#include "CPU/VECTORIZED/simd_default_allocator.hpp"
#include "CPU/VECTORIZED/algorithm.hpp"
#include "ThreeBodyFunctor3D.h"
#include <map>
#include <numeric>
#include <memory>

namespace simlib
{
template<class FT>
class ThreeBodyJastrowSoA : public PsiPart
{
  using scalarT = typename FT::component_type;
  using spatialT = FixedVector<scalarT, CORE_DIM>;
  using SeparationRow  = SeparationTable::SeparationRow;
  using ShiftRow = SeparationTable::ShiftRow;

  const int elec_elec_table_ID_;
  const int elec_ion_table_ID_;
  int NumElec, IonTotal;
  size_t Electron_count_padded;
  int numElecGroups, numIonGroups;
  const ParticleSystem& IonSet;
  WorkFloatType MoveDeltaU;

  Vector<scalarT> Uat, oldPartnerU, newPartnerU;
  using grad_soa_type = SoaStorage<scalarT, CORE_DIM>;
  grad_soa_type perElecGrad, oldPartnerGrad, newPartnerGrad;
  Vector<scalarT> lapU, oldPartnerLap, newPartnerLap;
  scalarT proposed_u_total, cur_lap_u;
  spatialT proposed_grad_total, temp_grad_u;

  NdArray<FT*, 3> F;
  std::map<std::string, std::unique_ptr<FT>> TripletFunctorMap;
  TunableParamSet myParams;

  std::vector<scalarT> Ion_radius_limit;
  NdArray<std::vector<int>, 2> elecs_in_cutoff;
  NdArray<std::vector<scalarT>, 2> elecs_in_cutoff_dist;
  NdArray<std::vector<spatialT>, 2> elecs_in_cutoff_disp;
  std::vector<int> near_ion_list_old, nearby_ions_new, probe_nearby_ions;

  size_t ScratchLen;
  simd_vector<scalarT> Packed_separation_jk, Dist_partner_ion_Packed, Dist_mover_ion_Packed;
  std::vector<int> Elec_index_k;
  grad_soa_type Packed_offset_jk, Disp_mover_ion_Packed, Disp_partner_ion_Packed;
  SoaStorage<scalarT, FT::NUM_VDL_CHANNELS> mVDL;

  NdArray<int, 3> FunctorIndex;
  std::vector<FT*> DistinctFunctors;

  void buildFunctorSlotMap();

  FullTypes::WorkFloatType computeGradLap(ParticleSystem::ParticleDerivVec& G, ParticleSystem::ParticleSecondDeriv& L) const
  {
    for (int iat = 0; iat < NumElec; ++iat)
    {
      G[iat] += perElecGrad[iat];
      L[iat] += lapU[iat];
    }
    return -0.5 * simd::reduce_sum_n(Uat.data(), NumElec, FullTypes::WorkFloatType());
  }

public:
  using FunctorModelType = FT;

  ThreeBodyJastrowSoA(const std::string& obj_name, const ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_set);

  std::string classIdentifier() const override { return "ThreeBodyJastrowSoA"; }

  std::unique_ptr<PsiPart> makeReplica(ParticleSystem& electron_particle_set) const override;

  void init(ParticleSystem& p);

  void addProfile(int ionGroup, int elecGroupFirst, int elecGroupSecond, std::unique_ptr<FT> j);

  void verify_coverage();

  bool hasOptimizableOrbitals() const override { return true; }

  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) override
  {
    for (auto& [key, radial_fn] : TripletFunctorMap)
      optim_object_refs.push_back(*radial_fn);
  }

  void syncVariableIndices(const TunableParamSet& active) override;

  void collect_cutoff_lists(const ParticleSystem& P);

  LogPsiValue computeLogValue(const ParticleSystem& P,
                       ParticleSystem::ParticleDerivVec& G,
                       ParticleSystem::ParticleSecondDeriv& L) override
  {
    rebuild_state(P);
    return log_amplitude_ = computeGradLap(G, L);
  }

  void computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out) override;

  WaveAmplitude ratio(ParticleSystem& P, int iat) override;

  void computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values) override;

  void computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values) override;

  SpatialDeriv computeGradient(ParticleSystem& P, int iat) override { return SpatialDeriv(perElecGrad[iat]); }

  WaveAmplitude ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient) override;

  inline void revertMove(int iat) override {}

  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false) override;

  void rebuild_state(const ParticleSystem& P) override;

  void batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    const std::vector<bool>& rebuild_state) const override;

  scalarT computeLogTerm(const ParticleSystem& P,
                int jel,
                int jg,
                const SeparationRow& moverIonDists,
                const SeparationRow& moverElecDists,
                std::vector<int>& nearby_ions);

  void triplet_block_evaluate(const ParticleSystem& P,
                        const FT& tripletFunctor,
                        int packed_count,
                        scalarT& Uj,
                        spatialT& dUj,
                        scalarT& moverLapU,
                        Vector<scalarT>& Uk,
                        grad_soa_type& dUk,
                        Vector<scalarT>& partnerLapU);

  void computeDerivs(const ParticleSystem& P,
                 int jel,
                 const SeparationRow& moverIonDists,
                 const ShiftRow& moverIonDisps,
                 const SeparationRow& moverElecDists,
                 const ShiftRow& moverElecDisps,
                 scalarT& Uj,
                 spatialT& dUj,
                 scalarT& moverLapU,
                 Vector<scalarT>& Uk,
                 grad_soa_type& dUk,
                 Vector<scalarT>& partnerLapU,
                 std::vector<int>& nearby_ions,
                 bool upperOnly = false);

  void declareWalkerFields(ParticleSystem& P, StateBufferType& buf) override;

  inline LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false) override
  {
    log_amplitude_ = computeGradLap(P.G, P.L);
    buf.forward(Wf_buffer_nbytes);
    return log_amplitude_;
  }

  inline void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf) override
  {
    Uat.attachExternal(buf.lendSlice<scalarT>(NumElec), NumElec);
    perElecGrad.attachExternal(NumElec, Electron_count_padded, buf.lendSlice<scalarT>(Electron_count_padded * CORE_DIM));
    lapU.attachExternal(buf.lendSlice<scalarT>(NumElec), NumElec);
    collect_cutoff_lists(P);
  }

  LogPsiValue computeLogGradLap(const ParticleSystem& P,
                      ParticleSystem::ParticleDerivVec& G,
                      ParticleSystem::ParticleSecondDeriv& L,
                      bool fullrecompute = false) override
  { return log_amplitude_ = computeGradLap(G, L); }

  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& optimizable_params,
                           Vector<ValueType>& logpsi_param_derivs,
                           Vector<ValueType>& param_deriv_local_op) override;

  void collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& optimizable_params, Vector<ValueType>& logpsi_param_derivs) override;

  void computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                   const TunableParamSet& optimizable_params,
                                   const std::vector<ValueType>& weight_values,
                                   const std::vector<ValueType>& coeff_ratio_vals,
                                   Vector<ValueType>& param_deriv_local_op) override;

  SpatialDeriv computeSourceGradient(ParticleSystem& P, ParticleSystem& emitter, int src_idx) override;

  SpatialDeriv computeSourceGradient(ParticleSystem& P,
                          ParticleSystem& emitter,
                          int src_idx,
                          FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
                          FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim) override;

  void fillStrainRatios(const ProbeParticleSet& VP,
                                 const int mu,
                                 const int nu,
                                 std::vector<ValueType>& ratio_values,
                                 std::vector<ValueType>& deriv_ratios) override;

  ValueType evalStrainLogDeriv(const ParticleSystem& P,
                           const int mu,
                           const int nu,
                           ParticleSystem::ParticleDerivVec& G,
                           ParticleSystem::ParticleSecondDeriv& L) override;
};

extern template class ThreeBodyJastrowSoA<ThreeBodyFunctor3D>;

}
#endif
