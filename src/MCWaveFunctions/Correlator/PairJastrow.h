#ifndef SIMLIB_PAIRJASTROW_OMPTARGET_H
#define SIMLIB_PAIRJASTROW_OMPTARGET_H

#include <map>
#include <numeric>
#include "ConfigDefs.h"
#include "MCWaveFunctions/PsiPart.h"
#include <WorkspaceHandle.h>
#include "SpatialSets/Distances/SeparationTable.h"
#include "FarField/FourierDensity.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "PairKineticCorrection.h"
#include "RadialEvaluator.h"

namespace simlib
{

template<typename T>
struct PairJastrowMultiWalkerMem;

template<typename T>
class PairJastrow : public PsiPart
{
public:
  using scalarT = T;
  using spatialT = FixedVector<scalarT, DIM>;
  using SeparationRow  = SeparationTable::SeparationRow;
  using ShiftRow = SeparationTable::ShiftRow;

  using ElecGradVec  = Vector<FullTypes::SpatialDeriv>;
  using ElecValueVec = Vector<FullTypes::ValueType>;

protected:
  const size_t N;
  const size_t GroupCount;
  const size_t ndim;
  const scalarT lap_factor;

private:
  const bool offload_enabled_;

  void resizeWorkBuffers();

  const size_t N_aligned;
  Vector<int, PageLockedMappedAllocator<int>> source_species_ids;
  WorkFloatType MoveDeltaU;
  WorkFloatType KineticCorr;
  Vector<scalarT, simd_default_allocator<scalarT>> Uat;
  SoaStorage<scalarT, DIM, simd_default_allocator<scalarT>> perElecGrad;
  Vector<scalarT, simd_default_allocator<scalarT>> lapU;
  scalarT proposed_u_total;
  simd_vector<scalarT> proposed_value, cur_u_dr, cur_u_ddr;
  simd_vector<scalarT> old_u_val, old_u_dr, old_u_ddr;
  simd_vector<scalarT> SepPacked;
  simd_vector<int> SepIndices;
  std::map<std::string, std::unique_ptr<RadialEvaluator<T>>> UniquePairFuncs;
  std::vector<RadialEvaluator<T>*> F;
  TunableParamSet myParams;

  const int dist_table_idx_;
  PairKineticCorrection<WorkFloatType> pair_kinetic_helper;

  std::vector<std::pair<int, int>> OutOfRangeValue;
  Vector<WorkFloatType> paramLogDeriv;

  std::vector<ElecGradVec> paramGradLog;
  std::vector<ElecValueVec> paramLapLog;

  WorkspaceHandle<PairJastrowMultiWalkerMem<WorkFloatType>> batch_mem_handle_;

  void resizeParamVectors()
  {
    paramLogDeriv.resize(myParams.size());
    paramGradLog.resize(myParams.size(), ElecGradVec(N));
    paramLapLog.resize(myParams.size(), ElecValueVec(N));
  }

  FullTypes::WorkFloatType computeGradLap(ParticleSystem::ParticleDerivVec& G, ParticleSystem::ParticleSecondDeriv& L) const;

  scalarT computeLogTerm(const ParticleSystem& P, int iat, const SeparationRow& pair_separation);

  void computeDerivs(const ParticleSystem& P,
                 int iat,
                 const SeparationRow& pair_separation,
                 simd_vector<scalarT>& u,
                 simd_vector<scalarT>& du,
                 simd_vector<scalarT>& d2u,
                 bool upperOnly = false);

  spatialT sumGradientTerms(const scalarT* restrict du, const ShiftRow& pair_displacements) const;

  const RadialEvaluator<T>* const* groupFunctors(int ig) const { return F.data() + ig * GroupCount; }

  void computeProposedRatios(const RefListWithHead<PsiPart>& component_ref_list,
                             const RefListWithHead<ParticleSystem>& particle_sets,
                             int iat,
                             std::vector<WaveAmplitude>& ratio_values) const;

public:
  PairJastrow(const std::string& obj_name, ParticleSystem& p, bool offload_enabled);
  PairJastrow(const PairJastrow& rhs) = delete;
  ~PairJastrow() override;

  void addProfile(int ia, int ib, std::unique_ptr<RadialEvaluator<T>> j);

  void verifyInvariants() const override;

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;

  void returnResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;

  bool hasOptimizableOrbitals() const override { return true; }
  std::string classIdentifier() const override { return "PairJastrow"; }
  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) override;
  void syncVariableIndices(const TunableParamSet& active) override;

  inline void wrapUpOptimization() override { KineticCorr = pair_kinetic_helper.computeKineticCorr(); }

  std::unique_ptr<PsiPart> makeReplica(ParticleSystem& tqp) const override;

  LogPsiValue computeLogValue(const ParticleSystem& P,
                       ParticleSystem::ParticleDerivVec& G,
                       ParticleSystem::ParticleSecondDeriv& L) override;
  void batch_computeLogValue(const RefListWithHead<PsiPart>& component_ref_list,
                      const RefListWithHead<ParticleSystem>& particle_sets,
                      const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                      const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list) const override;

  void computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out) override;

  void rebuild_state(const ParticleSystem& P) override;
  void batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    const std::vector<bool>& rebuild_state) const override;

  WaveAmplitude ratio(ParticleSystem& P, int iat) override;
  void batch_calcRatio(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    int iat,
                    std::vector<WaveAmplitude>& ratio_values) const override;

  void computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values) override;
  void computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values) override;

  void batch_computeRatios(const RefListWithHead<PsiPart>& component_ref_list,
                         const RefListWithHead<const ProbeParticleSet>& vp_group,
                         std::vector<std::vector<ValueType>>& ratio_values) const override;

  SpatialDeriv computeGradient(ParticleSystem& P, int iat) override;

  WaveAmplitude ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient) override;
  void batch_ratioAndGrad(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    int iat,
                    std::vector<WaveAmplitude>& ratio_values,
                    std::vector<SpatialDeriv>& proposed_gradients) const override;

  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false) override;
  void batch_commitOrRevertMove(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            const std::vector<bool>& accepted_flags,
                            bool allow_delayed_update = false) const override;

  inline void revertMove(int iat) override {}

  LogPsiValue computeLogGradLap(const ParticleSystem& P,
                      ParticleSystem::ParticleDerivVec& G,
                      ParticleSystem::ParticleSecondDeriv& L,
                      bool fullrecompute = false) override;
  void batch_computeLogGradLap(const RefListWithHead<PsiPart>& component_ref_list,
                     const RefListWithHead<ParticleSystem>& particle_sets,
                     const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                     const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                     bool fullrecompute) const override;

  void declareWalkerFields(ParticleSystem& P, StateBufferType& buf) override;

  void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf) override;

  LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false) override;

  const std::vector<RadialEvaluator<T>*>& getPairFunctorList() const { return F; }

  std::pair<int, int> getComponentRange(int index) { return OutOfRangeValue.at(index); }

  TunableParamSet& getComponentParams() { return myParams; }

  inline WorkFloatType KineticTailCorrUpdate() { return KineticCorr = pair_kinetic_helper.computeKineticCorr(); }

  inline WorkFloatType KineticEnergyCorrection() override { return KineticCorr; }

  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& active,
                           Vector<ValueType>& logpsi_param_derivs,
                           Vector<ValueType>& param_deriv_local_op) override;

  void collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& active, Vector<ValueType>& logpsi_param_derivs) override;

  void computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                   const TunableParamSet& optimizable_params,
                                   const std::vector<ValueType>& weight_values,
                                   const std::vector<ValueType>& coeff_ratio_vals,
                                   Vector<ValueType>& param_deriv_local_op) override;

  ValueType evalStrainLogDeriv(const ParticleSystem& P,
                           const int mu,
                           const int nu,
                           ParticleSystem::ParticleDerivVec& G,
                           ParticleSystem::ParticleSecondDeriv& L) override;

  void fillStrainRatios(const ProbeParticleSet& VP,
                                 const int mu,
                                 const int nu,
                                 std::vector<ValueType>& ratio_values,
                                 std::vector<ValueType>& deriv_ratios) override;

  void fillStrainRatiosAll(const ProbeParticleSet& VP,
                                    std::vector<ValueType>& ratio_values,
                                    std::array<std::vector<ValueType>, CORE_DIM * CORE_DIM>& deriv_ratios) override;
};

extern template class PairJastrow<MCTraits::WorkFloatType>;
}
#endif
