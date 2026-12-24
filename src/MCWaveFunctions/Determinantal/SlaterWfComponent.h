

#ifndef SIMLIB_SLATERWF_WITHBASE_H
#define SIMLIB_SLATERWF_WITHBASE_H

#include "MCWaveFunctions/PsiPart.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"

namespace simlib
{
class SlaterDeterminantBase;
class TrialWFDerivEvaluator;

class SlaterWfComponent : public PsiPart
{
public:
  SlaterWfComponent(ParticleSystem& targetParticle,
            std::vector<std::unique_ptr<ORBITALSet>>&& orbitalsets,
            std::vector<std::unique_ptr<SlaterDeterminantBase>>&& spin_blocks,
            const std::string& impl_type_name = "SlaterWfComponent");

  ~SlaterWfComponent() override;

  std::string classIdentifier() const override { return "SlaterWfComponent"; }

  bool isAntisymmetric() const final { return true; }
  bool hasOptimizableOrbitals() const override;

  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) override;

  void syncVariableIndices(const TunableParamSet& active) override;

  void registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const override;

  LogPsiValue computeLogValue(const ParticleSystem& P,
                       ParticleSystem::ParticleDerivVec& G,
                       ParticleSystem::ParticleSecondDeriv& L) override;

  void batch_computeLogValue(const RefListWithHead<PsiPart>& component_ref_list,
                      const RefListWithHead<ParticleSystem>& particle_sets,
                      const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                      const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list) const override;

  LogPsiValue computeLogGradLap(const ParticleSystem& P,
                      ParticleSystem::ParticleDerivVec& G,
                      ParticleSystem::ParticleSecondDeriv& L,
                      bool fullrecompute) override;

  void batch_computeLogGradLap(const RefListWithHead<PsiPart>& component_ref_list,
                     const RefListWithHead<ParticleSystem>& particle_sets,
                     const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                     const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                     bool fullrecompute) const override;

  void rebuild_state(const ParticleSystem& P) override;

  void batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    const std::vector<bool>& rebuild_state) const override;

  void computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out) override;

  void declareWalkerFields(ParticleSystem& P, StateBufferType& buf) override;

  LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false) override;

  void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf) override;

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;

  void returnResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;

  void computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values) override;

  void computeSpinorRatios(const ProbeParticleSet& VP,
                            const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                            std::vector<ValueType>& ratio_values) override;

  void computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                   const TunableParamSet& optimizable_params,
                                   const std::vector<ValueType>& weight_values,
                                   const std::vector<ValueType>& coeff_ratio_vals,
                                   Vector<ValueType>& param_deriv_local_op) override;

  void computeWeightedSpinorDerivRatios(const ProbeParticleSet& VP,
                                         const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                         const TunableParamSet& optimizable_params,
                                         const std::vector<ValueType>& weight_values,
                                         const std::vector<ValueType>& coeff_ratio_vals,
                                         Vector<ValueType>& param_deriv_local_op) override;

  void batch_computeRatios(const RefListWithHead<PsiPart>& component_ref_list,
                         const RefListWithHead<const ProbeParticleSet>& vp_group,
                         std::vector<std::vector<ValueType>>& ratio_values) const override;

  void batch_computeSpinorRatios(const RefListWithHead<PsiPart>& component_ref_list,
                               const RefListWithHead<const ProbeParticleSet>& vp_group,
                               const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
                               std::vector<std::vector<ValueType>>& ratio_values) const final;

  WaveAmplitude ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient) override;

  WaveAmplitude ratioAndGradWithSpin(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient, ComplexNum& spin_derivative_iat) override;

  void batch_ratioAndGrad(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    int iat,
                    std::vector<WaveAmplitude>& ratio_values,
                    std::vector<SpatialDeriv>& grad_current) const override;

  void batch_ratioAndGradWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            std::vector<WaveAmplitude>& ratio_values,
                            std::vector<SpatialDeriv>& grad_current,
                            std::vector<ComplexNum>& spin_deriv_current) const override;

  SpatialDeriv computeGradient(ParticleSystem& P, int iat) override;

  SpatialDeriv computeGradientWithSpin(ParticleSystem& P, int iat, ComplexNum& spin_derivative) override;

  void batch_computeGradient(const RefListWithHead<PsiPart>& component_ref_list,
                   const RefListWithHead<ParticleSystem>& particle_sets,
                   int iat,
                   std::vector<SpatialDeriv>& grad_current) const override;

  void batch_computeGradientWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                           const RefListWithHead<ParticleSystem>& particle_sets,
                           int iat,
                           std::vector<SpatialDeriv>& grad_current,
                           std::vector<ComplexNum>& spin_deriv_current) const override;

  SpatialDeriv computeSourceGradient(ParticleSystem& P, ParticleSystem& src, int iat) override;

  SpatialDeriv computeSourceGradient(ParticleSystem& P,
                          ParticleSystem& src,
                          int iat,
                          FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
                          FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim) override;

  void revertMove(int iat) override;

  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false) override;

  void batch_commitOrRevertMove(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            const std::vector<bool>& accepted_flags,
                            bool allow_delayed_update = false) const override;

  void finishUpdates() override;

  void batch_finishUpdates(const RefListWithHead<PsiPart>& component_ref_list) const override;

  WaveAmplitude ratio(ParticleSystem& P, int iat) override;

  void batch_calcRatio(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    int iat,
                    std::vector<WaveAmplitude>& ratio_values) const override;

  std::unique_ptr<PsiPart> makeReplica(ParticleSystem& tqp) const override;

  void computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values) override;

  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& active,
                           Vector<ValueType>& logpsi_param_derivs,
                           Vector<ValueType>& param_deriv_local_op) override;

  void collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& active, Vector<ValueType>& logpsi_param_derivs) override;

  inline int getDetCount() const { return SpinBlocks.size(); }
  SlaterDeterminantBase& getSpinBlock(int i);
  const SlaterDeterminantBase& getSpinBlock(int i) const;
  ORBITALSet& getOrbitalSetRef(int i = 0);

private:
  inline int getBlockID(const int iat) const
  {
    int id = 0;
    while (iat > RangeEnd[id])
      id++;
    return id;
  }

  RefListWithHead<PsiPart> extract_spin_block_refs(
      int det_index,
      const RefListWithHead<PsiPart>& component_ref_list) const;

  RefListWithHead<PsiPart> particle_block_refs(
      int iat,
      const RefListWithHead<PsiPart>& component_ref_list) const;

  LogPsiValue sum_block_logs() const;

  template<typename OP>
  void for_each_spin_block(const RefListWithHead<PsiPart>& component_ref_list, OP&& op) const;

  template<typename OP>
  void with_particle_block(int iat, const RefListWithHead<PsiPart>& component_ref_list, OP&& op) const;

  std::vector<int> RangeEnd;

  const std::vector<std::unique_ptr<ORBITALSet>> orbitalsets_;

  const std::vector<std::unique_ptr<SlaterDeterminantBase>> SpinBlocks;
};
}
#endif
