

#ifndef SIMLIB_SLATEREXPANSIONFAST_ORBITAL_H
#define SIMLIB_SLATEREXPANSIONFAST_ORBITAL_H
#include <ConfigDefs.h>
#include "MCWaveFunctions/Determinantal/SlaterExpansionBase.h"
#include "MCWaveFunctions/Determinantal/MultiDetExpansion.h"
#include "MiscTools/TimerRegistry.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "WorkspacePool.h"

namespace simlib
{
class SlaterExpansionCached : public SlaterExpansionBase
{
public:
  WallTimer &SingleRatioTimer, &device_timer;
  WallTimer &GradTimer, &MoveGradTimer;
  WallTimer &GroupSetupTimer, &MatUpdateTimer, &AcceptRejectTimer, &FullEvaluationTimer;

  template<typename DT>
  using DeviceVector = Vector<DT, PageLockedMappedAllocator<DT>>;

  using OrbitalSetPtr   = ORBITALSet*;
  using IndexList = OrbitalTypeTraits<ValueType>::IndexList;
  using OrbitalValues = OrbitalTypeTraits<ValueType>::OrbitalValues;
  using OrbitalGradients  = OrbitalTypeTraits<ValueType>::OrbitalGradients;
  using SecondDerivMatrix  = OrbitalTypeTraits<ValueType>::SecondDerivMatrix;
  using OrbitalValueTable = OrbitalTypeTraits<ValueType>::OrbitalValueTable;
  using SecondDerivType    = OrbitalTypeTraits<ValueType>::SecondDerivType;
  using HessCube   = NdArray<SecondDerivType, 3>;
  using TripleDerivType     = FixedVector<SecondDerivType, CORE_DIM>;
  using TripleDerivVector   = Vector<TripleDerivType>;
  using TripleDerivMatrix   = Table2D<TripleDerivType>;
  using SampleConfig_t    = ParticleSystem::SampleConfig_t;


  SlaterExpansionCached(ParticleSystem& targetParticle,
                            std::vector<std::unique_ptr<MultiDetExpansion>>&& spin_blocks,
                            bool use_caching);

  ~SlaterExpansionCached() override;

  std::string classIdentifier() const override { return "SlaterExpansionCached"; }
  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) override;
  void syncVariableIndices(const TunableParamSet& active) override;

  void defineOptParams();

  inline const MultiDetExpansion& getSpinBlock(int i) const { return *SpinBlocks[i]; }
  inline int getBlockCount() const { return SpinBlocks.size(); };
  std::vector<TrialWFDerivEvaluator::DetExcitationView> getSpinBlockViews() const override;

  LogPsiValue evaluate_vdl_impl(const ParticleSystem& P,
                             ParticleSystem::ParticleDerivVec& grad_tmp,
                             ParticleSystem::ParticleSecondDeriv& lapl_tmp);

  LogPsiValue computeLogValue(const ParticleSystem& P,
                       ParticleSystem::ParticleDerivVec& G,
                       ParticleSystem::ParticleSecondDeriv& L) override;

  void calcIndividualBlockRatios(Vector<ValueType>& ratio_values) override;

  void setupGroup(ParticleSystem& P, int ig) override;

  void batch_setupGroup(const RefListWithHead<PsiPart>& component_ref_list,
                       const RefListWithHead<ParticleSystem>& particle_sets,
                       int ig) const override;

  SpatialDeriv computeGradient(ParticleSystem& P, int iat) override;
  SpatialDeriv computeGradientWithSpin(ParticleSystem& P, int iat, ComplexNum& spin_derivative) override;

  void batch_computeGradient(const RefListWithHead<PsiPart>& COMPONENT_ptr_list,
                   const RefListWithHead<ParticleSystem>& particle_list,
                   int iat,
                   std::vector<SpatialDeriv>& grad_current) const override;

  void batch_computeGradientWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                           const RefListWithHead<ParticleSystem>& particle_sets,
                           int iat,
                           std::vector<SpatialDeriv>& grad_current,
                           std::vector<ComplexNum>& spin_deriv_current) const override
  { batch_evalGradSpin_serialLoop(component_ref_list, particle_sets, iat, grad_current, spin_deriv_current); }

  void batch_ratioAndGrad(const RefListWithHead<PsiPart>& COMPONENT_ptr_list,
                    const RefListWithHead<ParticleSystem>& particle_list,
                    int iat,
                    std::vector<WaveAmplitude>& ratio_values,
                    std::vector<SpatialDeriv>& proposed_gradients) const override;

  void batch_ratioAndGradWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            std::vector<WaveAmplitude>& ratio_values,
                            std::vector<SpatialDeriv>& proposed_gradients,
                            std::vector<ComplexNum>& spin_deriv_new) const override
  { batch_ratioGradSpin_serialLoop(component_ref_list, particle_sets, iat, ratio_values, proposed_gradients, spin_deriv_new); }

  void batch_calcRatio(const RefListWithHead<PsiPart>& COMPONENT_ptr_list,
                    const RefListWithHead<ParticleSystem>& particle_list,
                    int iat,
                    std::vector<WaveAmplitude>& ratio_values) const override;

  WaveAmplitude ratio(ParticleSystem& P, int iat) override;
  WaveAmplitude ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient) override;
  WaveAmplitude ratioAndGradWithSpin(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient, ComplexNum& spin_derivative_iat) override;

  void computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values) override;

  void computeSpinorRatios(const ProbeParticleSet& VP,
                            const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                            std::vector<ValueType>& ratio_values) override;

  inline void batch_computeSpinorRatios(const RefListWithHead<PsiPart>& component_ref_list,
                                      const RefListWithHead<const ProbeParticleSet>& vp_group,
                                      const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
                                      std::vector<std::vector<ValueType>>& ratio_values) const override
  { batch_evalSpinorRatios_serialLoop(component_ref_list, vp_group, spin_factor_pair_list, ratio_values); }

  void computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values) override
  {
    throw std::runtime_error(" Need to implement SlaterExpansionCached::computeRatiosAllToOne. \n");
  }

  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false) override;
  void revertMove(int iat) override;

  void batch_commitOrRevertMove(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            const std::vector<bool>& accepted_flags,
                            bool allow_delayed_update = false) const override;

  void declareWalkerFields(ParticleSystem& P, StateBufferType& buf) override;
  LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false) override;
  void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf) override;

  void registerResources(WorkspacePool& resource_bundle) const override;
  void borrowResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;
  void returnResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;

  std::unique_ptr<PsiPart> makeReplica(ParticleSystem& tqp) const override;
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

  void registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const override;

  void initialize(std::unique_ptr<std::vector<std::vector<size_t>>> Coeff_config_map_in,
                  std::unique_ptr<std::vector<ValueType>> Coeff_in,
                  std::unique_ptr<TunableParamSet> coeff_vars_in,
                  std::unique_ptr<ConfigData> config_data_in,
                  bool opt_enabled,
                  bool Coeff_optimizable);

private:
  inline int getBlockID(const int iat) const
  {
    int id = 0;
    while (iat > RangeEnd[id])
      id++;
    return id;
  }

  WaveAmplitude computeGradient_impl(ParticleSystem& P, int iat, bool proposal_pos, SpatialDeriv& grad_at);
  static void batch_computeGradient_impl(const RefListWithHead<PsiPart>& COMPONENT_ptr_list,
                               const RefListWithHead<ParticleSystem>& particle_list,
                               int iat,
                               bool proposal_pos,
                               std::vector<WaveAmplitude>& trial_wf_list,
                               std::vector<SpatialDeriv>& grad_current);

  static void gatherBlockRatioPointers(const RefListWithHead<PsiPart>& component_ref_list,
                                       int det_index,
                                       bool proposal_pos,
                                       DeviceVector<const ValueType*>& ratio_ptrs);

  WaveAmplitude computeGradient_impl_nocache(ParticleSystem& P, int iat, bool proposal_pos, SpatialDeriv& grad_at);

  WaveAmplitude computeGradientWithSpin_impl(ParticleSystem& P, int iat, bool proposal_pos, SpatialDeriv& grad_at, ComplexNum& spin_grad_at);
  WaveAmplitude computeGradientWithSpin_impl_nocache(ParticleSystem& P,
                                               int iat,
                                               bool proposal_pos,
                                               SpatialDeriv& grad_at,
                                               ComplexNum& spin_grad_at);

  WaveAmplitude computeRatio_NewExpansion_to_NewRefBlock(int det_index) const;
  WaveAmplitude updateMoveRatio(int det_index, const WaveAmplitude& psi_new);

  void acceptProposedExpansion();

  void precomputeCoeffCross(const ParticleSystem& P, int ig);

  void evaluateBlockDerivatives(ParticleSystem& P,
                                                const TunableParamSet& optimizable_params,
                                                Vector<ValueType>& logpsi_param_derivs,
                                                Vector<ValueType>& param_deriv_local_op);

  void evaluateBlockDerivativesWF(ParticleSystem& P,
                                                  const TunableParamSet& optimizable_params,
                                                  Vector<ValueType>& logpsi_param_derivs);

  void evaluateParamDerivs(Vector<ValueType>& logpsi_param_derivs,
                              std::optional<unsigned> move_block_id = std::nullopt) const;

  std::vector<std::unique_ptr<MultiDetExpansion>> SpinBlocks;

  std::vector<int> RangeEnd;
  const bool use_caching_;

  WaveAmplitude expansion_ratio_;
  WaveAmplitude new_expansion_ratio_;

  size_t ActiveBlock;
  WaveAmplitude moveRatio;

  std::vector<DeviceVector<ValueType>> Coeff_cross;

  ParticleSystem::ParticleDerivVec myG, myGradTmp;
  ParticleSystem::ParticleSecondDeriv myL, myLaplTmp;
  std::vector<OrbitalValues> lapl_block_sums;

  ParticleSystem::ParticleDerivVec per_particle_grad;
  std::vector<Table2D<WorkFloatType>> block_dpsi, dLa;
  std::vector<NdArray<SpatialDeriv, CORE_DIM>> dGa;

  struct SlaterExpansionCachedBatchResource;
  WorkspaceHandle<SlaterExpansionCachedBatchResource> batch_scratch_handle_;

  RefListWithHead<MultiDetExpansion> extract_spin_block_refs(
      const RefListWithHead<PsiPart>& component_ref_list,
      int det_index) const
  {
    RefListWithHead<MultiDetExpansion> spin_block_list(
        *component_ref_list.getDowncastHead<SlaterExpansionCached>().SpinBlocks[det_index]);
    spin_block_list.reserve(component_ref_list.size());
    for (PsiPart& wfc : component_ref_list)
      spin_block_list.push_back(*static_cast<SlaterExpansionCached&>(wfc).SpinBlocks[det_index]);
    return spin_block_list;
  }
};

}
#endif
