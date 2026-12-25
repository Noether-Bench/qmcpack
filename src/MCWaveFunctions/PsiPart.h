

#ifndef SIMLIB_PSIPART_H
#define SIMLIB_PSIPART_H

#include <memory>
#include <array>
#include "ConfigDefs.h"
#include "SpatialSets/ParticleSystem.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalTypeTraits.h"
#include "TunableObject.h"
#include "type_traits/template_kinds.hpp"
#include "TrialWFGradients.hpp"

namespace simlib
{
class PsiPart;
class ProbeParticleSet;
class WorkspacePool;
class TrialWFDerivEvaluator;
class PsiPart : public MCTraits
{
public:
  enum
  {
    SINGLE_MOVE_RATIO,
    SINGLE_MOVE_FULL,
    SINGLE_MOVE_PARTIAL,
    WHOLE_WALKER,
    ALL_WALKERS
  };

  using SampleConfig_t     = ParticleSystem::SampleConfig_t;
  using StateBufferType = SampleConfig_t::WfStorage_t;
  using PooledValues   = SampleConfig_t::FlatBuffer_t;
  using RealTable_t = OrbitalTypeTraits<WorkFloatType>::OrbitalValueTable;
  using OrbitalValues  = OrbitalTypeTraits<ValueType>::OrbitalValues;
  using OrbitalValueTable  = OrbitalTypeTraits<ValueType>::OrbitalValueTable;
  using OrbitalGradTable   = OrbitalTypeTraits<ValueType>::OrbitalGradTable;
  using SecondDerivType     = OrbitalTypeTraits<ValueType>::SecondDerivType;
  using SecondDerivVector   = OrbitalTypeTraits<ValueType>::SecondDerivVector;

  using LogPsiValue = std::complex<FullTypes::WorkFloatType>;
  using WaveAmplitude = FullTypes::ValueType;

  int ScopeMode;
  size_t Wf_buffer_nbytes;

protected:
  const std::string estimator_name_;
  LogPsiValue log_amplitude_;

public:
  const LogPsiValue& get_cached_log() const { return log_amplitude_; }

  PsiPart(const std::string& obj_name = "");
  virtual ~PsiPart();

  virtual void verifyInvariants() const {}

  const std::string& displayName() const { return estimator_name_; }

  virtual std::string classIdentifier() const = 0;

  WaveAmplitude valueAt() const { return LogValueConverter<WaveAmplitude>::transformCoords(log_amplitude_); }

  virtual bool isAntisymmetric() const { return false; }

  virtual bool hasMultipleDeterminants() const { return false; }

  virtual void syncVariableIndices(const TunableParamSet& active);

  virtual void registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const;

  virtual LogPsiValue computeLogValue(const ParticleSystem& P,
                               ParticleSystem::ParticleDerivVec& G,
                               ParticleSystem::ParticleSecondDeriv& L) = 0;

  virtual void batch_computeLogValue(const RefListWithHead<PsiPart>& component_ref_list,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                              const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list) const;

  virtual void batch_computeLogPsiAllParticles(const RefListWithHead<PsiPart>& component_ref_list,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                                          const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                                          const std::vector<bool>& active_particle_mask) const;

  virtual void batch_commitOrRevertFullMove(const RefListWithHead<PsiPart>& component_ref_list,
                                                const RefListWithHead<ParticleSystem>& particle_sets,
                                                const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                                                const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                                                const std::vector<bool>& accept_flags) const;

  virtual void rebuild_state(const ParticleSystem& P);

  virtual void batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            const std::vector<bool>& rebuild_state) const;


  virtual void computeHessian(ParticleSystem& P, SecondDerivVector& hessian_out);

  virtual void setupGroup(ParticleSystem& P, int ig) {}

  virtual void batch_setupGroup(const RefListWithHead<PsiPart>& component_ref_list,
                               const RefListWithHead<ParticleSystem>& particle_sets,
                               int ig) const;

  virtual SpatialDeriv computeGradient(ParticleSystem& P, int iat);


  virtual SpatialDeriv computeGradientWithSpin(ParticleSystem& P, int iat, ComplexNum& spin_derivative) { return computeGradient(P, iat); }

  template<OffsetKind CT>
  void batch_computeGradient(const RefListWithHead<PsiPart>& component_ref_list,
                   const RefListWithHead<ParticleSystem>& particle_sets,
                   const int iat,
                   TrialWFGradients<CT>& grads_current) const;

  virtual void batch_computeGradient(const RefListWithHead<PsiPart>& component_ref_list,
                           const RefListWithHead<ParticleSystem>& particle_sets,
                           int iat,
                           std::vector<SpatialDeriv>& grad_current) const;

  virtual SpatialDeriv computeSourceGradient(ParticleSystem& P, ParticleSystem& emitter, int iat)
  {
    return SpatialDeriv();
  }

  virtual SpatialDeriv computeSourceGradient(ParticleSystem& P,
                                  ParticleSystem& emitter,
                                  int iat,
                                  FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
                                  FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim)
  {
    return SpatialDeriv();
  }


  virtual ValueType evalStrainLogDeriv(const ParticleSystem& P,
                                   const int mu,
                                   const int nu,
                                   ParticleSystem::ParticleDerivVec& G,
                                   ParticleSystem::ParticleSecondDeriv& L);
  virtual WaveAmplitude ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient);

  virtual WaveAmplitude ratioAndGradWithSpin(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient, ComplexNum& spin_derivative_iat)
  {
    return ratioAndGrad(P, iat, single_move_gradient);
  }

  template<OffsetKind CT>
  void batch_ratioAndGrad(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    int iat,
                    std::vector<WaveAmplitude>& ratio_values,
                    TrialWFGradients<CT>& proposed_gradients) const;

  virtual void batch_ratioAndGrad(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            std::vector<WaveAmplitude>& ratio_values,
                            std::vector<SpatialDeriv>& proposed_gradients) const;

  virtual void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false) = 0;

  virtual void batch_commitOrRevertMove(const RefListWithHead<PsiPart>& component_ref_list,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    int iat,
                                    const std::vector<bool>& accepted_flags,
                                    bool allow_delayed_update = false) const;

  virtual void finishUpdates() {}

  virtual void batch_finishUpdates(const RefListWithHead<PsiPart>& component_ref_list) const;

  virtual void revertMove(int iat) = 0;

  virtual WaveAmplitude ratio(ParticleSystem& P, int iat) = 0;

  virtual void batch_calcRatio(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            std::vector<WaveAmplitude>& ratio_values) const;

  virtual LogPsiValue computeLogGradLap(const ParticleSystem& P,
                              ParticleSystem::ParticleDerivVec& G,
                              ParticleSystem::ParticleSecondDeriv& L,
                              bool fullrecompute);

  virtual void batch_computeLogGradLap(const RefListWithHead<PsiPart>& component_ref_list,
                             const RefListWithHead<ParticleSystem>& particle_sets,
                             const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                             const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                             bool fullrecompute) const;

  virtual void declareWalkerFields(ParticleSystem& P, StateBufferType& buf) = 0;

  virtual LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false) = 0;

  virtual void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf) = 0;

  virtual void registerResources(WorkspacePool& resource_bundle) const {}

  virtual void borrowResource(WorkspacePool& resource_bundle,
                               const RefListWithHead<PsiPart>& component_ref_list) const
  {}

  virtual void returnResource(WorkspacePool& resource_bundle,
                               const RefListWithHead<PsiPart>& component_ref_list) const
  {}

  virtual std::unique_ptr<PsiPart> makeReplica(ParticleSystem& tqp) const;

  virtual WorkFloatType KineticEnergyCorrection();

  virtual bool hasOptimizableOrbitals() const { return false; }

  virtual void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs);

  virtual void collectOptimizerDerivs(ParticleSystem& P,
                                   const TunableParamSet& optimizable_params,
                                   Vector<ValueType>& logpsi_param_derivs,
                                   Vector<ValueType>& param_deriv_local_op) = 0;

  virtual void collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& optimizable_params, Vector<ValueType>& logpsi_param_derivs);

  virtual void wrapUpOptimization() {}

  virtual void computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values);

  virtual void computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values);

  virtual void computeSpinorRatios(const ProbeParticleSet& VP,
                                    const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                    std::vector<ValueType>& ratio_values);

  virtual void batch_computeRatios(const RefListWithHead<PsiPart>& component_ref_list,
                                 const RefListWithHead<const ProbeParticleSet>& vp_group,
                                 std::vector<std::vector<ValueType>>& ratio_values) const;

  virtual void batch_computeSpinorRatios(const RefListWithHead<PsiPart>& component_ref_list,
                                       const RefListWithHead<const ProbeParticleSet>& vp_group,
                                       const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
                                       std::vector<std::vector<ValueType>>& ratio_values) const;

  virtual void fillStrainRatios(const ProbeParticleSet& VP,
                                         const int mu,
                                         const int nu,
                                         std::vector<ValueType>& ratio_values,
                                         std::vector<ValueType>& deriv_ratios);

  virtual void fillStrainRatiosAll(const ProbeParticleSet& VP,
                                            std::vector<ValueType>& ratio_values,
                                            std::array<std::vector<ValueType>, CORE_DIM * CORE_DIM>& deriv_ratios);

  virtual void computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                           const TunableParamSet& optimizable_params,
                                           const std::vector<ValueType>& weight_values,
                                           const std::vector<ValueType>& coeff_ratio_vals,
                                           Vector<ValueType>& param_deriv_local_op);

  virtual void computeWeightedSpinorDerivRatios(const ProbeParticleSet& VP,
                                                 const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                                 const TunableParamSet& optimizable_params,
                                                 const std::vector<ValueType>& weight_values,
                                                 const std::vector<ValueType>& coeff_ratio_vals,
                                                 Vector<ValueType>& param_deriv_local_op);

  virtual void batch_computeGradientWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                   int iat,
                                   std::vector<SpatialDeriv>& grad_current,
                                   std::vector<ComplexNum>& spin_deriv_current) const;

  virtual void batch_ratioAndGradWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    int iat,
                                    std::vector<WaveAmplitude>& ratio_values,
                                    std::vector<SpatialDeriv>& proposed_gradients,
                                    std::vector<ComplexNum>& spin_deriv_new) const;

protected:
  void batch_evalGradSpin_serialLoop(const RefListWithHead<PsiPart>& component_ref_list,
                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                      int iat,
                                      std::vector<SpatialDeriv>& grad_current,
                                      std::vector<ComplexNum>& spin_deriv_current) const;

  void batch_ratioGradSpin_serialLoop(const RefListWithHead<PsiPart>& component_ref_list,
                                       const RefListWithHead<ParticleSystem>& particle_sets,
                                       int iat,
                                       std::vector<WaveAmplitude>& ratio_values,
                                       std::vector<SpatialDeriv>& proposed_gradients,
                                       std::vector<ComplexNum>& spin_deriv_new) const;

  void batch_evalSpinorRatios_serialLoop(const RefListWithHead<PsiPart>& component_ref_list,
                                          const RefListWithHead<const ProbeParticleSet>& vp_group,
                                          const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
                                          std::vector<std::vector<ValueType>>& ratio_values) const;
};

template<>
void PsiPart::batch_computeGradient<OffsetKind::POS>(const RefListWithHead<PsiPart>& component_ref_list,
                                                     const RefListWithHead<ParticleSystem>& particle_sets,
                                                     const int iat,
                                                     TrialWFGradients<OffsetKind::POS>& grads_current) const;
template<>
void PsiPart::batch_computeGradient<OffsetKind::SPIN_AUGMENTED>(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<ParticleSystem>& particle_sets,
    const int iat,
    TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& grads_current) const;

template<>
void PsiPart::batch_ratioAndGrad<OffsetKind::POS>(const RefListWithHead<PsiPart>& component_ref_list,
                                                  const RefListWithHead<ParticleSystem>& particle_sets,
                                                  int iat,
                                                  std::vector<WaveAmplitude>& ratio_values,
                                                  TrialWFGradients<OffsetKind::POS>& proposed_gradients) const;
template<>
void PsiPart::batch_ratioAndGrad<OffsetKind::SPIN_AUGMENTED>(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<ParticleSystem>& particle_sets,
    int iat,
    std::vector<WaveAmplitude>& ratio_values,
    TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& proposed_gradients) const;
}
#endif
