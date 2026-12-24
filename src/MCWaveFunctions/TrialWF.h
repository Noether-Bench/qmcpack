

#ifndef SIMLIB_TRIAL_WF_H
#define SIMLIB_TRIAL_WF_H

#include "Transport/MpiContextHolder.h"
#include "SpatialSets/ProbeParticleSet.h"
#include "MCWaveFunctions/PsiPart.h"
#include "MiscTools/TimerRegistry.h"
#include "type_traits/template_kinds.hpp"
#include "Collections/MinimalCollections/ParamTable.hpp"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"
#include "TrialWFGradients.hpp"
#include "MiscTools/ComputeConfig.h"


namespace simlib
{
class SlaterWfComponent;
class SlaterExpansionBase;
class TrialWFDerivEvaluator;

class TrialWF
{
public:
  using WorkFloatType    = PsiPart::WorkFloatType;
  using ComplexNum = PsiPart::ComplexNum;

#ifndef NDEBUG
  using FullReal = PsiPart::FullReal;
#endif

  using ValueType    = PsiPart::ValueType;
  using OrbitalValues  = PsiPart::OrbitalValues;
  using SpatialDeriv     = PsiPart::SpatialDeriv;
  using PooledValues   = PsiPart::PooledValues;
  using StateBufferType = PsiPart::StateBufferType;
  using SecondDerivType     = PsiPart::SecondDerivType;
  using SecondDerivVector   = PsiPart::SecondDerivVector;
  using LogPsiValue     = PsiPart::LogPsiValue;
  using WaveAmplitude     = PsiPart::WaveAmplitude;

  using OrbitalByName = ORBITALSet::OrbitalByName;

  enum class ComponentFilter
  {
    ALL,
    FERMION_ONLY,
    NON_FERMION_ONLY
  };

  ParticleSystem::ParticleDerivVec G;
  ParticleSystem::ParticleSecondDeriv L;

  TrialWF(const ComputeConfig& runtime_settings, const std::string_view attribute_name = "old_phase", bool tasking_enabled = false);

  TrialWF(const TrialWF&) = delete;
  TrialWF& operator=(const TrialWF&) = delete;

  ~TrialWF();

  inline void setPhaseAngle(WorkFloatType PhaseAngle_new) { PhaseAngle = PhaseAngle_new; }
  inline WorkFloatType readPhaseAngle() const { return PhaseAngle; }
  inline int size() const { return Z.size(); }
  void collectLogValues(std::vector<WorkFloatType>& component_log_values);
  void collectPhases(std::vector<WorkFloatType>& phase_out);

  inline void clearPhaseDiff() { PhaseChange = 0.0; }
  inline void setLogMagnitude(WorkFloatType LogMagnitude_new) { log_magnitude_ = LogMagnitude_new; }
  inline WorkFloatType getPhaseChange() const { return PhaseChange; }
  inline WorkFloatType readLogAmplitude() const { return log_magnitude_; }

  void attachGroupComponent(std::unique_ptr<PsiPart>&& new_component);

  bool put(xmlNodePtr cur);


  UniqueTunableRefs gatherOptimizableRefs();

  void registerOptVariables(TunableParamSet& o);

  void syncVariableIndices(const TunableParamSet& o);

  void syncOptParameters(const TunableParamSet& active);


  void logOptimizerStatus(std::ostream& os);

  void initializeTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const;

  TrialWFDerivEvaluator& getOrCreateTrialWFFastDerivWrapper(const ParticleSystem& P);

  WorkFloatType computeLogValue(ParticleSystem& P);

  static void batch_computeLogValue(const RefListWithHead<TrialWF>& wavefunction_batch,
                             const RefListWithHead<ParticleSystem>& particle_sets);

  static void batch_computeLogPsiAllParticles(const RefListWithHead<TrialWF>& wavefunction_batch,
                                         const RefListWithHead<ParticleSystem>& particle_sets,
                                         const std::vector<bool>& active_particle_mask);

  static void batch_commitOrRevertFullMove(const RefListWithHead<TrialWF>& wavefunction_batch,
                                               const RefListWithHead<ParticleSystem>& particle_sets,
                                               const std::vector<bool>& accept_flags);

  void rebuild_state(const ParticleSystem& P);

  static void batch_rebuildState(const RefListWithHead<TrialWF>& wavefunction_batch,
                           const RefListWithHead<ParticleSystem>& particle_sets,
                           const std::vector<bool>& rebuild_state);


  WorkFloatType computeLogChange(ParticleSystem& P, bool rebuild_state = false);

  void computeLogChangeSetup(ParticleSystem& P,
                             WorkFloatType& logpsi_frozen,
                             WorkFloatType& logpsi_optimizable,
                             ParticleSystem::ParticleDerivVec& frozenGradient,
                             ParticleSystem::ParticleSecondDeriv& frozenLaplacian);

  static void batch_computeLogChangeSetup(const RefListWithHead<TrialWF>& wavefunction_batch,
                                       const RefListWithHead<ParticleSystem>& particle_sets,
                                       std::vector<WorkFloatType>& logpsi_frozen_list,
                                       std::vector<WorkFloatType>& logpsi_optimizable_list,
                                       RefList<ParticleSystem::ParticleDerivVec>& frozen_gradient_list,
                                       RefList<ParticleSystem::ParticleSecondDeriv>& frozen_laplacian_list);



  static void batch_computeLogChange(const RefListWithHead<TrialWF>& wavefunction_batch,
                                  const RefListWithHead<ParticleSystem>& particle_sets,
                                  std::vector<WorkFloatType>& logpsi_per_walker,
                                  RefList<ParticleSystem::ParticleDerivVec>& scratch_grad_refs,
                                  RefList<ParticleSystem::ParticleSecondDeriv>& scratch_laplacian_refs,
                                  bool rebuild_state = false);


  ValueType computeRatio(ParticleSystem& P, int iat, ComponentFilter ct = ComponentFilter::ALL);

  static void batch_calcRatio(const RefListWithHead<TrialWF>& wavefunction_batch,
                           const RefListWithHead<ParticleSystem>& particle_sets,
                           int iat,
                           std::vector<WaveAmplitude>& ratio_values,
                           ComponentFilter ct = ComponentFilter::ALL);

  void computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values, ComponentFilter ct = ComponentFilter::ALL);

  void computeSpinorRatios(const ProbeParticleSet& VP,
                            const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                            std::vector<ValueType>& ratio_values) const;

  static void batch_computeRatios(const RefListWithHead<TrialWF>& wavefunction_batch,
                                const RefListWithHead<const ProbeParticleSet>& Virtual_set_list,
                                const RefList<std::vector<ValueType>>& ratio_vec_list,
                                ComponentFilter ct = ComponentFilter::ALL);

  static void batch_computeSpinorRatios(const RefListWithHead<TrialWF>& wavefunction_batch,
                                      const RefListWithHead<const ProbeParticleSet>& Virtual_set_list,
                                      const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
                                      const RefList<std::vector<ValueType>>& ratio_vec_list);

  void computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                   const TunableParamSet& optimizable_params,
                                   const std::vector<ValueType>& weight_values,
                                   std::vector<ValueType>& ratio_values,
                                   Vector<ValueType>& param_deriv_local_op);

  void computeWeightedSpinorDerivRatios(const ProbeParticleSet& VP,
                                         const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                         const TunableParamSet& optimizable_params,
                                         std::vector<ValueType>& ratio_values,
                                         Vector<ValueType>& param_deriv_local_op);

  void printGradientLaplacian(ParticleSystem::ParticleDerivVec& G, ParticleSystem::ParticleSecondDeriv& L, std::string tag = "GL");

  SpatialDeriv computeSourceGradient(ParticleSystem& P, ParticleSystem& emitter, int iat);
  SpatialDeriv computeSourceGradient(ParticleSystem& P,
                          ParticleSystem& emitter,
                          int iat,
                          FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
                          FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim);

  ValueType computeRatioGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient);

  ValueType computeRatioGradWithSpin(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient, ComplexNum& spin_derivative_iat);

  template<OffsetKind CT>
  static void batch_computeRatioGrad(const RefListWithHead<TrialWF>& wavefunction_batch,
                               const RefListWithHead<ParticleSystem>& particle_sets,
                               int iat,
                               std::vector<WaveAmplitude>& ratio_values,
                               TrialWFGradients<CT>& particle_gradient);

  void setupGroup(ParticleSystem& P, int ig);
  static void batch_setupGroup(const RefListWithHead<TrialWF>& wavefunction_batch,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              int ig);

  SpatialDeriv computeGradient(ParticleSystem& P, int iat);

  SpatialDeriv computeGradientWithSpin(ParticleSystem& P, int iat, ComplexNum& spin_derivative);

  template<OffsetKind CT>
  static void batch_computeGradient(const RefListWithHead<TrialWF>& wavefunction_batch,
                          const RefListWithHead<ParticleSystem>& particle_sets,
                          int iat,
                          TrialWFGradients<CT>& particle_gradient);

  void discardMove(int iat);

  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false);
  static void batch_commitOrRevertMove(const RefListWithHead<TrialWF>& wavefunction_batch,
                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                   int iat,
                                   const std::vector<bool>& accepted_flags,
                                   bool allow_delayed_update = false);

  void finishUpdates();
  static void batch_finishUpdates(const RefListWithHead<TrialWF>& wavefunction_batch);

  LogPsiValue computeLogGradLap(ParticleSystem& P, bool fullrecompute);
  static void batch_computeLogGradLap(const RefListWithHead<TrialWF>& wavefunction_batch,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            bool fullrecompute);

  void declareWalkerFields(ParticleSystem& P, StateBufferType& buf);

  WorkFloatType packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false);

  void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf);

  void registerResources(WorkspacePool& resource_bundle) const;
  static void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<TrialWF>& wavefunction_batch);
  static void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<TrialWF>& wavefunction_batch);

  WorkFloatType KineticEnergyCorrection() const;

  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& optimizable_params,
                           Vector<ValueType>& logpsi_param_derivs,
                           Vector<ValueType>& param_deriv_local_op);

  static void batch_computeParameterDerivatives(const RefListWithHead<TrialWF>& wavefunction_batch,
                                              const RefListWithHead<ParticleSystem>& particle_sets,
                                              const TunableParamSet& optimizable_params,
                                              ParamTable<ValueType>& logpsi_param_derivs,
                                              ParamTable<ValueType>& param_deriv_local_op);

  void collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& optimizable_params, Vector<ValueType>& logpsi_param_derivs);
  static void batch_computeWavefunctionDerivatives(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                const RefListWithHead<ParticleSystem>& particle_sets,
                                                const TunableParamSet& optimizable_params,
                                                ParamTable<ValueType>& logpsi_param_derivs);

  void computeHessian(ParticleSystem& P, SecondDerivVector& hessian_accum);

  std::unique_ptr<TrialWF> makeReplica(ParticleSystem& tqp) const;

  std::vector<std::unique_ptr<PsiPart>> const& getWaveComponents() const { return Z; }

  void computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values);

  void setTwistVector(const std::vector<WorkFloatType>& t) { myTwistVector = t; }

  void setTwistVector(std::vector<WorkFloatType>&& t) { myTwistVector = std::move(t); }

  bool is_tasking_enabled() const { return tasking_enabled_; }

  xmlNodePtr getStoredXml() const { return stored_xml_; }

  const std::vector<WorkFloatType>& k_twist() const { return myTwistVector; }

  const std::string& displayName() const { return objectLabel; }

  void storeSourceXml(xmlNodePtr node) { stored_xml_ = xmlCopyNode(node, 1); }

  void storeOrbitalMap(OrbitalByName&& orbital_map) { *orbital_map_ = std::move(orbital_map); }

  const ORBITALSet& getOrbitalSetByName(const std::string& name) const;

  const OrbitalByName& getOrbitalMap() const { return *orbital_map_; }

  RefList<SlaterWfComponent> findSlaterDetComponents() const;

  RefList<SlaterExpansionBase> findMultiDetComponents() const;


private:
  static void debugValidateBufferSpace(StateBufferType& buffer);

  const ComputeConfig& runtime_settings_;

  xmlNodePtr stored_xml_;

  const std::shared_ptr<OrbitalByName> orbital_map_;

  const std::string objectLabel;

  size_t BufferOffset;

  size_t BufferOffset_scalar;

  WorkFloatType PhaseAngle;

  WorkFloatType PhaseChange;

  WorkFloatType log_magnitude_;

  const bool tasking_enabled_;

  std::vector<std::unique_ptr<PsiPart>> Z;

  TimerGroup_t TRIAL_WF_timers_;
  std::vector<std::reference_wrapper<WallTimer>> COMPONENT_timers_;
  std::vector<WorkFloatType> myTwistVector;

  static std::vector<PsiPart*> gatherComponentPtrs(const OwnedPtrList<TrialWF>& wavefunction_batch, int id);

  static RefListWithHead<PsiPart> gatherComponentRefs(
      const RefListWithHead<TrialWF>& wavefunction_batch,
      int id);

  /// run op on every PsiPart and its walker list in order, each under its own stopwatch of the given kind
  template<typename OP>
  static void forEachComponentBatch(const RefListWithHead<TrialWF>& wavefunction_batch, int timer_kind, OP&& op);

  /// add the cached log of every PsiPart, in order, to log_magnitude_ and PhaseAngle
  void accumulateComponentLogs();

  std::unique_ptr<TrialWFDerivEvaluator> trial_wf_fast_deriv_;
};

}
#endif
