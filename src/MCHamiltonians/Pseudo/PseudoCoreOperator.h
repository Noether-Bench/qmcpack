

#ifndef SIMLIB_PSEUDOCORE_OPERATOR_H
#define SIMLIB_PSEUDOCORE_OPERATOR_H
#include "ConfigDefs.h"
#include "MCHamiltonians/ForceEstimators/ForceContribution.h"
#include "MCHamiltonians/HamiltonianTerm.h"
#include "PseudoPairLists.h"
#include "type_traits/NullableRef.hpp"

namespace simlib
{
class PseudoCoreComponent;
template<typename T>
struct IonPairJob;

namespace test_hooks
{
class TestPseudoCoreOperator;
}

class PseudoCoreOperator : public HamiltonianTerm, public ForceContribution
{
  using WorkFloat = MCTraits::WorkFloatType;

  struct PseudoCoreBatchResource;

public:
  enum class RatioScheme
  {
    Direct,
    VirtualParticles
  };

  PseudoCoreOperator(ParticleSystem& ion_pset_ptr, ParticleSystem& els, bool enable_locality_approx, RatioScheme ratio_scheme);
  PseudoCoreOperator(const PseudoCoreOperator& pseudo_comp, ParticleSystem& els);
  ~PseudoCoreOperator() override;

  std::string classIdentifier() const override { return "PseudoCoreOperator"; }


  Result_t tally_walker_energies(TrialWF& psi, ParticleSystem& P) override;
  Result_t evaluateWithoutTmoves(TrialWF& psi, ParticleSystem& P) override;
  void batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                   const RefListWithHead<TrialWF>& wavefunction_batch,
                   const RefListWithHead<ParticleSystem>& particle_sets) const override;

  Result_t evaluateWithTmoves(TrialWF& psi, ParticleSystem& P) override;

  void batch_evaluateWithTmoves(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                const RefListWithHead<TrialWF>& wavefunction_batch,
                                const RefListWithHead<ParticleSystem>& particle_sets) const override;

  void batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                              const RefListWithHead<TrialWF>& wavefunction_batch,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              const std::vector<ValueHookVector<WorkFloat>>& observers,
                              const std::vector<ValueHookVector<WorkFloat>>& ion_observer_lists) const override;

  void batch_evaluatePerParticleWithKinetic(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                           const RefListWithHead<TrialWF>& wavefunction_batch,
                                           const RefListWithHead<ParticleSystem>& particle_sets,
                                           const std::vector<ValueHookVector<WorkFloat>>& observers,
                                           const std::vector<ValueHookVector<WorkFloat>>& ion_observer_lists) const override;

  void accumulateIonForceTerms(ParticleSystem& P,
                         ParticleSystem& ion_pset_ptr,
                         TrialWF& psi,
                         ParticleSystem::ParticleCoordList& direct_terms,
                         ParticleSystem::ParticleCoordList& basis_terms) override;

  void buildOneBodyOpMatrix(ParticleSystem& P, const TrialWFDerivEvaluator& psi, std::vector<OrbitalValueTable>& B) override;

  void buildOneBodyForceDerivMatrix(ParticleSystem& P,
                                         ParticleSystem& emitter,
                                         const TrialWFDerivEvaluator& psi,
                                         const int iat,
                                         std::vector<std::vector<OrbitalValueTable>>& force_op_matrices) override;

  void buildOneBodyStrainDerivMatrix(ParticleSystem& P,
                                          const TrialWFDerivEvaluator& psi,
                                          const int mu,
                                          const int nu,
                                          std::vector<OrbitalValueTable>& strain_op_matrices) override;

  void buildOneBodyStrainDerivMatrices(ParticleSystem& P,
                                           const TrialWFDerivEvaluator& psi,
                                           StrainDerivTables& strain_op_matrices) override;

  int makeTmovesPbyP(TrialWF& psi, ParticleSystem& P, TmoveOperator& nonlocal_mover) override;

  static std::vector<int> batch_makeTmovesPbyP(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                   const RefListWithHead<TrialWF>& wavefunction_batch,
                                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                                   TmoveOperator& nonlocal_mover);

  Result_t evaluateValueWithParamDerivs(TrialWF& psi,
                                       ParticleSystem& P,
                                       const TunableParamSet& optimizable_params,
                                       const Vector<ValueType>& logpsi_param_derivs,
                                       Vector<ValueType>& param_deriv_local_op) override;

  bool put(xmlNodePtr cur) override { return true; }

  bool get(std::ostream& os) const override
  {
    os << "PseudoCoreOperator: " << IonSetRef.displayName();
    return true;
  }

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi) const override;

  void attachGroupComponent(int speciesOrdinal, std::unique_ptr<PseudoCoreComponent>&& pp);

  void attachRandomSource(RngInterface<FullReal>* rng) override { rngSource = rng; }

protected:
  static void batch_evaluateKernel(const RefListWithHead<HamiltonianTerm>& operator_batch,
                              const RefListWithHead<TrialWF>& wavefunction_batch,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              bool collect_all_tmoves,
                              std::optional<ValueHookOption<WorkFloat>> observers,
                              bool retainGrid = false);

  RngInterface<FullReal>* rngSource;
  std::vector<PseudoCoreComponent*> PP;
  std::vector<std::unique_ptr<PseudoCoreComponent>> RadialSet;
  ParticleSystem& IonSetRef;
  bool det_localize;

private:
  const std::unique_ptr<ProbeParticleSet> vp_;
  int distTableIndex;
  ParticleSystem& ElecSet;
  PseudoPairLists ion_neighbors;
  std::vector<bool> tmove_affected_flags;
  ParticleSystem::ParticleCoordList PulayCorrection;
  std::vector<TmoveRecord> tmove_all_;
  std::vector<std::vector<IonPairJob<WorkFloat>>> pseudo_jobs;
  WorkspaceHandle<PseudoCoreBatchResource> batch_scratch_handle_;

  void evaluateKernel(TrialWF& psi, ParticleSystem& P, bool collect_all_tmoves, bool retainGrid = false);

  void collectPairJobs(const ParticleSystem& P, bool collect_all_tmoves, bool retain_grid);

  void computeElecTmoves(TrialWF& psi,
                             ParticleSystem& P,
                             const int anchor_elec,
                             std::vector<TmoveRecord>& tmove_knot_data);

  void evaluatePairBatch(const RefListWithHead<PseudoCoreComponent>& nonlocal_term_list,
                         const RefListWithHead<ParticleSystem>& particle_set_list,
                         RefList<ProbeParticleSet>& vp_group,
                         const RefListWithHead<TrialWF>& trial_wf_list,
                         const RefList<const IonPairJob<WorkFloat>>& job_list,
                         const RefList<std::vector<TmoveRecord>>& tmove_list,
                         bool collect_tmoves,
                         std::vector<WorkFloat>& pair_potentials);

  friend class test_hooks::TestPseudoCoreOperator;
};
}
#endif
