

#ifndef SIMLIB_KINETIC_OPERATOR_H
#define SIMLIB_KINETIC_OPERATOR_H

#include "MCHamiltonians/HamiltonianTerm.h"
#include <WorkspacePool.h>
#include <WorkspaceHandle.h>

namespace simlib
{

class KineticEnergyOperator : public HamiltonianTerm
{
public:
  KineticEnergyOperator(ParticleSystem& p);
  ~KineticEnergyOperator() override;

  std::string classIdentifier() const override;


  Result_t tally_walker_energies(TrialWF& psi, ParticleSystem& P) override;

  Result_t evaluateValueWithParamDerivs(TrialWF& psi,
                                       ParticleSystem& P,
                                       const TunableParamSet& optimizable_params,
                                       const Vector<ValueType>& logpsi_param_derivs,
                                       Vector<ValueType>& param_deriv_local_op) override;

  void batch_evaluateWithParamDerivs(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                           const RefListWithHead<TrialWF>& wavefunction_batch,
                                           const RefListWithHead<ParticleSystem>& particle_sets,
                                           const TunableParamSet& optimizable_params,
                                           const ParamTable<ValueType>& logpsi_param_derivs,
                                           ParamTable<ValueType>& param_deriv_local_op) const override;

  void batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                              const RefListWithHead<TrialWF>& wavefunction_batch,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              const std::vector<ValueHookVector<WorkFloatType>>& observers,
                              const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) const override;

  void batch_evaluatePerParticleWithKinetic(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                           const RefListWithHead<TrialWF>& wavefunction_batch,
                                           const RefListWithHead<ParticleSystem>& particle_sets,
                                           const std::vector<ValueHookVector<WorkFloatType>>& observers,
                                           const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) const override;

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

  Result_t evaluateReference(ParticleSystem& P);

  bool put(xmlNodePtr) override;

  bool get(std::ostream& os) const override;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi) const final;

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

private:
  bool uniform_mass_;

  FullReal shared_mass_;

  FullReal inv_twice_mass_;
  std::vector<FullReal> neg_half_inv_masses_;


  ParticleSystem& ps_;

  struct BatchScratch;
  WorkspaceHandle<BatchScratch> batch_scratch_;
};

}
#endif
