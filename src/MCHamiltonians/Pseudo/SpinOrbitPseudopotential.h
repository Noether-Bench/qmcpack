
#ifndef SIMLIB_SPIN_ORBIT_PSEUDOPOTENTIAL_H
#define SIMLIB_SPIN_ORBIT_PSEUDOPOTENTIAL_H

#include "SpinOrbitComponent.h"
#include "MCHamiltonians/HamiltonianTerm.h"

namespace simlib
{
template<typename T>
struct IonPairJob;

namespace test_hooks
{
class TestSpinOrbitPseudopotential;
}

class SpinOrbitPseudopotential : public HamiltonianTerm
{
  struct SpinOrbitMultiWalkerResource;
  using WorkFloat = MCTraits::WorkFloatType;

public:
  enum class SpinIntegration
  {
    Sampled,
    Exact
  };

  SpinOrbitPseudopotential(ParticleSystem& ion_pset_ptr,
                           ParticleSystem& els,
                           SpinIntegration spin_integration,
                           bool use_virtual_pset);
  SpinOrbitPseudopotential(const SpinOrbitPseudopotential& spin_orbit_source, ParticleSystem& els);
  ~SpinOrbitPseudopotential() override;

  std::string classIdentifier() const override { return "SpinOrbitPseudopotential"; }

  Result_t tally_walker_energies(TrialWF& psi, ParticleSystem& P) override;
  Result_t evaluateWithoutTmoves(TrialWF& psi, ParticleSystem& P) override;

  Result_t evaluateValueWithParamDerivs(TrialWF& psi,
                                       ParticleSystem& P,
                                       const TunableParamSet& optimizable_params,
                                       const Vector<ValueType>& logpsi_param_derivs,
                                       Vector<ValueType>& param_deriv_local_op) override;

  void batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                   const RefListWithHead<TrialWF>& wavefunction_batch,
                   const RefListWithHead<ParticleSystem>& particle_sets) const override;

  void batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                              const RefListWithHead<TrialWF>& wavefunction_batch,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              const std::vector<ValueHookVector<WorkFloat>>& observers,
                              const std::vector<ValueHookVector<WorkFloat>>& ion_observer_lists) const override;

  bool put(xmlNodePtr cur) override { return true; }

  bool get(std::ostream& os) const override
  {
    os << "SpinOrbitPseudopotential: " << ion_set_ref_.displayName();
    return true;
  }

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi) const final;

  void attachGroupComponent(int speciesOrdinal, std::unique_ptr<SpinOrbitComponent>&& pp);

  void attachRandomSource(RngInterface<FullReal>* rng) override { random_source_ = rng; }

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const override;

protected:
  RngInterface<FullReal>* random_source_;
  std::vector<SpinOrbitComponent*> pp_;
  std::vector<std::unique_ptr<SpinOrbitComponent>> components_;
  ParticleSystem& ion_set_ref_;
  static void batch_evaluateKernel(const RefListWithHead<HamiltonianTerm>& operator_batch,
                              const RefListWithHead<TrialWF>& wavefunction_batch,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              std::optional<ValueHookOption<WorkFloat>> observers,
                              bool retain_grid = false);

private:
  const std::unique_ptr<ProbeParticleSet> vp_;
  int dist_table_index_;
  std::vector<std::vector<IonPairJob<WorkFloatType>>> pair_jobs_;
  WorkspaceHandle<SpinOrbitMultiWalkerResource> batch_scratch_handle_;

  const bool use_spin_sum_;

  void evaluateKernel(TrialWF& psi, ParticleSystem& electron_particles, bool retain_grid = false);

  friend class test_hooks::TestSpinOrbitPseudopotential;
};

}

#endif
