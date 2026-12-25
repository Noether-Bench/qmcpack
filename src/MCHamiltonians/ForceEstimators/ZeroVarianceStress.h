
#ifndef SIMLIB_ZEROVARIANCESTRESS_H
#define SIMLIB_ZEROVARIANCESTRESS_H

#include "MCHamiltonians/HamiltonianTerm.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "CoreContainers/FullTensor.h"

namespace simlib
{
class ZeroVarianceStress : public HamiltonianTerm
{
public:
  using StressMatrix = FullTensor<WorkFloatType, CORE_DIM>;

  ZeroVarianceStress(ParticleSystem& target, TrialWF& psi, MCHamiltonian& H);

  ~ZeroVarianceStress() override = default;

  std::string classIdentifier() const override { return "ZeroVarianceStress"; }

  bool put(xmlNodePtr cur) final;
  bool get(std::ostream& os) const final;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi) const final;
  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi, MCHamiltonian& H) const;

  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) final;
  void writeObservableValues(PropertyRecord& plist) final;
  void writeParticleValues(PropertyRecord& plist, int offset) final;

  void installReplica(ParticleSystem& qp, TrialWF& psi, MCHamiltonian& target_hamiltonian) const final;

  Result_t tally_walker_energies(TrialWF& psi, ParticleSystem& P) final;

  const StressMatrix& getDirectStress() const { return direct_stress_; }
  const StressMatrix& getBasisStress() const { return basis_stress_; }
  const StressMatrix& getStrainDeriv() const { return strain_deriv_; }

private:
  void writeStressValues(PropertyRecord& plist, int leading_slot) const;

  MCHamiltonian& hamiltonian_ref_;

  IndexInteger stress_slot_start_;

  StressMatrix direct_stress_;
  StressMatrix basis_stress_;
  StressMatrix strain_deriv_;

  WorkFloatType regularizer_scale_;
  WorkFloatType regularizer_factor_;
};

}
#endif
