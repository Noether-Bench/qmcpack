

#ifndef SIMLIB_ZEROVARIANCEFORCE_H
#define SIMLIB_ZEROVARIANCEFORCE_H

#include "MCHamiltonians/HamiltonianTerm.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "MCHamiltonians/ProximityPartition.h"

namespace simlib
{
class ZeroVarianceForce : public HamiltonianTerm
{
public:
  using ForceVector           = ParticleSystem::ParticleCoordList;
  using ParticleDerivVec = ParticleSystem::ParticleDerivVec;
  ZeroVarianceForce(ParticleSystem& emitter, ParticleSystem& target, TrialWF& psi, MCHamiltonian& H);

  ~ZeroVarianceForce() override = default;

  std::string classIdentifier() const override { return "ZeroVarianceForce"; }

  bool put(xmlNodePtr cur) final;

  bool get(std::ostream& os) const final;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi) const final;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi, MCHamiltonian& H) const;

  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) final;

  void writeObservableValues(PropertyRecord& plist) final;

  void writeParticleValues(PropertyRecord& plist, int offset) final;

  void installReplica(ParticleSystem& qp, TrialWF& psi, MCHamiltonian& target_hamiltonian) const final;

  Result_t tally_walker_energies(TrialWF& psi, ParticleSystem& P) final;

private:
  WorkFloatType bin_width_;

  ParticleSystem& ion_set_;
  MCHamiltonian& hamiltonian_ref_;

  IndexInteger force_slot_start_;

  bool useWarp_;
  bool useCachedDerivs_;

  ProximityPartition warp_transform_;

  WorkFloatType regularizer_scale_;
  WorkFloatType regularizer_factor_;

  ForceVector direct_force_;
  ForceVector basis_force_;
  ForceVector ion_deriv_;
  ForceVector warp_basis_;
  ForceVector warp_deriv_;
};

}
#endif
