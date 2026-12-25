

#ifndef SIMLIB_DIRECT_FORCE_HAMILTONIAN_H
#define SIMLIB_DIRECT_FORCE_HAMILTONIAN_H
#include "MCHamiltonians/ForceEstimators/ForceContribution.h"
#include "MCHamiltonians/HamiltonianTerm.h"

namespace simlib
{
struct DirectForce : public TermDependsOnlyOnParticleSet, public ForceContribution
{
public:
  DirectForce(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref);
  std::string classIdentifier() const override;

  Result_t tally_walker_energies(ParticleSystem& P) override;

  void declareObservables(std::vector<ObservableWriter>& observable_handles, h5io_store& file) const override;

  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) override;

  void writeObservableValues(PropertyRecord& plist) override;

  void writeParticleValues(PropertyRecord& plist, int offset) override;

  bool put(xmlNodePtr cur) override;

  bool get(std::ostream& os) const override;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const final;

private:
  const int electron_ion_table_id_;
};

}
#endif
