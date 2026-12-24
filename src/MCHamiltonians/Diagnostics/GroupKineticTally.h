
#ifndef SIMLIB_GROUP_KINETIC_TALLY_H
#define SIMLIB_GROUP_KINETIC_TALLY_H

#include "MCHamiltonians/HamiltonianTerm.h"

namespace simlib
{
class GroupKineticTally : public TermDependsOnlyOnParticleSet
{
public:
  GroupKineticTally(ParticleSystem& P);

  std::string classIdentifier() const override { return "GroupKineticTally"; }
  bool put(xmlNodePtr cur) override;
  bool get(std::ostream& os) const override;

  Result_t tally_walker_energies(ParticleSystem& P) override;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const final;

  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) override;
  void writeObservableValues(PropertyRecord& plist) override;

  void declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const override;

private:
  ParticleSystem& target_set;
  int species_tally;
  std::vector<std::string> species_label_strings;
  std::vector<WorkFloatType> group_kinetic, kinetic_prefactors;
  bool collectables_enabled;
  int collectable_base_index;

};

}
#endif
