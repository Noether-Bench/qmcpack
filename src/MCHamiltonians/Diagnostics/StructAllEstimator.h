#ifndef SIMLIB_STRUCT_ALL_ESTIMATOR_H
#define SIMLIB_STRUCT_ALL_ESTIMATOR_H
#include "MCHamiltonians/HamiltonianTerm.h"
#include <vector>
namespace simlib
{
class StructAllEstimator : public TermDependsOnlyOnParticleSet
{
public:
  StructAllEstimator(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref);

  std::string classIdentifier() const override { return "StructAllEstimator"; }

  Result_t tally_walker_energies(ParticleSystem& P) override;

  void dumpIonIonStructure();

  void declareObservableSlots(PropertyRecord& plist);
  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) override;
  void declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const override;
  void writeObservableValues(PropertyRecord& plist) override;
  void writeParticleValues(PropertyRecord& plist, int offset) override;
  bool put(xmlNodePtr cur) override;
  bool get(std::ostream& os) const override;
  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& P) const final;

protected:
  ParticleSystem* electron_particle_ref;
  ParticleSystem* ion_pset_ptr;
  int target_species_count;
  int ElecSpeciesTotal;
  int IonSpeciesTotal;
  unsigned int KCount;
  int ShellCount;
  WorkFloatType InverseParticles;
  std::vector<int> ShellBounds;
  std::vector<WorkFloatType> ShellMag;
  std::vector<WorkFloatType> InverseShellCounts;
  Vector<WorkFloatType> TotalFourier_real, TotalFourier_imag;
  Vector<WorkFloatType> values;
  void resize();

  bool collectables_enabled;
};

}
#endif
