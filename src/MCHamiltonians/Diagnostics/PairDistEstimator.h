

#ifndef SIMLIB_PAIR_DIST_HAMILTONIAN_H
#define SIMLIB_PAIR_DIST_HAMILTONIAN_H
#include "MCHamiltonians/HamiltonianTerm.h"
#include "CoreContainers/CoreMatrix.h"

namespace simlib
{
class PairDistEstimator : public TermDependsOnlyOnParticleSet
{
public:
  PairDistEstimator(ParticleSystem& electron_particle_ref, std::string& source_spec);

  std::string classIdentifier() const override { return "PairDistEstimator"; }

  Result_t tally_walker_energies(ParticleSystem& P) override;

  void declareObservableSlots(PropertyRecord& plist) {}
  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) override;
  void declareGridOutputs(std::vector<ObservableWriter>& observable_handles, h5io_store& file) const override;
  void writeObservableValues(PropertyRecord& plist) override;
  void writeParticleValues(PropertyRecord& plist, int offset) override;
  bool put(xmlNodePtr cur) override;
  bool get(std::ostream& os) const override;
  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& P) const final;

  void init_normalization();
  void print_report();

private:
  int BinCount;
  WorkFloatType MaxDist;
  WorkFloatType NodeSpacing;
  WorkFloatType StepInv;
  WorkFloatType CellMeasure;
  std::vector<int> active_pair_ids;
  std::vector<int> cross_table_ids;
  std::vector<int> cross_table_offsets;
  Table2D<WorkFloatType> bin_normalization;
  int species_tally, N_e;
  std::vector<WorkFloatType> species_pop;
  const int same_set_table_;
  std::vector<std::string> radial_label_prefixes;
  void resize(int nbins);
};

}
#endif
