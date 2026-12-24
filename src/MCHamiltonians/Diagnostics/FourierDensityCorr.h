

#ifndef SIMLIB_FOURIER_DENSITY_CORR_H
#define SIMLIB_FOURIER_DENSITY_CORR_H

#include "MCHamiltonians/HamiltonianTerm.h"

namespace simlib
{
class FourierDensityCorr : public TermDependsOnlyOnParticleSet
{
public:
  using grid_values_t = std::vector<WorkFloatType>;
  using point_list_t  = std::vector<PointVec>;

  int num_species_held;
  std::vector<std::string> species_tag_list;
  WorkFloatType energy_limit;
  int kvector_total;
  const ParticleSystem& ReferenceParticles;

  FourierDensityCorr(ParticleSystem& P);
  ~FourierDensityCorr() override {}

  std::string classIdentifier() const override { return "FourierDensityCorr"; }
  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& P) const final;
  bool put(xmlNodePtr cur) override;
  Result_t tally_walker_energies(ParticleSystem& P) override;

  void declareObservableSlots(PropertyRecord& plist, PooledValues& obs_buffer) override;
  void declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const override;

  void writeObservableValues(PropertyRecord& plist) override {}
  void writeParticleValues(PropertyRecord& plist, int offset) override {}


  bool get(std::ostream& os) const override { return false; }

  void reset();
  void print_report(const std::string& pad);
};

}

#endif
