
#ifndef SIMLIB_SITE_DISPLACEMENT_ESTIMATOR_H
#define SIMLIB_SITE_DISPLACEMENT_ESTIMATOR_H

#include "SpatialSets/ParticleSystem.h"
#include "MCHamiltonians/HamiltonianTerm.h"
#include "CPU/PosArrayOps.h"
#include "SpatialSets/Distances/SeparationTable.h"

namespace simlib
{
class SiteDisplacementEstimator : public TermDependsOnlyOnParticleSet
{
public:
  SiteDisplacementEstimator(ParticleSystem& P, const ParticleSystem& sP, const std::string& target_group_name, const std::string& source_group_name);
  ~SiteDisplacementEstimator() override {}

  std::string classIdentifier() const override { return "SiteDisplacementEstimator"; }
  bool put(xmlNodePtr cur) override;
  bool get(std::ostream& os) const override;

  Result_t tally_walker_energies(ParticleSystem& P) override;

  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) override;
  void writeObservableValues(PropertyRecord& plist) override;

  void declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const override;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& P) const final;

private:
  const SpeciesRegistry& species_registry;
  const SpeciesRegistry& source_species_set;
  const ParticleSystem& source_set_ref;
  std::string target_group_name, source_group_name;
  int site_count;
  bool collectables_enabled;
  int collectable_base_index;
  bool per_axis_enabled;
  std::vector<WorkFloatType> axis_square_sums;
  xmlNodePtr input_element;
  const int distance_table_index_;
};

}
#endif
