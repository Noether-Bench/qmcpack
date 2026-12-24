

#ifndef SIMLIB_SPIN_GRID_MEASURE_H
#define SIMLIB_SPIN_GRID_MEASURE_H

#include "MCHamiltonians/HamiltonianTerm.h"

namespace simlib
{
class SpinGridMeasure : public TermDependsOnlyOnParticleSet
{
public:
  using CellGeometry_t = PeriodicCell;
  using grid_values_t    = std::vector<WorkFloatType>;
  using point_list_t     = std::vector<PointVec>;

  ParticleSystem* TargetParticles;

  int num_species_held;
  std::vector<int> species_counts;
  std::vector<std::string> species_tag_list;
  CellGeometry_t unit_cell;
  PointVec box_origin;
  FixedVector<int, DIM> bin_counts;
  FixedVector<int, DIM> index_multipliers;
  int total_points;

  SpinGridMeasure(ParticleSystem& P);
  ~SpinGridMeasure() override {}

  std::string classIdentifier() const override { return "SpinGridMeasure"; }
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
  void test(int num_trials, ParticleSystem& P);
  Result_t evaluateTrialPass(ParticleSystem& P, int& lo_index, int& hi_index);
};

}

#endif
