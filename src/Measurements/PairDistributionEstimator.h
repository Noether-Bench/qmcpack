#ifndef SIMLIB_PAIRDISTRIBUTIONESTIMATOR_H
#define SIMLIB_PAIRDISTRIBUTIONESTIMATOR_H

#include "Inputs/PairDistributionInput.h"
#include <ParticleSystemPool.h>
#include "MeasureBase.h"

namespace simlib
{
class PairDistributionEstimator : public MeasureBase
{
public:
  using MCTRAITS         = MCTraits;
  using WorkFloat         = MCTRAITS::WorkFloatType;
  using HighPrecNumber = MCTRAITS::FullReal;
  using ParticleSetCatalog       = typename ParticleSystemPool::SystemMap;

  PairDistributionEstimator(const PairDistributionInput& pci,
                           const ParticleSetCatalog& particle_set_pool,
                           ParticleSystem& electron_particle_set,
                           DataScope storage_scope = DataScope::cohort);

  PairDistributionEstimator(const PairDistributionEstimator& pce, DataScope dl);

  void accumulate(const RefList<LatticeWalker>& walker_list,
                  const RefList<ParticleSystem>& walker_particle_sets,
                  const RefList<TrialWF>& trial_wf_refs,
                  const RefList<MCHamiltonian>& hamiltonian_refs,
                  RngInterface<HighPrecNumber>& rng) override;

  void beginBlock(int step_count) override;

  OwnedPtr<MeasureBase> cloneForCohort() const override;

  void declareOperatorDatasets(h5io_store& file) override;

  void write(h5io_store& file) override;

private:
  void print_report();

  void init_normalization();

  const ParticleSystem& findParticleSet(const ParticleSetCatalog& set_pool, const std::string& particle_set_label) const;

private:
  const PairDistributionInput& input_settings;

  WorkFloat max_radius_;
  int bin_count_;
  WorkFloat bin_width_;

  WorkFloat inv_bin_width_;
  WorkFloat grid_volume_;
  std::vector<int> pair_index_list_;
  std::vector<int> other_table_ids_;
  std::vector<int> other_table_offsets_;
  Table2D<WorkFloat> normalization_;
  int species_count_;
  int electron_count_;
  std::vector<WorkFloat> species_occupancy_;
  int same_set_table_id_;
  std::vector<std::string> hdf_group_names_;
  void resize(int nbins);
};

}

#endif
