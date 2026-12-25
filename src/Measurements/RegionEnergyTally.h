
#ifndef SIMLIB_ESTIMATOR_REGION_ENERGY_TALLY_H
#define SIMLIB_ESTIMATOR_REGION_ENERGY_TALLY_H

#include "MeasureBase.h"
#include "CoreContainers/CoreMatrix.h"
#include "AnchorPoints.h"
#include "BinnedValueGrid.h"
#include "Inputs/RegionEnergyTallyInput.h"
#include <ParticleSystemPool.h>

namespace simlib
{
class RegionEnergyTallyEstimator : public MeasureBase
{
public:
  using WorkFloat         = MCTraits::WorkFloatType;
  using HighPrecNumber = MCTraits::FullReal;
  using SpacePoint        = typename AnchorPoints::SpacePoint;
  using LabeledPoints       = typename AnchorPoints::LabeledPoints;
  using LAT_TRAITS         = ParticleOnLatticeTraits;
  using ParticleCoordList  = LAT_TRAITS::ParticleCoordList;
  using ParticleSetCatalog       = typename ParticleSystemPool::SystemMap;

  RegionEnergyTallyEstimator(const RegionEnergyTallyInput& input, const ParticleSetCatalog& PSP, DataScope dl = DataScope::cohort);
  RegionEnergyTallyEstimator(const RegionEnergyTallyEstimator& ede, const DataScope dl);

private:
  void buildAnchorPoints(ParticleSystem& dynamic_particle_set, const std::optional<ParticleSystem>& static_particle_set);

public:
  ~RegionEnergyTallyEstimator() override;

  void attachListeners(MCHamiltonian& ham_head) override;

  ValueHookVector<WorkFloat>::ReportCallback makeValueRecorder();

  void accumulate(const RefList<LatticeWalker>& walker_list,
                  const RefList<ParticleSystem>& walker_particle_sets,
                  const RefList<TrialWF>& trial_wf_refs,
                  const RefList<MCHamiltonian>& hamiltonian_refs,
                  RngInterface<HighPrecNumber>& rng) override;

  void tally_walker_energies(ParticleSystem& particle_set, const LatticeWalker& walker, const int walker_slot);

  void merge_tallies(const RefList<MeasureBase>& erased_operator_list) override;

  void scaleByWeight(WorkFloat inverseWeight) override;

  std::size_t packedDataCount() const override;

  void serializeToBuffer(PackedBuffer<WorkFloat>& buffer) const override;
  void deserializeFromBuffer(PackedBuffer<WorkFloat>& buffer) override;

  OwnedPtr<MeasureBase> cloneForCohort() const override;

  void beginBlock(int step_count) override;


  ValueHookVector<WorkFloat>::ReportCallback makeValueRecorder(CohortEnergyValues<WorkFloat>& values);

  const ParticleSystem& findParticleSet(const ParticleSetCatalog& set_pool, const std::string& particle_set_label) const;

  void declareOperatorDatasets(h5io_store& file) override;

  void write(h5io_store& file) override;

  void zero() override;

  RefList<BinnedValueGrid<WorkFloat>> spaceGridRefs();

  RefList<std::vector<MCTRAITS::WorkFloatType>>& extraVectorRefs();

private:
  auto gatherChargedPoints(const ParticleSystem& particle_set);

  RegionEnergyTallyInput input_settings;

  CohortEnergyValues<WorkFloat> kinetic_cache_;
  CohortEnergyValues<WorkFloat> local_pot_cache_;
  CohortEnergyValues<WorkFloat> local_ion_pot_cache_;

  std::vector<Vector<WorkFloat>> combined_local_pot_;
  std::vector<Vector<WorkFloat>> combined_kinetic_;
  std::vector<Vector<WorkFloat>> combined_local_ion_pot_;
  ParticleSystem dynamic_particle_set_;
  std::optional<ParticleSystem> static_particle_set_;
  int dist_table_slot_ = -1;

  int particle_total_{0};
  int ion_count_{0};

  OwnedPtr<AnchorPoints> anchors_;

  std::vector<SpatialBinnerInput> grid_configs_;

  enum
  {
    W = 0,
    T,
    V,
    N_TALLY_SLOTS
  };

  int outside_block_offset{0};
  std::vector<bool> outside_flags_;
  ObservableWriter ion_writer_{h5io_group_path{"ion_pset_ptr"}};

  OwnedPtrList<BinnedValueGrid<WorkFloat>> region_grids_;


  ParticleCoordList scratch_coords_;

  Table2D<WorkFloat> tally_matrix_;

  int sample_total_{0};

  DataScope storage_scope_{DataScope::cohort};

};

}

#endif
