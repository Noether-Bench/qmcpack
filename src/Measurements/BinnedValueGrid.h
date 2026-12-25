
#ifndef SIMLIB_BINNEDVALUEGRID_H
#define SIMLIB_BINNEDVALUEGRID_H

#include <ConfigDefs.h>
#include <cmath>
#include "Inputs/SpatialBinnerInput.h"
#include "CoreContainers/FullTensor.h"
#include "CoreContainers/CoreMatrix.h"
#include "Arenas/PackedBuffer.h"
#include "MCHamiltonians/ObservableWriter.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "AnchorPoints.h"

namespace simlib
{
namespace test_hooks
{
template<typename T>
class BinnedValueGridTests;
}

template<typename ELEM_TYPE>
class BinnedValueGrid
{
public:
  using WorkFloat        = ELEM_TYPE;
  using SpacePoint       = typename AnchorPoints::SpacePoint;
  using LabeledPoints      = typename AnchorPoints::LabeledPoints;
  using PooledValues  = PackedBuffer<WorkFloat>;
  using LAT_TRAITS        = ParticleOnLatticeTraits;
  using ParticleCoordList = LAT_TRAITS::ParticleCoordList;
  using FrameTensor    = FullTensor<WorkFloat, CORE_DIM>;
  enum class EnergyOffsetMode
  {
    void_region,
    charge_neutral,
    no_offset
  };

  BinnedValueGrid(SpatialBinnerInput& sgi, const LabeledPoints& anchor_points, const int value_count, const bool wrap_around);

  BinnedValueGrid(SpatialBinnerInput& sgi, const LabeledPoints& anchor_points, const int ndp, const int value_count, const bool wrap_around);

  BinnedValueGrid(const BinnedValueGrid& sg)            = default;
  BinnedValueGrid& operator=(const BinnedValueGrid& sg) = default;

  void print_summary(std::ostream& os, const std::string& indent);

  void declareGridDatasets(h5io_store& file, int grid_number);

  void write(h5io_store& file) const;

  void accumulate(const ParticleCoordList& R, const Table2D<WorkFloat>& values, std::vector<bool>& outside_flags);

  void accumulate(const ParticleCoordList& R,
                  const Table2D<WorkFloat>& values,
                  std::vector<bool>& outside_flags,
                  const SeparationTableAB& pair_distances);

  bool validate_layout(void);
  int zoneCount(void) const { return zone_count_; }

  void sum(const PooledValues& buf, WorkFloat* out_values);

  void static merge_tallies(BinnedValueGrid& merged_grid, const RefList<BinnedValueGrid> grid_for_each_cohort);

  void zero();

  void scaleByWeight(WorkFloat inverseWeight);
  auto& valueStorage() { return storage_; }
  const auto& valueStorage() const { return storage_; }
  const auto& getStrides() const { return dm_; }
  int getValueCountPerZone() const { return value_count_per_zone_; }
  std::array<int, 3> locateBinIndexes(const FixedVector<ELEM_TYPE, CORE_DIM>& position);

private:
  void packToArrays();


  static SpacePoint resolveOriginPoint(const SpatialBinnerInput& input, const LabeledPoints& anchor_points);

  bool setupCoordSystem();

  bool setupRectilinear(const SpatialBinnerInput& input, const LabeledPoints& anchor_points);

  bool setupCylindrical(const SpatialBinnerInput& input, const LabeledPoints& anchor_points);

  bool setupSpherical(const SpatialBinnerInput& input, const LabeledPoints& anchor_points);


  void finalizeLayout();

  static void computeFrames(const SpatialBinnerInput& input, const LabeledPoints& anchor_points, FrameTensor& cell_tensor, FrameTensor& frame_inverse);


  SpatialBinnerInput& input_settings;
  int grid_particle_total_;
  bool wrap_around_;
  const LabeledPoints& anchor_map_;

  int pool_start_;
  int pool_end_;

  const int pool_offset_{0};
  int zone_count_{1};
  int value_count_per_zone_;
  Table2D<WorkFloat> zone_volumes_;
  Table2D<WorkFloat> zone_centers_;
  SpacePoint base_point_;
  FrameTensor frame_vectors_;
  FrameTensor frame_inverse_;


  WorkFloat grid_volume_;
  Table2D<WorkFloat> zone_widths_;
  std::string label_names_[CORE_DIM];
  std::array<std::vector<int>, 3> bin_index_map_;
  WorkFloat inv_width_[CORE_DIM];
  WorkFloat lower_bounds_[CORE_DIM];
  WorkFloat upper_bounds_[CORE_DIM];
  int dm_[CORE_DIM];
  EnergyOffsetMode energy_offset_mode_;
  std::vector<WorkFloat> storage_;
  std::shared_ptr<ObservableWriter> output_writer_;

  struct RadiusIndexPair
  {
    WorkFloat r;
    int i;
  };
  std::vector<RadiusIndexPair> nearest_candidates_;

public:
  template<typename T>
  friend class test_hooks::BinnedValueGridTests;
};


extern template class BinnedValueGrid<float>;
extern template class BinnedValueGrid<double>;


}

#endif
