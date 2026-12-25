#ifndef SIMLIB_SPINGRIDINPUT_H
#define SIMLIB_SPINGRIDINPUT_H

#include "ConfigDefs.h"
#include "InputBlock.h"
#include "Collections/CoreContainers/FixedVector.h"

namespace simlib
{

class SpinGridEstimator;

class SpinGridInput
{
public:
  static constexpr std::string_view type_label{"SpinGridMeasure"};
  using WorkFloat               = MCTraits::FullReal;
  using PointVec            = FixedVector<WorkFloat, MCTraits::DIM>;
  using EstimatorClass           = SpinGridEstimator;
  static constexpr int DIM = MCTraits::DIM;

  class SpinGridInputSection : public InputBlock
  {
  public:
    SpinGridInputSection()
    {
      block_name = type_label;
      attributes   = {"name", "print_report", "save_memory"};
      value_tags   = {"dr", "bin_counts", "box_origin", "trap_center", "unit_cell", "folding"};
      strings      = {"name"};
      boolean_keys        = {"print_report", "save_memory", "folding"};
      position_keys    = {"dr", "bin_counts", "box_origin", "trap_center"};
      real_list_keys  = {"unit_cell"};
    }

    void validateSectionFields() override;
  };

  SpinGridInput(xmlNodePtr node);
  SpinGridInput(const SpinGridInput&) = default;
  PeriodicCell get_region_lattice() const { return region_lattice_; }
  bool hasRegionLattice() const { return have_region_lattice_; }
  bool hasWrapping() const { return wrapping_; }
  PointVec get_anchor() const { return given_origin_; }
  FixedVector<int, DIM> get_bin_counts() const { return bin_grid_shape_; }
  int get_point_count() const { return grid_point_count_; }
  bool get_emit_report() const { return dump_results_enabled_; }
  bool get_compact_storage() const { return compact_storage_; }
  const std::string& get_name() const { return tally_label_; }

  struct BinIndexing
  {
    FixedVector<int, DIM> bin_counts;
    FixedVector<int, DIM> index_multipliers;
    size_t total_points;
  };

  struct ResolvedGeometry
  {
    PointVec box_origin;
    BinIndexing indexing;
  };

  ResolvedGeometry deriveGeometry(const PeriodicCell& sim_cell) const;

private:
  SpinGridInputSection xml_section_;

  std::string tally_label_{type_label};

  PeriodicCell region_lattice_;
  PointVec given_origin_;
  PointVec dr_;
  PointVec box_midpoint_;
  FixedVector<int, DIM> bin_grid_shape_;
  int grid_point_count_{0};
  bool dump_results_enabled_{false};
  bool compact_storage_{false};
  bool wrapping_{false};
  bool has_spacing_     = false;
  bool has_bin_counts_   = false;
  bool has_midpoint_ = false;
  bool has_origin_ = false;
  bool have_region_lattice_   = false;
};

}
#endif
