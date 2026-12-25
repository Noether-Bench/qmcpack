

#ifndef SIMLIB_MAGNETISM_GRID_INPUT_H
#define SIMLIB_MAGNETISM_GRID_INPUT_H

#include "ConfigDefs.h"
#include "Collections/CoreContainers/FixedVector.h"
#include "Measurements/Inputs/InputBlock.h"
namespace simlib
{
class MagnetismGrid;

class MagnetismGridInput
{
public:
  static constexpr std::string_view type_label{"MagnetismGrid"};

  enum class QuadratureRule
  {
    PARABOLIC_QUADRATURE,
    RANDOM_SAMPLING
  };

  inline static const std::unordered_map<std::string, std::any>
      enum_name_table{{"integration_scheme-simpsons", QuadratureRule::PARABOLIC_QUADRATURE},
                              {"integration_scheme-montecarlo", QuadratureRule::RANDOM_SAMPLING}};
  using WorkFloat               = MCTraits::FullReal;
  using PointVec            = FixedVector<WorkFloat, CORE_DIM>;
  using EstimatorClass           = MagnetismGrid;
  static constexpr int DIM = MCTraits::DIM;

public:
  MagnetismGridInput(xmlNodePtr node);
  MagnetismGridInput(const MagnetismGridInput&) = default;
  const std::string& get_name() const { return tally_label_; }
  PointVec get_anchor() const { return given_origin_; }
  PointVec get_midpoint() const { return box_midpoint_; }
  PointVec get_bin_counts() const { return bin_counts_raw_; }
  PointVec get_spacing() const { return dr_; }
  bool get_origin_given() const { return has_origin_; }
  bool get_midpoint_given() const { return has_midpoint_; }
  int get_sample_total() const { return sample_total_; }
  QuadratureRule integration_method() const { return quadrature_rule_; }
  bool get_emit_report() const { return dump_results_enabled_; }
  bool get_compact_storage() const { return compact_storage_; }

  struct ResolvedGeometry
  {
    PointVec box_origin;
    FixedVector<int, DIM> bin_counts;
    FixedVector<int, DIM> index_multipliers;
    size_t total_points;
  };

  ResolvedGeometry deriveGeometry(const PeriodicCell& sim_cell) const;

  class MagnetismGridInputSection : public InputBlock
  {
  public:
    MagnetismGridInputSection()
    {
      block_name  = type_label;
      attributes    = {"name"};
      value_tags    = {"integration_scheme",
                       "box_origin", "trap_center", "draw_total", "bin_counts", "dr"
                      };
      boolean_keys         = {};
      enum_keys         = {"integration_scheme"};
      strings       = {"name"};
      string_list_keys = {};
      integer_keys      = {"draw_total"};
      real_keys         = {};
      position_keys     = {"trap_center", "box_origin", "bin_counts", "dr"};
      required      = {"name"};
    }
    std::any resolveEnumChoice(const std::string& name) const override;
    void validateSectionFields() override;
  };

private:
  MagnetismGridInputSection xml_section_;
  std::string tally_label_{type_label};
  QuadratureRule quadrature_rule_ = QuadratureRule::PARABOLIC_QUADRATURE;
  int sample_total_          = 9;

  PointVec given_origin_ = {0.0, 0.0, 0.0};
  PointVec dr_        = {0.1, 0.1, 0.1};
  PointVec bin_counts_raw_ = {10, 10, 10};
  PointVec box_midpoint_    = {0.0, 0.0, 0.0};
  bool dump_results_enabled_ = false;
  bool compact_storage_  = false;
  bool has_spacing_     = false;
  bool has_bin_counts_   = false;
  bool has_midpoint_ = false;
  bool has_origin_ = false;
};

extern template bool InputBlock::setIfPresent<simlib::MagnetismGridInput::QuadratureRule>(
    simlib::MagnetismGridInput::QuadratureRule& var,
    const std::string& tag);

}
#endif
