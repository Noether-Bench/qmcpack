
#ifndef SIMLIB_SPATIAL_DENSITY_GRID_INPUT_H
#define SIMLIB_SPATIAL_DENSITY_GRID_INPUT_H

#include "ConfigDefs.h"
#include "InputBlock.h"

namespace simlib
{
namespace test_hooks
{
template<typename T>
class BasisDensityEstimatorTests;
}

class BasisDensityEstimator;

class SpatialDensityGridInput
{
public:
  static constexpr std::string_view type_label{"BasisDensityEstimator"};
  using EstimatorClass = BasisDensityEstimator;

  enum class QuadratureRule
  {
    REGULAR_GRID,
    RANDOM_VOLUME,
    DENSITY_SAMPLED
  };

  enum class EvalStrategy
  {
    ITERATIVE,
    BASIS_PRODUCT
  };

  inline static const std::unordered_map<std::string, std::any>
      enum_name_table{{"integration_scheme-equispaced_grid", QuadratureRule::REGULAR_GRID},
                              {"integration_scheme-uniform", QuadratureRule::RANDOM_VOLUME},
                              {"integration_scheme-charge_density", QuadratureRule::DENSITY_SAMPLED},
                              {"evaluation_mode-rounds", EvalStrategy::ITERATIVE},
                              {"evaluation_mode-full_matrix", EvalStrategy::BASIS_PRODUCT}};

  class SpatialDensityGridInputSection : public InputBlock
  {
  public:
    SpatialDensityGridInputSection()
    {
      block_name  = "BasisDensityEstimator";
      attributes    = {"name"};
      value_tags    = {"cubic_weights", "integration_scheme", "evaluation_mode", "scale",
                       "box_origin", "trap_center", "anchor_points", "draw_total", "warmup", "diffusion_dt",
                       "drift_enabled", "acceptance_ratio", "rstats", "apply_norm", "volume_normed"};
      boolean_keys         = {"drift_enabled", "apply_norm", "volume_normed", "rstats", "acceptance_ratio"};
      enum_keys         = {"integration_scheme", "evaluation_mode"};
      strings       = {"name"};
      string_list_keys = {"cubic_weights"};
      integer_keys      = {"anchor_points", "draw_total", "warmup"};
      real_keys         = {"scale", "diffusion_dt"};
      position_keys     = {"trap_center", "box_origin"};
      required      = {"name", "cubic_weights"};
    }
    SpatialDensityGridInputSection(const SpatialDensityGridInputSection&) = default;
    void validateSectionFields() override;
    std::any resolveEnumChoice(const std::string& name) const override;
  };

  using WorkFloat     = MCTraits::FullReal;
  using SpatialLocation = FixedVector<WorkFloat, CORE_DIM>;

  SpatialDensityGridInput(const SpatialDensityGridInput&) = default;
  SpatialDensityGridInput(xmlNodePtr cur);

private:
  SpatialDensityGridInputSection xml_section_;

  bool drift_enabled_              = false;
  bool is_normalized_             = true;
  bool normalize_by_volume_      = true;
  bool record_statistics_                 = false;
  bool report_acceptance_ratio_ = false;
  bool center_given_   = false;
  bool corner_given_   = false;
  QuadratureRule quadrature_rule_ = QuadratureRule::REGULAR_GRID;
  EvalStrategy eval_strategy_   = EvalStrategy::ITERATIVE;
  WorkFloat grid_stretch_            = 1.0;
  SpatialLocation box_midpoint_;
  SpatialLocation given_origin_;
  WorkFloat step_size_      = 0.5;
  int anchor_map_         = 10;
  int draw_count_        = 10;
  int burn_in_samples_ = 30;
  std::vector<std::string> basis_names_;
  std::string tally_label_{type_label};

public:
  const std::string& get_name() const { return tally_label_; }
  bool get_use_log_grad() const { return drift_enabled_; }
  bool get_basis_is_normed() const { return is_normalized_; }
  bool get_norm_by_volume() const { return normalize_by_volume_; }
  bool get_sample_stats() const { return record_statistics_; }
  bool get_report_accept_frac() const { return report_acceptance_ratio_; }
  EvalStrategy get_eval_mode() const { return eval_strategy_; }
  WorkFloat get_grid_scale() const { return grid_stretch_; }
  SpatialLocation get_midpoint() const { return box_midpoint_; }
  SpatialLocation get_anchor() const { return given_origin_; }
  bool get_midpoint_given() const { return center_given_; }
  bool get_origin_given() const { return corner_given_; }
  WorkFloat get_diffusion_dt() const { return step_size_; }
  int get_draw_count() const { return draw_count_; }
  int get_burn_in_samples() const { return burn_in_samples_; }
  const std::vector<std::string>& get_basis_orbital_names() const { return basis_names_; }
  QuadratureRule integration_method() const { return quadrature_rule_; }
  int anchorPoints() const { return anchor_map_; }
  template<typename T>
  friend class test_hooks::BasisDensityEstimatorTests;
};

extern template bool InputBlock::setIfPresent<simlib::SpatialDensityGridInput::QuadratureRule>(
    simlib::SpatialDensityGridInput::QuadratureRule& var,
    const std::string& tag);

}

#endif
