
#ifndef SIMLIB_MCDRIVERINPUT_H
#define SIMLIB_MCDRIVERINPUT_H

#include <optional>

#include "ConfigDefs.h"
#include "CoreData/XmlParamTable.h"
#include "DebugCheckFlags.h"
#include "EstimatorHubSpec.h"
#include "type_traits/template_kinds.hpp"

namespace simlib
{
class MCDriverInput
{
public:
  using IndexInteger             = MCTraits::IndexInteger;
  using WorkFloatType              = MCTraits::WorkFloatType;
  using HighPrecisionReal = MCTraits::FullReal;

  void loadFromXmlNode(xmlNodePtr cur);

  MCDriverInput()                                 = default;
  MCDriverInput(const MCDriverInput&)            = default;
  MCDriverInput& operator=(const MCDriverInput&) = default;
  MCDriverInput(MCDriverInput&&) noexcept;
  MCDriverInput& operator=(MCDriverInput&&) noexcept;

protected:
  bool scope_profiling_ = false;
  DebugCheckFlags debug_check_mask_ = DebugCheckFlags::NO_MODES;
  bool imbalance_tracking_ = false;


  bool cohort_serialize_walkers_ = false;
  int property_refresh_period_ = 100;
  IndexInteger num_cohorts_    = 0;
  IndexInteger population_size_     = 0;
  IndexInteger rank_walker_count_  = 0;
  IndexInteger wanted_samples_ = 0;
  IndexInteger inner_steps_         = 1;
  IndexInteger block_limit_ = 1;
  IndexInteger target_steps_ = 0;
  IndexInteger burn_in_steps_    = 0;
  WorkFloatType time_step_              = 0.1;
  WorkFloatType spin_step_mass_        = 1.0;
  IndexInteger recompute_block_gap_ = std::is_same<WorkFloatType, HighPrecisionReal>::value ? 10 : 1;
  bool append_enabled_                    = false;

  IndexInteger estimator_sampling_period_{1};

  std::string mc_method_{"bad_weight_flag"};
  std::string move_scheme_{"single_move"};

  std::optional<EstimatorHubSpec> estimator_config_;

  IndexInteger checkpoint_interval_ = 0;

  std::string drift_damping_kind_{"UNR"};
  WorkFloatType drift_damping_coeff_ = 1.0;


public:
  int get_property_refresh_period() const { return property_refresh_period_; }
  IndexInteger get_num_cohorts() const { return num_cohorts_; }
  IndexInteger get_rank_walker_count() const { return rank_walker_count_; }
  IndexInteger get_walker_budget() const { return population_size_; }
  IndexInteger get_sample_request() const { return wanted_samples_; }
  IndexInteger get_inner_steps() const { return inner_steps_; }
  IndexInteger get_block_limit() const { return block_limit_; }
  IndexInteger get_target_steps() const { return target_steps_; }
  IndexInteger get_burn_in_steps() const { return burn_in_steps_; }
  WorkFloatType get_time_step() const { return time_step_; }
  WorkFloatType get_spin_step_mass() const { return spin_step_mass_; }
  IndexInteger get_recompute_block_gap() const { return recompute_block_gap_; }
  bool get_append_enabled() const { return append_enabled_; }
  IndexInteger get_estimator_sampling_period() const { return estimator_sampling_period_; }
  IndexInteger get_checkpoint_interval() const { return checkpoint_interval_; }

  const std::string& get_mc_method() const { return mc_method_; }
  const std::string& get_move_scheme() const { return move_scheme_; }
  DebugCheckFlags get_debug_check_mask() const { return debug_check_mask_; }
  bool get_scope_profiling() const { return scope_profiling_; }
  bool hasSerializedWalkers() const { return cohort_serialize_walkers_; }
  bool get_imbalance_tracking() const { return imbalance_tracking_; }

  const std::string get_drift_damping_kind() const { return drift_damping_kind_; }
  WorkFloatType get_drift_damping_coeff() const { return drift_damping_coeff_; }

  const std::optional<EstimatorHubSpec>& get_estimator_settings() const { return estimator_config_; }
};

inline MCDriverInput::MCDriverInput(MCDriverInput&&) noexcept            = default;
inline MCDriverInput& MCDriverInput::operator=(MCDriverInput&&) noexcept = default;

}

#endif
