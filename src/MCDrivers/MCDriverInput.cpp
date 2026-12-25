

#include "CoreData/AttributeCollection.h"
#include "MCDriverInput.h"
#include "EstimatorInputBundle.h"
#include "Threading/ThreadQuery.hpp"
#include "StringHelpers.hpp"
#include "Transport/UniformAbortError.h"

namespace simlib
{
void MCDriverInput::loadFromXmlNode(xmlNodePtr cur)
{

  std::string debug_checks_option;
  std::string measure_imbalance_option;
  int unsupported_int = 0;

  XmlParamTable xml_parameters;
  xml_parameters.add(property_refresh_period_, "checkProperties");
  xml_parameters.add(property_refresh_period_, "checkproperties");
  xml_parameters.add(property_refresh_period_, "check_properties");
  xml_parameters.add(block_limit_, "block_count_target");
  xml_parameters.add(target_steps_, "step_count");
  xml_parameters.add(inner_steps_, "inner_steps");
  xml_parameters.add(inner_steps_, "sub_steps");
  xml_parameters.add(burn_in_steps_, "equilibrationsteps");
  xml_parameters.add(burn_in_steps_, "equilibration_count");
  xml_parameters.add(num_cohorts_, "cohorts");
  xml_parameters.add(cohort_serialize_walkers_, "cohort_serialize_walkers", {false});
  xml_parameters.add(rank_walker_count_, "walkers_per_process");
  xml_parameters.add(unsupported_int, "walker_list", {}, TagPolicy::UNSUPPORTED);
  xml_parameters.add(population_size_, "population_size");
  xml_parameters.add(unsupported_int, "stepsbetweensamples", {}, TagPolicy::UNSUPPORTED);
  xml_parameters.add(unsupported_int, "samplesperthread", {}, TagPolicy::UNSUPPORTED);
  xml_parameters.add(estimator_sampling_period_, "estimator_period");
  xml_parameters.add(wanted_samples_, "draw_total");
  xml_parameters.add(time_step_, "diffusion_dt");
  xml_parameters.add(time_step_, "time_step");
  xml_parameters.add(time_step_, "tau");
  xml_parameters.add(spin_step_mass_, "spin_mass_param");
  xml_parameters.add(recompute_block_gap_, "blocks_between_recompute");
  xml_parameters.add(drift_damping_kind_, "drift_adjuster");
  xml_parameters.add(drift_damping_coeff_, "drift_UNR_a");
  xml_parameters.add(debug_checks_option, "debug_checks",
                    {"no", "all", "checkGL_after_load", "checkGL_after_moves", "checkGL_after_tmove"});
  xml_parameters.add(imbalance_tracking_, "measure_imbalance", {false});

  CoreAttributeSet xml_option_set;
  xml_option_set.add(mc_method_, "method");
  xml_option_set.add(move_scheme_, "move");
  xml_option_set.add(scope_profiling_, "profiling");
  xml_option_set.add(checkpoint_interval_, "restart_save");
  xml_option_set.put(cur);

  if (cur != NULL)
  {
    xml_parameters.put(cur);

    xmlNodePtr subtree_node = cur->children;
    while (subtree_node != NULL)
    {
      std::string cname{lowercaseCopy(xmlStrToChars(subtree_node->name))};
      if (cname == "restart_save")
      {
        CoreAttributeSet param_option_set;
        param_option_set.add(checkpoint_interval_, "period");
        param_option_set.put(subtree_node);
      }
      else if (cname == "measurements" || cname == "built_est")
      {
        if (estimator_config_)
          estimator_config_->loadFromXmlNode(subtree_node);
        else
          estimator_config_ = std::optional<EstimatorHubSpec>(std::in_place, subtree_node);
      }
      subtree_node = subtree_node->next;
    }
  }

  if (cohort_serialize_walkers_)
    run_summary() << "  Batched operations are serialized over walkers." << std::endl;
  if (scope_profiling_)
    run_summary() << "  Profiler data collection is enabled in this driver scope." << std::endl;

  if (debug_checks_option == "no")
    debug_check_mask_ = DebugCheckFlags::NO_MODES;
  else
  {
    if (debug_checks_option == "all" || debug_checks_option == "checkGL_after_load")
      debug_check_mask_ |= DebugCheckFlags::VERIFY_LOGGRAD_AFTER_LOAD;
    if (debug_checks_option == "all" || debug_checks_option == "checkGL_after_moves")
      debug_check_mask_ |= DebugCheckFlags::VERIFY_LOGGRAD_AFTER_MOVES;
    if (debug_checks_option == "all" || debug_checks_option == "checkGL_after_tmove")
      debug_check_mask_ |= DebugCheckFlags::VERIFY_LOGGRAD_AFTER_TMOVE;
  }

  const std::string message_context{"MCDriverInput: "};
  if (target_steps_ % estimator_sampling_period_ != 0)
  {
    throw UniformAbortError(message_context + " steps must be a multiple of estimator measurement period!");
  }
}

}
