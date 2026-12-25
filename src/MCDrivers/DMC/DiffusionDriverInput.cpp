
#include "DiffusionDriverInput.h"

namespace simlib
{
DiffusionDriverInput::DiffusionDriverInput(int walkers_per_process) {}

void DiffusionDriverInput::loadFromXmlNode(xmlNodePtr node)
{
  XmlParamTable option_table;
  std::string reconfig_flag_str;
  std::string ref_energy_policy_str;
  std::string nonlocal_move_str;
  std::string second_order_move_str;
  option_table.add(reconfig_flag_str, "population_resample", {"no", "yes"});
  option_table.add(feedback_gain_, "population_gain");
  option_table.add(ref_energy_policy_str, "reference_update_policy", {"unlimited_history", "limited_history"});

  option_table.add(damping_coef_, "alpha");
  option_table.add(limit_coef_, "gamma");
  option_table.add(walker_headroom_, "reserve");
  option_table.add(nonlocal_move_str, "nonlocalmove", {"no", "yes", "v0", "v1", "v3"});
  option_table.add(nonlocal_move_str, "jump_moves", {"no", "yes", "v0", "v1", "v3"});
  option_table.add(second_order_move_str, "edge_diffusion", {"no", "yes"});

  option_table.put(node);

  second_order_move_ = second_order_move_str == "yes";

  population_reconfig_ = (reconfig_flag_str == "yes");

  if (nonlocal_move_str == "yes" || nonlocal_move_str == "v0")
  {
    run_summary() << "  Using Non-local T-moves v0, M. Casula, PRB 74, 161102(R) (2006)";
    tmove_variant_ = NonlocalMoveMode::V0;
  }
  else if (nonlocal_move_str == "v1")
  {
    run_summary() << "  Using Non-local T-moves v1, M. Casula et al., JCP 132, 154113 (2010)";
    tmove_variant_ = NonlocalMoveMode::V1;
  }
  else if (!(nonlocal_move_str == "v3")) {
    run_summary() << "  Using Locality Approximation";
    tmove_variant_ = NonlocalMoveMode::OFF;
  } else {
    run_summary() << "  Using Non-local T-moves v3, an approximation to v1";
    tmove_variant_ = NonlocalMoveMode::V3;
  }
  run_summary() << std::endl;

  if (walker_headroom_ < 1.0)
    throw std::runtime_error("You can only reserve walkers above the target walker count");

  if (ref_energy_policy_str == "unlimited_history")
    ref_energy_policy_ = DiffusionRefEnergyScheme::FULL_HISTORY;
  else
    ref_energy_policy_ = DiffusionRefEnergyScheme::WINDOWED_HISTORY;
}

std::ostream& operator<<(std::ostream& out_stream, const DiffusionDriverInput& input_to_print) { return out_stream; }

}
