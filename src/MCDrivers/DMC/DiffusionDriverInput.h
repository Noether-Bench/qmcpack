
#ifndef SIMLIB_DIFFUSIONDRIVERINPUT_H
#define SIMLIB_DIFFUSIONDRIVERINPUT_H

#include "ConfigDefs.h"
#include "CoreData/XmlParamTable.h"
#include "DMC/DiffusionRefEnergyScheme.h"
#include "Pseudo/NonlocalMoveMode.h"

namespace simlib
{
class DiffusionDriverInput
{
public:
  using IndexInteger             = MCTraits::IndexInteger;
  using WorkFloatType              = MCTraits::WorkFloatType;
  using HighPrecisionReal = MCTraits::FullReal;
  DiffusionDriverInput(){};
  DiffusionDriverInput(int walkers_per_process);
  void loadFromXmlNode(xmlNodePtr input_xml_node);

  bool get_population_reconfig() const { return population_reconfig_; }
  double get_feedback_gain() const { return feedback_gain_; }
  DiffusionRefEnergyScheme get_ref_energy_policy() const { return ref_energy_policy_; }
  NonlocalMoveMode get_nonlocal_move() const { return tmove_variant_; }
  bool get_potential_diffusion_enabled() const { return second_order_move_; }
  double get_damping_coef() const { return damping_coef_; }
  double get_limit_coef() const { return limit_coef_; }
  WorkFloatType get_walker_headroom() const { return walker_headroom_; }

private:
  double feedback_gain_ = 1.0;
  DiffusionRefEnergyScheme ref_energy_policy_;
  std::string WalkerKillOption;
  std::string WalkerSwapOption;
  bool population_reconfig_ = false;
  NonlocalMoveMode tmove_variant_ = NonlocalMoveMode::OFF;
  bool second_order_move_ = false;
  WorkFloatType walker_headroom_ = 1.0;
  double damping_coef_     = 0.0;
  double limit_coef_     = 0.0;
public:
  friend std::ostream& operator<<(std::ostream& out_stream, const DiffusionDriverInput& printable_input);
};

extern std::ostream& operator<<(std::ostream& out_stream, const DiffusionDriverInput& printable_input);

}
#endif
