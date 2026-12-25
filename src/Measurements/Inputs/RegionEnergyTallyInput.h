
#ifndef SIMLIB_REGION_ENERGY_TALLY_INPUT_H
#define SIMLIB_REGION_ENERGY_TALLY_INPUT_H

#include "InputBlock.h"
#include "AnchorSetInput.h"
#include "SpatialBinnerInput.h"

namespace simlib
{
class RegionEnergyTallyEstimator;
template<typename ELEM_TYPE>
class BinnedValueGrid;


class RegionEnergyTallyInput
{
public:
  using EstimatorClass = RegionEnergyTallyEstimator;

  static constexpr std::string_view type_label{"EnergyField"};
  class RegionEnergyTallyInputSection : public InputBlock
  {
  public:
    RegionEnergyTallyInputSection()
    {
      block_name = type_label;
      attributes   = {"name", "dynamic", "static", "ion_points"};
      value_tags   = {"reference_points", "spatialbinner"};
      strings      = {"name", "dynamic", "static"};
      boolean_keys        = {"ion_points"};
      nested_tags    = {"reference_points", "spatialbinner"};
      multiple     = {"spatialbinner"};
      required     = {"spatialbinner"};
      registerNested("reference_points", makeAnchorSetInput);
      registerNested("spatialbinner", makeSpatialBinnerInput);
    }
    RegionEnergyTallyInputSection(const RegionEnergyTallyInputSection&) = default;
  };

  using WorkFloat = MCTraits::WorkFloatType;

  RegionEnergyTallyInput(const RegionEnergyTallyInput&) = default;
  RegionEnergyTallyInput(xmlNodePtr cur);

  const std::string& get_name() const { return tally_label_; }
  const std::string& dynamicSetName() const { return dynamic_set_name_; }
  const std::string& staticSetName() const { return static_set_name_; }
  AnchorSetInput anchorInput() const { return anchor_input_; }
  std::vector<SpatialBinnerInput> spaceGridConfigs() const;
  const bool& tallyAtIons() const { return tally_at_ions_; }

private:
  std::string tally_label_{type_label};
  std::string dynamic_set_name_{"e"};
  std::string static_set_name_{};
  bool tally_at_ions_{false};
  RegionEnergyTallyInputSection xml_section_;
  AnchorSetInput anchor_input_;
};

}

#endif
