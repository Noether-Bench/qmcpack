
#include "RegionEnergyTallyInput.h"
#include "Measurements/EstimatorSpec.h"

namespace simlib
{

RegionEnergyTallyInput::RegionEnergyTallyInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(tally_label_, "name");
  setIfPresent(dynamic_set_name_, "dynamic");
  setIfPresent(static_set_name_, "static");
  setIfPresent(tally_at_ions_, "ion_points");
  setIfPresent(anchor_input_, "reference_points");
}

std::vector<SpatialBinnerInput> RegionEnergyTallyInput::spaceGridConfigs() const
{
  auto raw_grid_list = xml_section_.get<std::vector<std::any>>("spatialbinner");
  std::vector<SpatialBinnerInput> parsed_grids;
  for (auto& bin_counts : raw_grid_list)
    parsed_grids.emplace_back(std::any_cast<SpatialBinnerInput>(bin_counts));
  return parsed_grids;
}

}
