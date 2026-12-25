
#include "PairDistributionInput.h"
#include "Measurements/EstimatorSpec.h"

namespace simlib
{

PairDistributionInput::PairDistributionInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(tally_label_, "name");
  bin_count_given_ = setIfPresent(requested_bin_count_, "histogram_bins");
  max_radius_given_  = setIfPresent(max_radius_, "outermost_radius");
  bin_width_given_ = setIfPresent(bin_width_, "dr");
  setIfPresent(source_names_, "source_spec");
}

}
