
#include "OverlapRefreshTallyInput.h"
#include "Measurements/EstimatorSpec.h"

namespace simlib
{
OverlapRefreshTallyInput::OverlapRefreshTallyInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(tally_label_, "name");
}

}
