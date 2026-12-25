
#include "ParticleEnergyRecorderInput.h"
#include "Measurements/EstimatorSpec.h"

namespace simlib
{
ParticleEnergyRecorderInput::ParticleEnergyRecorderInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(echo_to_console_, "to_stdout");
  setIfPresent(tally_label_, "name");
}
}
