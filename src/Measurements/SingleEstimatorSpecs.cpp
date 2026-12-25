
#include "SingleEstimatorSpecs.h"
#include "Inputs/InputBlock.h"
#include "EstimatorSpec.h"
#include "StringHelpers.hpp"

namespace simlib
{
void readLegacyTypeAndName(InputBlock& xml_section_, std::string& type, std::string& name)
{
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(type, "type");
  setIfPresent(name, "name");
  if (name.empty())
    name = type;
  if (type.empty())
    type = name;
}

EnergyTallyInput::EnergyTallyInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  readLegacyTypeAndName(xml_section_, tally_kind_, tally_label_);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(emit_h5_, "hdf5");
  if (lowercaseCopy(tally_kind_) == "elocal")
    tally_kind_ = "localenergy";
}

CorrSamplingEnergyTallyInput::CorrSamplingEnergyTallyInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  readLegacyTypeAndName(xml_section_, tally_kind_, tally_label_);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(trial_wf_count_, "npsi");
}

ReptationEnergyTallyInput::ReptationEnergyTallyInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  readLegacyTypeAndName(xml_section_, tally_kind_, tally_label_);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(observable_count_, "nobs");
}

}
