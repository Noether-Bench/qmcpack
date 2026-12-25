#include "KSpaceOccupationInput.h"

namespace simlib
{

KSpaceOccupationInput::KSpaceOccupationInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);

  auto setIfPresent = [&](auto& var, const std::string& tag) -> bool { return xml_section_.setIfPresent(var, tag); };
  setIfPresent(tally_label_, "name");
  setIfPresent(draw_count_, "draw_total");
  setIfPresent(sphere_cutoff_, "max_cutoff");
  setIfPresent(axis_cutoff0_, "kmax0");
  setIfPresent(axis_cutoff1_, "kmax1");
  setIfPresent(axis_cutoff2_, "kmax2");
}


}

