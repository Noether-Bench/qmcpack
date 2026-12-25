
#include "AnchorSetInput.h"

#include <sstream>

#include "Measurements/EstimatorSpec.h"
#include "StringHelpers.hpp"

namespace simlib
{
template bool InputBlock::setIfPresent<AnchorSetInput::PointFrame>(AnchorSetInput::PointFrame& var,
                                                                      const std::string& tag);

AnchorSetInput::AnchorSetInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(frame_kind_, "coord");
  readAnchorSetXML(cur);
}


void AnchorSetInput::readAnchorSetXML(xmlNodePtr cur)
{
  using string_helpers::splitIntoGroups;
  using string_helpers::trimWhitespace;

  std::string node_text{XmlNodeText{cur}};
  std::vector<std::string_view> point_rows = splitIntoGroups(trimWhitespace(node_text), "\n");
  for (int i = 0; i < point_rows.size(); i++)
  {
    auto trimmed_row                   = trimWhitespace(point_rows[i]);
    std::vector<std::string_view> axis_tokens = splitIntoGroups(trimmed_row, " ");
    if (axis_tokens.size() != CORE_DIM + 1)
    {
      std::ostringstream error;
      error << message_context << "reference point has 4 entries, given " << axis_tokens.size() << ": " << point_rows[i];
      throw UniformAbortError(error.str());
    }
    else
    {
      SpacePoint rp;
      for (int d = 0; d < CORE_DIM; d++)
      {
        try
        {
          rp[d] = std::stod(std::string(axis_tokens[d + 1].begin(), axis_tokens[d + 1].size()));
        }
        catch (const std::invalid_argument& ia)
        {
          throw UniformAbortError(ia.what());
        }
      }

      anchor_map_[std::string(axis_tokens[0].begin(), axis_tokens[0].size())] = rp;
    }
  }
}

std::any AnchorSetInput::AnchorSetInputSection::resolveEnumChoice(const std::string& name) const
{
  return resolveEnumAny(name, get<std::string>(name), enum_name_table);
}

std::any makeAnchorSetInput(xmlNodePtr cur, std::string& registered_key)
{
  AnchorSetInput rpi{cur};
  registered_key = "referencepoints";
  return rpi;
}

}
