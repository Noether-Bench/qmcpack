
#include "xml_helpers.h"
#include "StringHelpers.hpp"

std::string lowerTagName(xmlNodePtr cur)
{
  return simlib::lowercaseCopy(xmlStrToChars(cur->name));
}
