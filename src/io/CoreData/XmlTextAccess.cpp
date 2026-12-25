

#include "XmlTextAccess.h"
#include "xml_helpers.h"

std::string readAttrString(const xmlNodePtr cur, const std::string_view name)
{
  std::string attr_string;
  const std::string attr_name(name);
  xmlChar* raw_attr = xmlGetProp(cur, charPtrToXmlChar(attr_name.c_str()));
  if (raw_attr)
  {
    attr_string.assign(xmlStrToChars(raw_attr));
    xmlFree(raw_attr);
  }
  return attr_string;
}
