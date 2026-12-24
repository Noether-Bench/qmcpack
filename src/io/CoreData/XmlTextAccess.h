

#ifndef SIMLIB_XML_TEXT_ACCESS_H
#define SIMLIB_XML_TEXT_ACCESS_H

#include <string>
#include <string_view>
#include <libxml/xmlmemory.h>
#include <libxml/tree.h>

class XmlNodeText : public std::string
{
public:
  XmlNodeText(const xmlNodePtr cur)
  {
    xmlChar* raw_text = xmlNodeListGetString(cur->doc, cur->xmlChildrenNode, 1);
    if (raw_text)
    {
      assign((const char*)raw_text);
      xmlFree(raw_text);
    }
  }

  XmlNodeText(const std::string& in) : std::string(in) {}

  XmlNodeText(const char* in) : std::string(in) {}

  void writeNodeText(xmlNodePtr cur) const { xmlNodeSetContent(cur, (const xmlChar*)(this->c_str())); }
};

std::string readAttrString(const xmlNodePtr cur, const std::string_view name);

#endif
