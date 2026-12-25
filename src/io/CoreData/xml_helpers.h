

#ifndef CORE_XML_HELPERS_H
#define CORE_XML_HELPERS_H
#include <iostream>
#include <sstream>
#include <iomanip>
#include <iosfwd>
#include <string>
#include <vector>
#include <algorithm>
#include "XmlTextAccess.h"
#include "text_helpers.h"


inline char* xmlStrToChars(xmlChar* c) { return static_cast<char*>(static_cast<void*>(c)); }

inline const char* xmlStrToChars(const xmlChar* c) { return static_cast<const char*>(static_cast<const void*>(c)); }

inline xmlChar* charPtrToXmlChar(char* c) { return static_cast<xmlChar*>(static_cast<void*>(c)); }

inline const xmlChar* charPtrToXmlChar(const char* c)
{
  return static_cast<const xmlChar*>(static_cast<const void*>(c));
}

std::string lowerTagName(xmlNodePtr cur);

template<class T>
bool loadArrayContent(T& a, xmlNodePtr cur)
{
  std::istringstream stream(XmlNodeText{cur});
  stream >> a;
  return !stream.fail();
}

template<class IT>
bool loadArrayContent(IT first, IT last, xmlNodePtr cur)
{
  std::istringstream stream(XmlNodeText{cur});
  bool result_ok = true;
  while (result_ok && first != last)
  {
    stream >> *first++;
    result_ok = !stream.fail();
  }
  return result_ok;
}

template<class T>
bool setNodeContent(const T& a, xmlNodePtr cur)
{
  if (cur->children == NULL)
    return false;
  std::stringstream s;
  s.setf(std::ios::scientific, std::ios::floatfield);
  s.precision(10);
  s << a;
  const XmlNodeText xml_text_writer(s.str());
  xml_text_writer.writeNodeText(cur);
  return true;
}

template<class T>
inline bool loadArrayContent(std::vector<T>& a, const xmlNodePtr cur)
{
  if (cur->children == NULL)
    return false;
  a = simlib::parseTokenList<T>(XmlNodeText{cur});
  return true;
}

template<class T>
inline bool setNodeContent(const std::vector<T>& a, xmlNodePtr cur)
{
  std::stringstream s;
  s.precision(10);
  for (int i = 0; i < a.size(); i++)
    s << ' ' << a[i];
  const XmlNodeText xml_text_writer(s.str());
  xml_text_writer.writeNodeText(cur);
  return true;
}

template<class F>
void forEachChild(const xmlNodePtr cur, const F& radial_fn)
{
  xmlNodePtr xml_element_node = cur->children;
  while (xml_element_node != NULL)
  {
    std::string cname((const char*)(xml_element_node->name));
    radial_fn(cname, xml_element_node);
    xml_element_node = xml_element_node->next;
  }
}

#endif
