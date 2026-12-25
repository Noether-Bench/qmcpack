

#ifndef CORE_XML_ARRAY_CONTENT_IO_H
#define CORE_XML_ARRAY_CONTENT_IO_H
#include "CoreData/xml_helpers.h"
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/CoreMatrix.h"
template<class T>
inline bool loadArrayContent(simlib::Vector<T>& a, xmlNodePtr cur)
{
  std::istringstream stream(XmlNodeText{cur});
  int i = 0;
  int n(a.size());
  while (!stream.eof() && i < n)
  {
    stream >> a[i++];
  }
  return true;
}

template<typename T>
inline bool loadArrayContent(simlib::Table2D<T>& a, xmlNodePtr cur)
{
  std::istringstream stream(XmlNodeText{cur});
  int i = 0, component_total = a.size();
  while (!stream.eof() && i < component_total)
  {
    stream >> a(i++);
  }
  return true;
}

#endif
