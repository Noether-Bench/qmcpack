
#include "XmlParamTable.h"
#include <vector>
#include <libxml/xmlmemory.h>
#include <libxml/tree.h>
#include "StringHelpers.hpp"
#include "xml_helpers.h"

bool XmlParamTable::put(xmlNodePtr cur)
{
  using namespace simlib;
  if (cur == NULL)
    return true;
  cur            = cur->xmlChildrenNode;
  bool matched_any = false;
  while (cur != NULL)
  {
    std::string cname(lowercaseCopy(xmlStrToChars(cur->name)));
    if (auto tag_iter = m_input_set.find(cname); tag_iter == m_input_set.end())
    {
      if (cname == objectLabel)
      {
        std::string attribute_name(lowercaseCopy(readAttrString(cur, "name")));
        if (!attribute_name.empty())
        {
          if (auto it = m_input_set.find(attribute_name); it != m_input_set.end())
          {
            matched_any = true;
            it->second->put(cur);
          }
        }
      }
    }
    else
    {
      matched_any = true;
      tag_iter->second->put(cur);
    }
    cur = cur->next;
  }
  return matched_any;
}

template<class PDT>
void XmlParamTable::add(PDT& species_coupling, const std::string& tag_key_in, std::vector<PDT> valid_options, TagPolicy status)
{
  using namespace simlib;
  std::string attribute_name(lowercaseCopy(tag_key_in));
  if (auto it = m_input_set.find(attribute_name); it == m_input_set.end())
  {
    m_input_set[attribute_name] = std::make_unique<CoreParameter<PDT>>(species_coupling, attribute_name, std::move(valid_options), status);
  }
}

template<class PDT>
void XmlParamTable::assignNamedValue(const std::string& tag_key_in, PDT assigned_value)
{
  using namespace simlib;
  std::string attribute_name(lowercaseCopy(tag_key_in));
  if (auto it = m_input_set.find(attribute_name); it != m_input_set.end())
  {
    (dynamic_cast<CoreParameter<PDT>&>(*it->second)).assignNamedValue(assigned_value);
  }
}

template void XmlParamTable::add(std::string&, const std::string&, std::vector<std::string>, TagPolicy);
template void XmlParamTable::add(simlib::textvalue&,
                                const std::string&,
                                std::vector<simlib::textvalue>,
                                TagPolicy);
template void XmlParamTable::add<int>(int&, const std::string&, std::vector<int>, TagPolicy);
template void XmlParamTable::add<bool>(bool&, const std::string&, std::vector<bool>, TagPolicy);
template void XmlParamTable::add<double>(double&, const std::string&, std::vector<double>, TagPolicy);
template void XmlParamTable::add<float>(float&, const std::string&, std::vector<float>, TagPolicy);
template void XmlParamTable::add<std::complex<double>>(std::complex<double>&,
                                                      const std::string&,
                                                      std::vector<std::complex<double>>,
                                                      TagPolicy);
template void XmlParamTable::add<std::complex<float>>(std::complex<float>&,
                                                     const std::string&,
                                                     std::vector<std::complex<float>>,
                                                     TagPolicy);

template void XmlParamTable::add<simlib::FixedVector<int, 3u>>(simlib::FixedVector<int, 3u>&,
                                                                  const std::string&,
                                                                  std::vector<simlib::FixedVector<int, 3u>>,
                                                                  TagPolicy);

template void XmlParamTable::assignNamedValue<int>(const std::string& tag_key_in, int assigned_value);
