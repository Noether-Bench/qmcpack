

#ifndef CORE_ATTRIBUTE_SET_H
#define CORE_ATTRIBUTE_SET_H

#include <map>
#include <string>
#include "CoreData/CoreParameter.h"

struct CoreAttributeSet
{
  std::map<std::string, std::unique_ptr<CoreElementBase>> m_input_set;

  bool get(std::ostream& os) const
  {
    for (const auto& [name, param] : m_input_set)
      param->get(os);
    return true;
  }

  template<class PDT>
  void add(PDT& species_coupling,
           const std::string& attribute_name,
           std::vector<PDT> valid_options = {},
           TagPolicy status                    = TagPolicy::MAY_OMIT)
  {
    if (auto it = m_input_set.find(attribute_name); it == m_input_set.end())
      m_input_set[attribute_name] = std::make_unique<CoreParameter<PDT>>(species_coupling, attribute_name, std::move(valid_options), status);
  }

  bool put(xmlNodePtr cur)
  {
    xmlAttrPtr att = cur->properties;
    while (att != NULL)
    {
      std::string attribute_name((const char*)(att->name));
      if (auto it = m_input_set.find(attribute_name); it != m_input_set.end())
      {
        std::istringstream stream((const char*)(att->children->content));
        it->second->put(stream);
      }
      att = att->next;
    }
    return true;
  }
};
#endif
