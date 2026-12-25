

#include "SpeciesRegistry.h"
#include <algorithm>
namespace simlib
{
void SpeciesRegistry::create(unsigned m)
{
  if (m > 0)
  {
    speciesLabelList.insert(speciesLabelList.end(), m, std::string("none"));
    for (auto& d : attrib_values)
    {
      d.insert(d.end(), m, 0);
    }
    TotalCount += m;
  }
}

int SpeciesRegistry::registerSpecies(const std::string& attribute_name)
{
  int i = speciesIndexOf(attribute_name);
  if (i == TotalCount)
  {
    create(1);
    speciesLabelList[i] = attribute_name;
  }
  return i;
}

int SpeciesRegistry::registerAttribute(const std::string& attribute_name)
{
  int i = 0;
  while (i < attrib_labels.size())
  {
    if (attrib_labels[i] == attribute_name)
      return i;
    i++;
  }
  attrib_labels.push_back(attribute_name);
  int n = attrib_values.size();
  attrib_values.push_back(AttribColumn_t(TotalCount));
  return n;
}

int SpeciesRegistry::lookupAttribute(const std::string& attribute_name) const
{
  for (int i = 0; i < attrib_labels.size(); i++)
  {
    if (attrib_labels[i] == attribute_name)
      return i;
  }
  return attrib_labels.size();
}

bool SpeciesRegistry::containsAttribute(const std::string& attribute_name) const
{
  return std::find(attrib_labels.begin(), attrib_labels.end(), attribute_name) != attrib_labels.end();
}

}
