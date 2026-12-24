

#ifndef SIMLIB_SPECIES_REGISTRY_H
#define SIMLIB_SPECIES_REGISTRY_H

#include <string>
#include <vector>

namespace simlib
{
class SpeciesRegistry
{
public:
  using ScalarReal        = double;
  using AttribColumn_t = std::vector<ScalarReal>;
  using AttribTable_t    = std::vector<AttribColumn_t>;

  unsigned TotalCount = 0;

  std::vector<std::string> speciesLabelList;

  std::vector<std::string> attrib_labels;

  AttribTable_t attrib_values;

  inline int size() const { return TotalCount; }
  inline int particleCount() const { return TotalCount; }
  inline int numAttributes() const { return attrib_values.size(); }

  int registerSpecies(const std::string& attribute_name);

  int registerAttribute(const std::string& attribute_name);

  int lookupAttribute(const std::string& attribute_name) const;

  bool containsAttribute(const std::string& attribute_name) const;

  inline double operator()(int i, int j) const { return attrib_values[i][j]; }

  inline double& operator()(int i, int j) { return attrib_values[i][j]; }

  void create(unsigned m);

  inline int speciesIndexOf(const std::string& name) const
  {
    int i = 0;
    while (i < speciesLabelList.size())
    {
      if (speciesLabelList[i] == name)
        return i;
      i++;
    }
    return i;
  }

  inline int lookupAttributeIndex(const std::string& name) const { return indexOfName(name, attrib_labels); }

  inline int indexOfName(const std::string& name, const std::vector<std::string>& name_list) const
  {
    int i = 0;
    while (i < name_list.size())
    {
      if (name_list[i] == name)
        return i;
      i++;
    }
    return -1;
  }

  inline const std::string& speciesLabel(int index) const { return speciesLabelList[index]; }
};
}
#endif
