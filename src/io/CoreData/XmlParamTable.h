

#ifndef CORE_PARAM_REGISTRY_H
#define CORE_PARAM_REGISTRY_H

#include <map>
#include <string>
#include <complex>
#include "CoreData/CoreParameter.h"
#include "text_helpers.h"
#include "CoreContainers/FixedVector.h"

struct XmlParamTable : public CoreElementBase
{

  std::map<std::string, std::unique_ptr<CoreElementBase>> m_input_set;

  XmlParamTable(const char* attribute_name = "run_option") : CoreElementBase(attribute_name) {}

  inline bool get(std::ostream& os) const override
  {
    for (const auto& [name, param] : m_input_set)
      param->get(os);
    return true;
  }

  inline bool put(std::istream& is) override { return true; }

  bool put(xmlNodePtr cur) override;

  inline void reset() override {}

  template<class PDT>
  void add(PDT& species_coupling,
           const std::string& tag_key_in,
           std::vector<PDT> valid_options = {},
           TagPolicy status                  = TagPolicy::MAY_OMIT);

  template<class PDT>
  void assignNamedValue(const std::string& tag_key_in, PDT assigned_value);
};

extern template void XmlParamTable::add<std::string>(std::string&,
                                                    const std::string&,
                                                    std::vector<std::string>,
                                                    TagPolicy);
extern template void XmlParamTable::add<simlib::textvalue>(simlib::textvalue&,
                                                             const std::string&,
                                                             std::vector<simlib::textvalue>,
                                                             TagPolicy);
extern template void XmlParamTable::add<bool>(bool&, const std::string&, std::vector<bool>, TagPolicy);
extern template void XmlParamTable::add<int>(int&, const std::string&, std::vector<int>, TagPolicy);
extern template void XmlParamTable::add<double>(double&, const std::string&, std::vector<double>, TagPolicy);
extern template void XmlParamTable::add<float>(float&, const std::string&, std::vector<float>, TagPolicy);
extern template void XmlParamTable::add<std::complex<double>>(std::complex<double>&,
                                                             const std::string&,
                                                             std::vector<std::complex<double>>,
                                                             TagPolicy);
extern template void XmlParamTable::add<std::complex<float>>(std::complex<float>&,
                                                            const std::string&,
                                                            std::vector<std::complex<float>>,
                                                            TagPolicy);
extern template void XmlParamTable::add<simlib::FixedVector<int, 3u>>(simlib::FixedVector<int, 3u>&,
                                                                         const std::string&,
                                                                         std::vector<simlib::FixedVector<int, 3u>>,
                                                                         TagPolicy);

extern template void XmlParamTable::assignNamedValue<int>(const std::string& tag_key_in, int assigned_value);

#endif
