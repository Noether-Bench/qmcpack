

#ifndef SIMLIB_ORBITALSET_BUILDER_H
#define SIMLIB_ORBITALSET_BUILDER_H

#include <memory>
#include <vector>
#include <string>
#include "Transport/MpiContextHolder.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetInfo.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetInputInfo.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "hdf/h5io_store.h"

namespace simlib
{
class OrbitalSetBuilder : public MCTraits, public MpiContextHolder
{
public:
  using index_list_t  = std::vector<int>;
  using energy_list_t = std::vector<WorkFloatType>;

  bool is_legacy;

  std::vector<std::unique_ptr<OrbitalSetInfo>> orbital_info_store;

  OrbitalSetBuilder(const std::string& xml_type_name, MpiContext& comm, std::string_view impl_type_name = "");
  virtual ~OrbitalSetBuilder() {}

  void ensure_state_slots(int set_count = 1);

  inline void invalidate_states(int index = 0) { orbital_info_store[index]->reopen(); }

  inline void reset_state_info(int index = 0) { orbital_info_store[index]->clear(); }

  std::unique_ptr<ORBITALSet> createOrbitalSet(xmlNodePtr cur);

  std::unique_ptr<ORBITALSet> createRotatedOrbitalSet(xmlNodePtr cur);

  const std::string& getXmlTypeName() const { return xml_type_name_; }

protected:
  virtual std::unique_ptr<ORBITALSet> createOrbitalSetFromXML(xmlNodePtr cur) = 0;

  virtual std::unique_ptr<ORBITALSet> createOrbitalSet(xmlNodePtr cur, OrbitalSetInputInfo& set_input_spec);

  const std::string xml_type_name_;

  const std::string impl_type_name_;
};

}
#endif
