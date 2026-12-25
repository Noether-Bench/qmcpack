

#ifndef SIMLIB_ATOMBASISBUILDER_H
#define SIMLIB_ATOMBASISBUILDER_H


#include "Transport/MpiContextHolder.h"
#include "hdf/h5io_store.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"

namespace simlib
{
template<typename COT>
class AtomBasisBuilder : public MpiContextHolder
{
public:
  enum
  {
    RAW_LAYOUT    = 0,
    GAUSSIAN_LAYOUT = 1,
    NATURAL_LAYOUT,
    CARTESIAN_LAYOUT,
    MOD_NATURAL_LAYOUT,
    DIRAC_CARTESIAN_LAYOUT
  };

private:
  bool addMSign;
  int ylmlayout;
  std::string YlmScheme;
  std::string sph;
  std::string basisKind;
  std::string chemicalSymbol;
  std::string NormApplied;

  std::map<std::string, int> RadialIdMap;

  std::map<std::string, int> qnumber_ids;

public:
  AtomBasisBuilder(const std::string& elemName, MpiContext& comm);

  bool put(xmlNodePtr cur);
  bool loadCenterH5(h5io_store& hin);

  ORBITALSet* createOrbitalSetFromXML(xmlNodePtr cur) { return 0; }

  std::unique_ptr<COT> makeAtomSet(xmlNodePtr cur);
  std::unique_ptr<COT> makeAtomSetH5(h5io_store& hin);

  int harmonicExpansion(COT* aos, std::vector<int>& all_radial_ids, int ylmlayout = RAW_LAYOUT);
};
}
#endif
