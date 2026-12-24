

#ifndef CORE_PARTICLELAYOUT_SERIAL_UTILITY_H
#define CORE_PARTICLELAYOUT_SERIAL_UTILITY_H

#include "CoreData/CoreElementBase.h"
#include "ConfigDefs.h"

namespace simlib
{
class LatticeReader
{
  using LatticeType = PeriodicCell;
  LatticeType& parsed_object_;

public:
  LatticeReader(LatticeType& lat) : parsed_object_(lat) {}
  bool put(xmlNodePtr cur);
};


class LatticeXMLEmitter
{
  using LatticeType = PeriodicCell;
  const LatticeType& parsed_object_;

public:
  LatticeXMLEmitter(const LatticeType& lat) : parsed_object_(lat) {}
  bool get(std::ostream&) const;
  xmlNodePtr buildNode();
};


}
#endif
