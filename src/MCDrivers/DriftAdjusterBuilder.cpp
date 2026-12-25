

#include "DriftAdjusterBuilder.h"
#include "MCDrivers/DriftModifierSoftCapped.h"
#include "CoreData/XmlParamTable.h"
#include "Transport/UniformAbortError.h"

namespace simlib
{
DriftAdjusterBase* createDriftAdjuster(xmlNodePtr cur, const MpiContext& mpiContext)
{
  std::string SchemeName("UNR");
  XmlParamTable m_input_set;
  m_input_set.add(SchemeName, "drift_adjuster");
  m_input_set.put(cur);
  if (SchemeName != "UNR")
    throw UniformAbortError("createDriftAdjuster unknown drift_adjuster " + SchemeName);
  DriftAdjusterBase* DriftAdjuster = new DriftModifierSoftCapped;
  return DriftAdjuster;
}

DriftAdjusterBase* createDriftAdjuster(const std::string& drift_adjuster_str, MCTraits::WorkFloatType drift_cap)
{
  std::string lowered_name(lowercaseCopy(drift_adjuster_str));
  if (lowered_name != "unr")
    throw std::runtime_error("createDriftAdjuster unknown drift_adjuster ");
  DriftAdjusterBase* DriftAdjuster = new DriftModifierSoftCapped(drift_cap);
  return DriftAdjuster;
}

}
