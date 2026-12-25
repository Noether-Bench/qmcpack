

#ifndef SIMLIB_DRIFTADJUSTER_BUILDER_H
#define SIMLIB_DRIFTADJUSTER_BUILDER_H


#include "MCDrivers/DriftAdjusterBase.h"
#include "Transport/MpiContext.h"

namespace simlib
{
DriftAdjusterBase* createDriftAdjuster(xmlNodePtr cur, const MpiContext& mpiContext);

DriftAdjusterBase* createDriftAdjuster(const std::string& drift_adjuster_str, MCTraits::WorkFloatType drift_cap);
}

#endif
