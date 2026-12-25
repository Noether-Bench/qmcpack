

#ifndef SIMLIB_DISTANCETABLE_H
#define SIMLIB_DISTANCETABLE_H

#include "SpatialSets/ParticleSystem.h"

namespace simlib
{

std::unique_ptr<SeparationTableAA> buildSelfDistanceTableAA(const ParticleSystem& s, std::ostream& table_info_stream);

inline std::unique_ptr<SeparationTableAA> buildSelfDistanceTable(const ParticleSystem& s, std::ostream& table_info_stream)
{
  return buildSelfDistanceTableAA(s, table_info_stream);
}

std::unique_ptr<SeparationTableAB> buildCrossDistanceTableAB(const ParticleSystem& s,
                                                       const std::string& target_set_name,
                                                       std::ostream& table_info_stream);

}
#endif
