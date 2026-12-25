

#include "OrbitalInfo.h"
#include <limits>


namespace simlib
{
using WorkFloatType = MCTraits::WorkFloatType;

const int OrbitalInfo::unset_index       = -1;
const int OrbitalInfo::unset_degeneracy  = -1;
const WorkFloatType OrbitalInfo::unset_energy = std::numeric_limits<WorkFloatType>::max();

OrbitalInfo::OrbitalInfo()
{
  index      = unset_index;
  level_multiplicity = unset_degeneracy;
  energy_unit_set     = unset_energy;
}

OrbitalInfo::OrbitalInfo(int index_in_set, WorkFloatType en)
{
  index      = index_in_set;
  level_multiplicity = unset_degeneracy;
  energy_unit_set     = en;
}

void OrbitalInfo::print_report(const std::string& pad) const
{
  if (index_known())
    run_log() << pad << "index      = " << index << std::endl;
  else
    run_log() << pad << "index      = not assigned" << std::endl;
  if (energy_known())
    run_log() << pad << "energy_unit_set     = " << energy_unit_set << std::endl;
  else
    run_log() << pad << "energy_unit_set     = not assigned" << std::endl;
  if (degeneracy_known())
    run_log() << pad << "level_multiplicity = " << level_multiplicity << std::endl;
  else
    run_log() << pad << "level_multiplicity = not assigned" << std::endl;
  run_log().flush();
}
}
