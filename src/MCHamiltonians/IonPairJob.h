

#ifndef SIMLIB_NonlocalPotentialTask_H
#define SIMLIB_NonlocalPotentialTask_H

#include "CoreContainers/FixedVector.h"

namespace simlib
{
template<typename T>
struct IonPairJob
{
  using WorkFloatType = T;
  using PointVec  = FixedVector<WorkFloatType, 3>;
  const int ion_ordinal;
  const int electron_slot;
  const WorkFloatType pair_dist;
  const PointVec ion_electron_offset;

  IonPairJob(const int ion_index_in,
          const int electron_index_in,
          const WorkFloatType pair_dist_in,
          const PointVec& pair_displacement_in)
      : ion_ordinal(ion_index_in),
        electron_slot(electron_index_in),
        pair_dist(pair_dist_in),
        ion_electron_offset(pair_displacement_in)
  {}
};
}
#endif
