#ifndef SIMLIB_WALKERSLOTS_H
#define SIMLIB_WALKERSLOTS_H

#include <cstdint>
#include "config.h"

namespace simlib
{
struct WalkerSlots
{
  enum SlotIndex : int16_t
  {
    LOG_WAVEFUNC = 0,
    PSI_SIGN,
    BIAS_WEIGHT,
    SQ_DISP_ACCEPTED,
    SQ_DISP_PROPOSED,
    DRIFT_FACTOR,
    SECONDARY_ENERGY,
    LOCAL_ENERGY_PROP,
    LOCAL_POTENTIAL_PROP,
    PROPERTY_COUNT,
    PROPERTY_CAP = WALKER_PROP_CAPACITY
  };
};
}

#endif
