
#ifndef SIMLIB_PRECISION_TYPE_HPP
#define SIMLIB_PRECISION_TYPE_HPP
#include <config.h>

#define DECLARE_PRECISION_TYPES                              \
  using coordRealType    = CORE_PRECISION;                    \
  using fullPrecisionReal    = CORE_PRECISION_FULL;               \
  using PointVec      = FixedVector<coordRealType, CORE_DIM>;
#endif
