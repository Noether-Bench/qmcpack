
#ifndef SIMLIB_MC_TYPES_H
#define SIMLIB_MC_TYPES_H

#include "CoreContainers/FixedVector.h"
#include "CoreContainers/FullTensor.h"
#include <complex>

namespace simlib
{
template<typename ScalarKind, int DIM>
class MCTypes final
{
public:
  using WorkFloatType    = ScalarKind;
  using ComplexNum = std::complex<ScalarKind>;
#ifdef MC_COMPLEX
  using ValueType = ComplexNum;
#else
  using ValueType = WorkFloatType;
#endif
  using SpatialDeriv   = FixedVector<ValueType, DIM>;
  using PointVec    = FixedVector<WorkFloatType, DIM>;
  using SpatialTensor = FullTensor<WorkFloatType, DIM>;
};

}
#endif
