
#ifndef SIMLIB_MC_PSI_TYPES_HPP
#define SIMLIB_MC_PSI_TYPES_HPP

#include "config.h"
#include "type_traits/complex_support.hpp"
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/FullTensor.h"

namespace simlib
{

template<typename SCALAR, typename FULL_SCALAR>
struct PsiTypes final
{
  using NumScalar         = SCALAR;
  using PreciseValue = FULL_SCALAR;
  using WorkFloat          = RealOf<NumScalar>;
  using HighPrecNumber  = RealOf<PreciseValue>;
  using ComplexNumber       = std::complex<WorkFloat>;
  using WaveAmplitude = FULL_SCALAR;
  using GradientVec     = FixedVector<NumScalar, CORE_DIM>;
  using SecondDeriv     = FullTensor<NumScalar, CORE_DIM>;
  using LogPsiValue = std::complex<HighPrecNumber>;
};

}
#endif
