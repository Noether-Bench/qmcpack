

#ifndef SIMLIB_RANDOMFILLER_H
#define SIMLIB_RANDOMFILLER_H
#include <algorithm>
#include <type_traits>
#include "CoreContainers/CoreMatrix.h"
#include "ParticleCommon/ParticleArray.h"
#include "SpatialSets/MoveOffsets.hpp"
#include "config/stdlib/MathDefs.h"

namespace simlib
{
template<class T, class RG>
inline void fillGaussianArray(T* restrict a, unsigned n, RG& rng)
{
  CORE_PRECISION_FULL one_minus_epsilon = 1.0 - std::numeric_limits<CORE_PRECISION_FULL>::epsilon();
  int nm1                                     = n - 1;
  CORE_PRECISION_FULL temp1, temp2;
  for (int i = 0; i < nm1; i += 2)
  {
    temp1    = std::sqrt(-2.0 * std::log(1.0 - one_minus_epsilon * rng()));
    temp2    = 2.0 * M_PI * rng();
    a[i]     = temp1 * std::cos(temp2);
    a[i + 1] = temp1 * std::sin(temp2);
  }
  if (n % 2 == 1)
  {
    temp1  = std::sqrt(-2.0 * std::log(1.0 - one_minus_epsilon * rng()));
    temp2  = 2.0 * M_PI * rng();
    a[nm1] = temp1 * std::cos(temp2);
  }
}

template<class T, class RG>
inline void fillUniformArray(T* restrict a, unsigned n, RG& rng)
{
  for (int i = 0; i < n; i++)
    a[i] = rng();
}

template<typename T, unsigned D, class RG>
inline void fillGaussianWithEngine(ParticleArray<FixedVector<T, D>>& a, RG& rng)
{
  fillGaussianArray(&(a[0][0]), a.size() * D, rng);
}

template<typename T, unsigned D, class RG>
inline void fillGaussianWithEngine(std::vector<FixedVector<T, D>>& a, RG& rng)
{
  fillGaussianArray(&(a[0][0]), a.size() * D, rng);
}

template<typename T, class RG>
inline void fillGaussianWithEngine(std::vector<T>& a, RG& rng)
{
  static_assert(std::is_floating_point<T>::value,
                "fillGaussianWithEngine(std::vector<T>...) only implemented for floating point T");
  fillGaussianArray(&(a[0]), a.size(), rng);
}

template<typename T, class RG>
inline void fillGaussianWithEngine(ParticleArray<T>& a, RG& rng)
{
  fillGaussianArray(&(a[0]), a.size(), rng);
}

template<OffsetKind CT, class RG>
inline void fillGaussianWithEngine(MoveOffsets<CT>& a, RG& rng)
{
  fillGaussianWithEngine(a.position_keys, rng);
  if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
    fillGaussianWithEngine(a.spin_moves, rng);
}

}
#endif
