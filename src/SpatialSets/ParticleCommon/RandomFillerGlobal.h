

#ifndef SIMLIB_RANDOMFILLERGLOBAL_H
#define SIMLIB_RANDOMFILLERGLOBAL_H

#include <algorithm>
#include <DefaultRng.h>
#include "RandomFiller.h"

namespace simlib
{
template<typename T, unsigned D>
inline void fillGaussianGlobal(std::vector<FixedVector<T, D>>& a)
{
  fillGaussianArray(&(a[0][0]), a.size() * D, GlobalRng);
}

template<typename T, unsigned D>
inline void fillGaussianGlobal(Table2D<FixedVector<T, D>>& a)
{
  fillGaussianArray(&(a(0, 0)[0]), a.size() * D, GlobalRng);
}

template<typename T, unsigned D>
inline void fillGaussianGlobal(ParticleArray<FixedVector<T, D>>& a)
{
  fillGaussianArray(&(a[0][0]), a.size() * D, GlobalRng);
}

template<typename T>
inline void fillGaussianGlobal(ParticleArray<T>& a)
{
  fillGaussianArray(&(a[0]), a.size(), GlobalRng);
}

template<typename T, unsigned D>
inline void fillUniformGlobal(ParticleArray<FixedVector<T, D>>& a)
{
  fillUniformArray(&(a[0][0]), a.size() * D, GlobalRng);
}

template<typename T>
inline void fillUniformGlobal(ParticleArray<T>& a)
{
  fillUniformArray(&(a[0]), a.size(), GlobalRng);
}

template<typename T>
inline void fillOnSphere(ParticleArray<FixedVector<T, 3>>& a)
{
  for (int i = 0; i < a.size(); i++)
  {
    bool failed = true;
    while (failed)
    {
      T x   = 1.0 - 2.0 * GlobalRng();
      T y   = 1.0 - 2.0 * GlobalRng();
      T z   = 1.0 - 2.0 * GlobalRng();
      T sep = std::sqrt(x * x + y * y + z * z);
      if (sep < 1)
      {
        T inv_radius  = 1.0 / sep;
        a[i][0] = x * inv_radius;
        a[i][1] = y * inv_radius;
        a[i][2] = z * inv_radius;
        failed  = false;
      }
    }
  }
}

template<typename T>
inline void fillOnSphere(ParticleArray<FixedVector<T, 2>>& a)
{
  for (int i = 0; i < a.size(); i++)
  {
    bool failed = true;
    while (failed)
    {
      T x   = 1.0 - 2.0 * GlobalRng();
      T y   = 1.0 - 2.0 * GlobalRng();
      T sep = std::sqrt(x * x + y * y);
      if (sep < 1)
      {
        T inv_radius  = 1.0 / sep;
        a[i][0] = x * inv_radius;
        a[i][1] = y * inv_radius;
        failed  = false;
      }
    }
  }
}

}


#endif
