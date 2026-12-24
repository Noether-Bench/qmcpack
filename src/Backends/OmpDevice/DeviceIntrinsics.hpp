#ifndef SIMLIB_DEVICE_INTRINSICS_H
#define SIMLIB_DEVICE_INTRINSICS_H

#include <cmath>

namespace device_math
{
inline void sincos(double a, double* restrict s, double* restrict c) { ::sincos(a, s, c); }

inline void sincos(float a, float* restrict s, float* restrict c) { ::sincosf(a, s, c); }

template<typename T>
T min(T a, T b)
{ return a < b ? a : b; }
}

namespace OffloadStd
{
template<typename T>
inline void fill_n(T* x, size_t count, const T& value)
{
  #pragma omp for
  for (size_t id = 0; id < count; id++)
    x[id] = value;
}
}

#endif
