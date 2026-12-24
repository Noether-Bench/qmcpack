

#ifndef SIMLIB_INNER_PRODUCT_HPP
#define SIMLIB_INNER_PRODUCT_HPP

#include "CoreContainers/FixedVector.h"
#include "CoreContainers/FullTensor.h"

namespace simlib
{
namespace simd
{
template<typename T, typename RESULT_TYPE = T>
inline T dot(const T* restrict a, const T* restrict b, int n, RESULT_TYPE res = RESULT_TYPE())
{
  for (int i = 0; i < n; i++)
    res += a[i] * b[i];
  return res;
}

template<class T, unsigned D, class RESULT_TYPE = T>
inline FixedVector<T, D> dot(const T* a, const FixedVector<T, D>* b, int n, FixedVector<RESULT_TYPE, D> res = FixedVector<T, D>())
{
  for (int i = 0; i < n; i++)
    res += a[i] * b[i];
  return res;
}

template<class T, unsigned D, class RESULT_TYPE = T>
inline FullTensor<T, D> dot(const T* a, const FullTensor<T, D>* b, int n, FullTensor<RESULT_TYPE, D> res = FullTensor<RESULT_TYPE, D>())
{
  for (int i = 0; i < n; i++)
    res += a[i] * b[i];
  return res;
}

template<typename T>
inline T dot(int n, const T* restrict x, int incx, const T* restrict y, int incy)
{
  const int src_extent = incx * n;
  T res          = 0.0;
  for (int ic = 0, jc = 0; ic < src_extent; ic += incx, jc += incy)
    res += x[ic] * y[jc];
  return res;
}

}
}
#endif
