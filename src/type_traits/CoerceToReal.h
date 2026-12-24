

#ifndef SIMLIB_COERCE2REAL_H
#define SIMLIB_COERCE2REAL_H

#include <complex>
#include "complex_support.hpp"
#include "CoreContainers/CoreMatrix.h"
#include "CoreContainers/FullTensor.h"
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/FixedVector.h"

namespace simlib
{
template<typename T1, typename T2, RealGate<T2> = true>
inline void coerceToReal(const T1& in, T2& out)
{
  out = static_cast<T2>(in);
}

template<typename T1, typename T2, RealGate<T2> = true>
inline void coerceToReal(const std::complex<T1>& in, T2& out)
{
  out = in.real();
}

template<typename T1, typename T2, unsigned D>
inline void coerceToReal(const FixedVector<T1, D>& in, FixedVector<T2, D>& out)
{
  for (int i = 0; i < D; ++i)
    coerceToReal(in[i], out[i]);
}

template<typename T1, typename T2, unsigned D>
inline void coerceToReal(const FullTensor<T1, D>& in, FullTensor<T2, D>& out)
{
  for (int i = 0; i < D * D; ++i)
    coerceToReal(in[i], out[i]);
}

template<typename T1, typename T2>
inline void coerceToReal(const T1* restrict in, T2* restrict out, std::size_t n)
{
  for (int i = 0; i < n; ++i)
    coerceToReal(in[i], out[i]);
}

template<typename T1, typename T2>
inline void coerceToReal(const Vector<T1>& in, Vector<T2>& out)
{
  coerceToReal(in.data(), out.data(), in.size());
}

template<typename T1, typename T2>
inline void coerceToReal(const Table2D<T1>& in, Table2D<T2>& out)
{
  coerceToReal(in.data(), out.data(), in.size());
}

}
#endif
