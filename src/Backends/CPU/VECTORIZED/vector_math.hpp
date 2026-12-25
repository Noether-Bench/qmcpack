

#ifndef SIMLIB_VECTOR_MATH_HPP
#define SIMLIB_VECTOR_MATH_HPP

#include <cmath>

namespace simlib
{
namespace simd
{
template<typename T, typename INDEXTYPE>
inline void remainder(const T* restrict in, T* restrict out, INDEXTYPE n)
{
  for (INDEXTYPE i = 0; i < n; ++i)
    out[i] = in[i] - std::floor(in[i]);
}

template<typename T, typename INDEXTYPE>
inline void remainder(T* restrict pos_inplace, INDEXTYPE n)
{
  for (INDEXTYPE i = 0; i < n; ++i)
    pos_inplace[i] -= std::floor(pos_inplace[i]);
}

template<typename T, typename INDEXTYPE>
inline void sqrt(T* restrict pos_inplace, INDEXTYPE n)
{
  for (INDEXTYPE i = 0; i < n; ++i)
    pos_inplace[i] = std::sqrt(pos_inplace[i]);
}

template<typename T>
inline void sqrt(const T* restrict in, T* restrict out, int n)
{
  for (int i = 0; i < n; ++i)
    out[i] = std::sqrt(in[i]);
}
template<typename T>
inline void inv(const T* restrict in, T* restrict out, int n)
{
  for (int i = 0; i < n; ++i)
    out[i] = 1.0 / in[i];
}


template<typename T>
inline void add(int n, const T* restrict in, T* restrict out)
{
  for (int i = 0; i < n; ++i)
    out[i] += in[i];
}

}
}
#endif
