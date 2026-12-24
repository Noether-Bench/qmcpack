#ifndef SIMLIB_SIMD_ALGORITHM_HPP
#define SIMLIB_SIMD_ALGORITHM_HPP

#include <complex>

namespace simlib
{
namespace simd
{
template<typename T1, typename T2>
inline T2 reduce_sum_n(const T1* restrict in, size_t n, T2 res)
{
#pragma omp simd reduction(+ : res)
  for (int i = 0; i < n; ++i)
    res += in[i];
  return res;
}

template<typename T1, typename T2>
inline void copy(T1* restrict target, const T2* restrict emitter, size_t n)
{
  for (size_t i = 0; i < n; ++i)
    target[i] = static_cast<T1>(emitter[i]);
}

template<typename T>
inline void copy(T* restrict target, const T* restrict emitter, size_t n)
{
  memcpy(target, emitter, sizeof(T) * n);
}

template<typename T1, typename T2>
inline void copy(T1* restrict dst_real, T1* restrict dst_imag, const std::complex<T2>* restrict emitter, size_t n)
{
  for (int i = 0; i < n; ++i)
  {
    *dst_real++ = static_cast<T1>(emitter[i].real());
    *dst_imag++ = static_cast<T1>(emitter[i].imag());
  }
}

template<typename T>
inline void reduce_phase_pairs(const int& n,
                              const std::complex<T>* restrict x,
                              const std::complex<T>* restrict y,
                              T& rN,
                              T& iN,
                              T& riN)
{
  for (int i = 0; i < n; ++i)
  {
    T tr = x[i].real() * y[i].real() - x[i].imag() * y[i].imag();
    T ti = x[i].real() * y[i].imag() + x[i].imag() * y[i].real();
    rN += tr * tr;
    iN += ti * ti;
    riN += tr * ti;
  }
}

template<typename T, typename TO>
inline void swapped_axes(const T* restrict A, size_t m, size_t lda, TO* restrict B, size_t n, size_t ldb)
{
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < m; ++j)
      B[i * ldb + j] = A[j * lda + i];
}

template<typename T, typename TO>
inline void stridedCopy(size_t m, size_t n, const T* restrict A, size_t lda, TO* restrict B, size_t ldb)
{
  for (size_t j = 0; j < m; ++j)
    for (size_t i = 0; i < n; ++i)
      B[j * ldb + i] = A[j * lda + i];
}
}
}
#endif
