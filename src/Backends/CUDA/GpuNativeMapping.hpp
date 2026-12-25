

#ifndef SIMLIB_GPU_NATIVE_MAPPING_HPP
#define SIMLIB_GPU_NATIVE_MAPPING_HPP

#include <type_traits>
#include "type_traits/type_select.hpp"
#include "config.h"
#include <cuComplex.h>

namespace simlib
{

template<typename T>
using GpuNativeOf =
    typename std::disjunction<IfSameType<T, float, float>,
                              IfSameType<T, double, double>,
                              IfSameType<T, float*, float*>,
                              IfSameType<T, double*, double*>,
                              IfSameType<T, float**, float**>,
                              IfSameType<T, double**, double**>,
                              IfSameType<T, std::complex<double>*, cuDoubleComplex*>,
                              IfSameType<T, std::complex<float>**, cuComplex**>,
                              IfSameType<T, std::complex<double>**, cuDoubleComplex**>,
                              IfSameType<T, std::complex<float>*, cuComplex*>,
                              IfSameType<T, const std::complex<double>*, const cuDoubleComplex*>,
                              IfSameType<T, const std::complex<float>*, const cuComplex*>,
                              IfSameType<T, const std::complex<float>**, const cuComplex**>,
                              IfSameType<T, const std::complex<double>**, const cuDoubleComplex**>,
                              IfSameType<T, const std::complex<float>* const*, const cuComplex* const*>,
                              IfSameType<T, const std::complex<double>* const*, const cuDoubleComplex* const*>,
                              fallback_type<void>>::type;

inline cuComplex mapGpuType(std::complex<float>&)       = delete;
inline cuComplex mapGpuType(const std::complex<float>&) = delete;

inline cuDoubleComplex mapGpuType(std::complex<double>&)       = delete;
inline cuDoubleComplex mapGpuType(const std::complex<double>&) = delete;

template<typename T>
GpuNativeOf<T> mapGpuType(T var)
{
  return reinterpret_cast<GpuNativeOf<T>>(var);
}

}

#endif
