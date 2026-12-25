

#ifndef CUDA_DECREMENTBYUNIT_H
#define CUDA_DECREMENTBYUNIT_H

#include "config.h"
#include <cuComplex.h>

template<typename T>
__host__ __device__ __inline__ T decrementByUnit(T x)
{
  return x+T(-1);
}

template<>
__host__ __device__ __inline__ cuComplex decrementByUnit<cuComplex>(cuComplex x)
{
  return make_cuComplex(cuCrealf(x)-1.0f, cuCimagf(x));
}

template<>
__host__ __device__ __inline__ cuDoubleComplex decrementByUnit<cuDoubleComplex>(cuDoubleComplex x)
{
  return make_cuDoubleComplex(cuCreal(x)-1.0, cuCimag(x));
}

#endif
