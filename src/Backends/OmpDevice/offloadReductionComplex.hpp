

#ifndef SIMLIB_OFFLOAD_REDUCTION_H
#define SIMLIB_OFFLOAD_REDUCTION_H

#include <complex>
#include "config.h"

#if !defined(OMP_SKIP_CPLX_REDUCE) && !defined(OMP_SKIP_CUSTOM_REDUCE)
#pragma omp declare reduction(+: std::complex<float>: omp_out += omp_in)
#pragma omp declare reduction(+: std::complex<double>: omp_out += omp_in)
#endif

#endif
