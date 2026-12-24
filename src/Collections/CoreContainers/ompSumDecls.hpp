

#ifndef SIMLIB_OMP_SUM_DECLS_H
#define SIMLIB_OMP_SUM_DECLS_H

#include <complex>
#include "config.h"
#include "FixedVector.h"

namespace simlib
{
#pragma omp declare reduction(+: FixedVector<float, CORE_DIM>: omp_out += omp_in)
#pragma omp declare reduction(+: FixedVector<double, CORE_DIM>: omp_out += omp_in)

#if !defined(OMP_SKIP_CPLX_REDUCE) && !defined(OMP_SKIP_CUSTOM_REDUCE)
#pragma omp declare reduction(+: FixedVector<std::complex<float>, CORE_DIM>: omp_out += omp_in)
#pragma omp declare reduction(+: FixedVector<std::complex<double>, CORE_DIM>: omp_out += omp_in)
#endif
}
#endif
