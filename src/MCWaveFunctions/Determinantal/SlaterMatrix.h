
#ifndef SIMLIB_SLATER_MATRIX_H
#define SIMLIB_SLATER_MATRIX_H

#include "CPU/BLAS.hpp"
#include "CPU/BlasThreadScope.h"
#include "CoreContainers/CoreMatrix.h"
#include "type_traits/complex_support.hpp"
#include "Threading/OmpSupport.h"
#include "CPU/VECTORIZED/algorithm.hpp"
#include "CPU/VECTORIZED/simd_default_allocator.hpp"

namespace simlib
{
template<typename T>
inline int FactorLU(int n, int m, T* restrict a, int lda, int* restrict piv)
{
  int status;
  LAPACK::lu_factor(n, m, a, lda, piv, status);
  return status;
}

template<typename T>
inline int InvertFromLU(int n, T* restrict a, int lda, int* restrict piv, T* restrict work, int& scratch_size)
{
  int status;
  LAPACK::lu_inverse(n, a, lda, piv, work, scratch_size, status);
  return status;
}

template<typename T, typename T_PREC>
inline void accumulateLogDet(const T* restrict diag, int n, const int* restrict rowSwaps, std::complex<T_PREC>& log_slater_value)
{
  log_slater_value = std::complex<T_PREC>();
  for (size_t i = 0; i < n; i++)
    log_slater_value += std::log(std::complex<T_PREC>((rowSwaps[i] == i + 1) ? diag[i] : -diag[i]));
}

template<typename T_PREC>
class SlaterMatrix
{
  using PrecReal = RealOf<T_PREC>;
  simd_vector<T_PREC> m_scratch;
  simd_vector<int> m_row_perm;
  int WorkSize;
  Table2D<T_PREC> slaterMat_prec;
  simd_vector<T_PREC> decomp_diagonal;

  inline void reset(T_PREC* inverseOut_ptr, const int lda)
  {
    m_row_perm.resize(lda);
    WorkSize = -1;
    T_PREC tmp;
    PrecReal lw;
    int status = InvertFromLU(lda, inverseOut_ptr, lda, m_row_perm.data(), &tmp, WorkSize);
    if (status != 0)
    {
      std::ostringstream msg;
      msg << "InvertFromLU failed with error " << status << std::endl;
      throw std::runtime_error(msg.str());
    }

    lw    = std::real(tmp);
    WorkSize = static_cast<int>(lw);
    m_scratch.resize(WorkSize);
    decomp_diagonal.resize(lda);
  }

  template<typename LOG_REAL>
  inline void invertWithLogDet(T_PREC* inverseOut, const int n, const int lda, std::complex<LOG_REAL>& LogDeterminant)
  {
    BlasThreadScope blas_thread_scope(nextLevelThreadCount());
    if (WorkSize < lda)
      reset(inverseOut, lda);
    int status = FactorLU(n, n, inverseOut, lda, m_row_perm.data());
    if (status != 0)
    {
      std::ostringstream msg;
      msg << "FactorLU failed with error " << status << std::endl;
      throw std::runtime_error(msg.str());
    }
    for (int i = 0; i < n; i++)
      decomp_diagonal[i] = inverseOut[i * lda + i];
    accumulateLogDet(decomp_diagonal.data(), n, m_row_perm.data(), LogDeterminant);
    status = InvertFromLU(n, inverseOut, lda, m_row_perm.data(), m_scratch.data(), WorkSize);
    if (status != 0)
    {
      std::ostringstream msg;
      msg << "InvertFromLU failed with error " << status << std::endl;
      throw std::runtime_error(msg.str());
    }
  }

  template<typename MAT_VALUE, typename LOG_REAL>
  inline void invertTransposedInto(const MAT_VALUE* matrix_in,
                                   const size_t in_cols,
                                   T_PREC* work,
                                   const int n,
                                   const int lda,
                                   std::complex<LOG_REAL>& LogDeterminant)
  {
    simd::swapped_axes(matrix_in, n, in_cols, work, n, lda);
    invertWithLogDet(work, n, lda, LogDeterminant);
  }

public:
  SlaterMatrix() : WorkSize(0) {}

  template<typename MAT_VALUE,
           typename SRC_ALLOC,
           typename DST_ALLOC,
           typename LOG_REAL,
           typename = std::enable_if_t<mc_allocator_traits<SRC_ALLOC>::host_visible>,
           typename = std::enable_if_t<mc_allocator_traits<DST_ALLOC>::host_visible>>
  inline void inverse_transposed(const Table2D<MAT_VALUE, SRC_ALLOC>& matrix_in,
                                 Table2D<MAT_VALUE, DST_ALLOC>& inverseOut,
                                 std::complex<LOG_REAL>& LogDeterminant)
  {
    const int n   = inverseOut.rows();
    const int lda = inverseOut.cols();
    if constexpr (std::is_same<T_PREC, MAT_VALUE>::value)
      invertTransposedInto(matrix_in.data(), matrix_in.cols(), inverseOut.data(), n, lda, LogDeterminant);
    else
    {
      slaterMat_prec.resize(n, lda);
      invertTransposedInto(matrix_in.data(), matrix_in.cols(), slaterMat_prec.data(), n, lda, LogDeterminant);
      inverseOut = slaterMat_prec;
    }
  }
};
}

#endif
