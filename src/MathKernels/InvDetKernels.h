

#ifndef CORE_INVDET_KERNELS_H
#define CORE_INVDET_KERNELS_H

#include <algorithm>
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/CoreMatrix.h"
#include "CPU/BLAS.hpp"
#include "CPU/math.hpp"
#include "CPU/LinAlgThreadGuard.hpp"
#include "CPU/VECTORIZED/inner_product.hpp"
#include "MathKernels/inverse_update_kernels.h"
#include "type_traits/template_kinds.hpp"

namespace simlib
{
template<typename T>
inline void LuFactorize(int n, int m, T* restrict a, int n0, int* restrict piv)
{
  int status;
  LAPACK::lu_factor(n, m, a, n0, piv, status);
}

template<typename T>
inline void InverseFromLu(int n, T* restrict a, int n0, int* restrict piv, T* restrict work, int n1)
{
  int status;
  LAPACK::lu_inverse(n, a, n0, piv, work, n1, status);
}


template<class T>
inline T InvertInPlace(T* restrict x, int n, int m, T* restrict work, int* restrict rowSwaps)
{
  T detAccum(1.0);
  LuFactorize(n, m, x, n, rowSwaps);
  for (int i = 0, ip = 1; i < m; i++, ip++)
  {
    if (rowSwaps[i] == ip)
      detAccum *= x[i * m + i];
    else
      detAccum *= -x[i * m + i];
  }
  InverseFromLu(n, x, n, rowSwaps, work, n);
  return detAccum;
}

template<class T>
inline T LuDetValue(T* restrict x, int n, int m, int* restrict rowSwaps)
{
  T detAccum(1.0);
  LuFactorize(n, m, x, n, rowSwaps);
  for (int i = 0, ip = 1; i < m; i++, ip++)
  {
    if (rowSwaps[i] == ip)
      detAccum *= x[i * m + i];
    else
      detAccum *= -x[i * m + i];
  }
  return detAccum;
}

template<class T>
inline T InvertInPlace(T* restrict x, int n, int m)
{
  std::vector<int> rowSwaps(n);
  std::vector<T> work(n);
  return InvertInPlace(x, n, m, work.data(), rowSwaps.data());
}

template<class T, class T1>
inline void InvertAndLogDet(T* restrict x, int n, int m, T* restrict work, int* restrict rowSwaps, std::complex<T1>& log_slater_value)
{
  LuFactorize(n, m, x, n, rowSwaps);
  log_slater_value = std::complex<T1>();
  for (int i = 0; i < n; i++)
    log_slater_value += std::log(std::complex<T1>((rowSwaps[i] == i + 1) ? x[i * m + i] : -x[i * m + i]));
  InverseFromLu(n, x, n, rowSwaps, work, n);
}

template<class MatrixArg>
inline typename MatrixArg::value_type invert_square_matrix(MatrixArg& M, bool wantDet = true)
{
  LinAlgThreadGuard threadGuard;
  using value_type = typename MatrixArg::value_type;
  const int n      = M.rows();
  std::vector<int> rowSwaps(n);
  std::vector<value_type> work(n);
  LuFactorize(n, n, M.data(), n, rowSwaps.data());
  value_type refDet = 1.0;
  if (wantDet)
  {
    int sign = 1;
    for (int i = 0; i < n; ++i)
    {
      if (rowSwaps[i] != i + 1)
        sign *= -1;
      refDet *= M(i, i);
    }
    refDet *= static_cast<value_type>(sign);
  }
  InverseFromLu(n, M.data(), n, rowSwaps.data(), work.data(), n);
  return refDet;
}

template<typename InvMatrix, typename UpdateVector>
inline typename InvMatrix::value_type RowUpdateRatio(const InvMatrix& InverseMat, const UpdateVector& newVector, int changedRow)
{
  return simd::dot(InverseMat[changedRow], newVector.data(), InverseMat.cols());
}

template<typename InvMatrix, typename UpdateVector>
inline typename InvMatrix::value_type ColumnUpdateRatio(const InvMatrix& InverseMat, const UpdateVector& newVector, int changedCol)
{
  return simd::dot(InverseMat.cols(), InverseMat.data() + changedCol, InverseMat.cols(), newVector.data(), 1);
}

template<typename T, typename MEMPOOL>
inline void RankOneRowUpdate(Table2D<T, MEMPOOL>& InverseMat,
                               Vector<T, MEMPOOL>& newRow,
                               Vector<T, MEMPOOL>& scratchVec,
                               Vector<T, MEMPOOL>& scratchVecInv,
                               int changedRow,
                               T detRatio)
{
  inverse_row_update(InverseMat, newRow, changedRow, detRatio, scratchVec, scratchVecInv);
}

template<typename T, typename MEMPOOL>
inline void RankOneColumnUpdate(Table2D<T, MEMPOOL>& InverseMat,
                                  Vector<T, MEMPOOL>& newColumn,
                                  Vector<T, MEMPOOL>& scratchVec,
                                  Vector<T, MEMPOOL>& scratchVecInv,
                                  int changedCol,
                                  T detRatio)
{
  inverse_col_update(InverseMat, newColumn, changedCol, detRatio, scratchVec, scratchVecInv);
}
}
#endif
