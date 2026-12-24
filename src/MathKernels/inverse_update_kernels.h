

#ifndef SIMLIB_INVERSE_UPDATE_KERNELS_H
#define SIMLIB_INVERSE_UPDATE_KERNELS_H
#include <complex>
#include <algorithm>
#include <cstring>
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/CoreMatrix.h"
namespace simlib
{
template<typename T>
struct scalar_traits
{};

template<>
struct scalar_traits<double>
{
  using value_type = double;
  inline static double zero() { return 0.0; }
  inline static double one() { return 1.0; }
  inline static double negative_unit() { return -1.0; }
};

template<>
struct scalar_traits<std::complex<double>>
{
  using value_type = std::complex<double>;
  inline static std::complex<double> zero() { return value_type(); }
  inline static std::complex<double> one() { return value_type(1.0, 0.0); }
  inline static std::complex<double> negative_unit() { return value_type(-1.0, 0.0); }
};

template<>
struct scalar_traits<float>
{
  using value_type = float;
  inline static float zero() { return 0.0f; }
  inline static float one() { return 1.0f; }
  inline static float negative_unit() { return -1.0f; }
};

template<>
struct scalar_traits<std::complex<float>>
{
  using value_type = std::complex<float>;
  inline static std::complex<float> zero() { return value_type(); }
  inline static std::complex<float> one() { return value_type(1.0f, 0.0f); }
  inline static std::complex<float> negative_unit() { return value_type(-1.0f, 0.0f); }
};

template<typename T, typename MEMPOOL>
inline void inverse_row_update(Table2D<T, MEMPOOL>& inverse_block,
                           const Vector<T, MEMPOOL>& tv,
                           int changedRow,
                           T detRatio,
                           Vector<T, MEMPOOL>& workspace_buf,
                           Vector<T, MEMPOOL>& row_copy)
{
  const int m = inverse_block.cols();
  detRatio    = T(1) / detRatio;
  BLAS::mat_vec_mul('T', m, m, detRatio, inverse_block.data(), m, tv.data(), 1, scalar_traits<T>::zero(), workspace_buf.data(), 1);
  workspace_buf[changedRow] = scalar_traits<T>::one() - detRatio;
  memcpy(row_copy.data(), inverse_block.data() + m * changedRow, m * sizeof(T));
  BLAS::ger(m, m, scalar_traits<T>::negative_unit(), row_copy.data(), 1, workspace_buf.data(), 1, inverse_block.data(), m);
}

template<typename T, typename MEMPOOL>
inline void inverse_col_update(Table2D<T, MEMPOOL>& inverse_block,
                           const Vector<T, MEMPOOL>& tv,
                           int changedCol,
                           T detRatio,
                           Vector<T, MEMPOOL>& workspace_buf,
                           Vector<T, MEMPOOL>& row_copy)
{
  const int m = inverse_block.rows();
  const T cunit(1);
  detRatio = cunit / detRatio;
  BLAS::mat_vec_mul('N', m, m, detRatio, inverse_block.data(), m, tv.data(), 1, T(), workspace_buf.data(), 1);
  workspace_buf[changedCol] = cunit - detRatio;
  BLAS::copy(m, inverse_block.data() + changedCol, m, row_copy.data(), 1);
  BLAS::ger(m, m, -1.0, workspace_buf.data(), 1, row_copy.data(), 1, inverse_block.data(), m);
}

template<typename T>
inline void rowSwapRatios(const T* restrict candidate_matrix,
                                       const T* restrict replaced_row,
                                       T* restrict ratio_values,
                                       int m,
                                       int howmany)
{
  BLAS::mat_vec_mul('T', m, howmany, unit_scalar(T()), candidate_matrix, m, replaced_row, 1, T(), ratio_values, 1);
}

template<typename T, typename IDX_ARRAY>
inline void rowSwapRatios(const T* restrict candidate_matrix,
                                       const T* restrict replaced_row,
                                       T* restrict ratio_values,
                                       int m,
                                       const IDX_ARRAY& ind)
{
  for (int i = 0; i < ind.size(); ++i)
    ratio_values[i] = BLAS::dot(replaced_row, candidate_matrix + ind[i] * m, m);
}

template<typename T>
inline void rowSwapRatios_dummy(const T* restrict candidate_matrix,
                                             const T* restrict replaced_row,
                                             T* restrict ratio_values,
                                             int m,
                                             int howmany)
{
  for (int i = 0; i < howmany; ++i)
    ratio_values[i] = BLAS::dot(replaced_row, candidate_matrix + i * m, m);
}

template<typename T>
inline T colSwapRatio(const T* restrict inverse_block, const T* restrict tc, int m, int changedCol)
{
  return BLAS::dot(m, inverse_block + changedCol, m, tc, 1);
}

template<typename MAT, typename VV>
inline typename MAT::value_type colSwapRatio(const MAT& inverse_block, const VV& tc, int changedCol)
{
  return BLAS::dot(inverse_block.cols(), inverse_block.data() + changedCol, inverse_block.cols(), tc.data(), 1);
}


template<typename MAT, typename VV, typename IV>
inline typename MAT::value_type colSwapRatio(const MAT& reference_inverse,
                                                          const VV& tcm,
                                                          VV& ratio_values,
                                                          int m,
                                                          int changedCol,
                                                          int replaced_row,
                                                          IV& ind)
{
  using value_type = typename MAT::value_type;
  value_type old_value              = reference_inverse(replaced_row, changedCol);
  value_type correction_term             = tcm[replaced_row] * old_value;
  typename MAT::value_type base_ratio = BLAS::dot(m, reference_inverse.data() + changedCol, m, tcm.data(), 1);
  for (int i = 0; i < ind.size(); ++i)
    ratio_values[i] = base_ratio - correction_term + old_value * tcm[ind[i] + m];
  return base_ratio;
}

}
#endif
