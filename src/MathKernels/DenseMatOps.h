

#ifndef SIMLIB_DENSE_MAT_OPS_H
#define SIMLIB_DENSE_MAT_OPS_H

#include "CoreContainers/CoreMatrix.h"
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/FullTensor.h"
#include "CPU/BLAS.hpp"
#include "CPU/VECTORIZED/algorithm.hpp"

namespace simlib
{
namespace DenseMatOps
{
template<typename T>
inline void matmul(const Table2D<T>& A, const Table2D<T>& B, Table2D<T>& C)
{
  const char transa = 'N';
  const char transb = 'N';
  const T one(1.0);
  const T zero(0.0);
  BLAS::mat_mat_mul(transa, transb, B.cols(), A.rows(), B.rows(), one, B.data(), B.cols(), A.data(), A.cols(), zero, C.data(),
             C.cols());
}

template<typename T>
inline void matmul_transA(const Table2D<T>& A, const Table2D<T>& B, Table2D<T>& C)
{
  const char transa = 't';
  const char transb = 'n';
  const T one(1.0);
  const T zero(0.0);
  BLAS::mat_mat_mul(transa, transb, B.rows(), A.rows(), B.cols(), one, B.data(), B.cols(), A.data(), A.cols(), zero, C.data(),
             C.cols());
}

template<typename T>
inline void matmul_transB(const Table2D<T>& A, const Table2D<T>& B, Table2D<T>& C)
{
  const char transa = 'n';
  const char transb = 't';
  const T one(1.0);
  const T zero(0.0);
  BLAS::mat_mat_mul(transa, transb, B.cols(), A.cols(), B.rows(), one, B.data(), B.cols(), A.data(), A.cols(), zero, C.data(),
             C.cols());
}


inline void rank1_col_update(const Table2D<double>& M, const Vector<double>& B, int iat, Table2D<double>& C)
{
  for (int i = 0; i < C.rows(); i++)
    for (int j = 0; j < C.cols(); j++)
      C(iat, i) += M(i, j) * B[j];
}

inline void rank1_row_update(const Table2D<double>& M, const Vector<double>& B, int iat, Table2D<double>& C)
{
  for (int i = 0; i < C.rows(); i++)
    for (int j = 0; j < C.cols(); j++)
      C(i, iat) += M(i, j) * B[j];
}

inline double dotVectors(const Vector<double>& A, const Vector<double>& B)
{
  double tot = 0.0;
  for (int i = 0; i < A.size(); i++)
    tot += A[i] * B[i];
  return tot;
}


template<typename T>
inline void swapped_axes(Table2D<T>& A)
{
  for (int i = 0; i < A.extent(0); i++)
    for (int j = 0; j < i; j++)
      std::swap(A(i, j), A(j, i));
}

template<typename T>
inline void swapped_axes(const Table2D<T>& A, Table2D<T>& B)
{
  simd::swapped_axes(A.data(), A.rows(), A.cols(), B.data(), B.rows(), B.cols());
}


template<typename T1, typename T2, typename T3>
inline void scale_columns(const Table2D<T1>& A, const Vector<T2>& B, Table2D<T3>& C)
{
  for (int i = 0; i < C.rows(); ++i)
    for (int j = 0; j < C.cols(); ++j)
      C(i, j) = A(i, j) * B[j];
}


template<typename T1, typename T2, typename T3>
inline void scale_columns(const Vector<T1>& A, const Table2D<T2>& B, Table2D<T3>& C)
{
  for (int i = 0; i < C.rows(); ++i)
    for (int j = 0; j < C.cols(); ++j)
      C(i, j) = A[i] * B(i, j);


}


inline void matmul(const Table2D<double>& A, const Table2D<std::complex<double>>& B, Table2D<double>& C)
{
  std::cerr << " Undefined C=AB with real A and complex B " << std::endl;
}

template<typename T>
inline void matmul(const Table2D<T>& A, const Vector<T>& x, Vector<T>& y)
{
  const char transa = 'T';
  const T one       = 1.0;
  const T zero      = 0.0;
  BLAS::mat_vec_mul(transa, A.cols(), A.rows(), one, A.data(), A.cols(), x.data(), 1, zero, y.data(), 1);
}

template<typename T>
inline void matvec(const Table2D<T>& A, const Vector<T>& x, Vector<T>& y)
{
  const char transa = 'N';
  const T one       = 1.0;
  const T zero      = 0.0;
  BLAS::mat_vec_mul(transa, A.cols(), A.rows(), one, A.data(), A.cols(), x.data(), 1, zero, y.data(), 1);
}

template<typename T, unsigned D>
inline void matmul(const Table2D<T>& A, const FixedVector<T, D>* srcVecs, FixedVector<T, D>* restrict dstvecs)
{
  const T one       = 1.0;
  const T zero      = 0.0;
  const char transa = 'N';
  const char transb = 'N';
  BLAS::mat_mat_mul(transa, transb, D, A.rows(), A.cols(), one, srcVecs->begin(), D, A.data(), A.cols(), zero, dstvecs->begin(), D);
}

template<typename T, unsigned D>
inline void matmul(const Table2D<T>& A, const FullTensor<T, D>* srcVecs, FullTensor<T, D>* restrict dstvecs)
{
  const T one       = 1.0;
  const T zero      = 0.0;
  const char transa = 'N';
  const char transb = 'N';
  BLAS::mat_mat_mul(transa, transb, D * D, A.rows(), A.cols(), one, srcVecs->begin(), D * D, A.data(), A.cols(), zero,
             dstvecs->begin(), D * D);
}

template<typename T, unsigned D>
inline void matmul(const Table2D<T>& A,
                    const Vector<FixedVector<T, D>>& x,
                    FixedVector<T, D>* restrict dstvecs)
{
  const T one(1.0);
  const T zero(0.0);
  const char transa = 'N';
  const char transb = 'N';
  BLAS::mat_mat_mul(transa, transb, D, A.rows(), x.size(), one, x.data()->begin(), D, A.data(), A.cols(), zero, dstvecs->begin(),
             D);
}


inline void matmul(const Table2D<std::complex<double>>& A,
                    const Vector<std::complex<double>>& x,
                    std::complex<double>* restrict dstvecs)
{
  const char transa = 'T';
  const std::complex<double> zunit(1.0, 0.0);
  const std::complex<double> zero(0.0, 0.0);
  BLAS::mat_vec_mul(transa, A.cols(), A.rows(), zunit, A.data(), A.cols(), x.data(), 1, zero, dstvecs, 1);
}

inline void matmul(const Table2D<std::complex<double>>& A, const Vector<double>& x, std::complex<double>* restrict dstvecs)
{
  const int n                               = A.rows();
  const int m                               = A.cols();
  const std::complex<double>* restrict srcptr = A.data();
  for (int i = 0, ij = 0; i < n; ++i)
  {
    std::complex<double> t = 0.0;
    for (int j = 0; j < m; ++j, ++ij)
      t += srcptr[ij] * x[j];
    dstvecs[i] = t;
  }
}

}

}
#endif
