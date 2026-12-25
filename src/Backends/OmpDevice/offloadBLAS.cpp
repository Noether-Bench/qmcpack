

#include "offloadBLAS.hpp"
#include <cstdint>
#include <stdexcept>
#include "config.h"
#if !defined(OMP_SKIP_CPLX_REDUCE)
#include "offloadReductionComplex.hpp"
#endif

using uint32_t = std::uint32_t;

namespace simlib
{
namespace offloadBLAS
{

template<bool A_TRANS, bool B_TRANS, typename T>
inline void gemm_update_entry(const size_t m,
                              const size_t n,
                              const int K,
                              const T& alpha,
                              const T* const A,
                              const int lda,
                              const T* const B,
                              const int ldb,
                              const T& beta,
                              T& c)
{
  T sum(0);
  for (size_t k = 0; k < K; k++)
    sum += A[A_TRANS ? lda * m + k : lda * k + m] * B[B_TRANS ? ldb * k + n : ldb * n + k];
  c = alpha * sum + (beta == T(0) ? T(0) : c * beta);
}

template<bool A_TRANS, bool B_TRANS, typename T>
void gemm_offload(const int M,
                  const int N,
                  const int K,
                  const T& alpha,
                  const T* const A,
                  const int lda,
                  const T* const B,
                  const int ldb,
                  const T& beta,
                  T* const C,
                  const int ldc)
{
  #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(A, B, C)
  for (size_t m = 0; m < M; m++)
    for (size_t n = 0; n < N; n++)
      gemm_update_entry<A_TRANS, B_TRANS>(m, n, K, alpha, A, lda, B, ldb, beta, C[n * ldc + m]);
}

template<typename T>
offloadBLAS_status matmul_impl(offloadBLAS_handle& handle,
                         T* const C,
                         const int ldc,
                         const char transa,
                         const char transb,
                         const int M,
                         const int N,
                         const int K,
                         const T& alpha,
                         const T* const A,
                         const int lda,
                         const T* const B,
                         const int ldb,
                         const T& beta)
{
  if (M == 0 || N == 0 || K == 0)
    return 0;

  const bool a_trans = transa == 'T';
  const bool b_trans = transb == 'T';
  if ((!a_trans && transa != 'N') || (!b_trans && transb != 'N'))
    throw std::runtime_error("Error: trans=='C' not yet implemented for offloadBLAS::mat_mat_mul.");

  if (a_trans && b_trans)
    gemm_offload<true, true>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
  else if (a_trans)
    gemm_offload<true, false>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
  else if (b_trans)
    gemm_offload<false, true>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
  else
    gemm_offload<false, false>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);

  return 0;
}

template<>
offloadBLAS_status mat_mat_mul<float>(offloadBLAS_handle& handle,
                           const char transa,
                           const char transb,
                           const int M,
                           const int N,
                           const int K,
                           const float& alpha,
                           const float* const A,
                           const int lda,
                           const float* const B,
                           const int ldb,
                           const float& beta,
                           float* const C,
                           const int ldc)
{
  return matmul_impl(handle, C, ldc, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta);
}

template<>
offloadBLAS_status mat_mat_mul<double>(offloadBLAS_handle& handle,
                            const char transa,
                            const char transb,
                            const int M,
                            const int N,
                            const int K,
                            const double& alpha,
                            const double* const A,
                            const int lda,
                            const double* const B,
                            const int ldb,
                            const double& beta,
                            double* const C,
                            const int ldc)
{
  return matmul_impl(handle, C, ldc, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta);
}

#if !defined(OMP_SKIP_CPLX_REDUCE)
template<>
offloadBLAS_status mat_mat_mul<std::complex<float>>(offloadBLAS_handle& handle,
                                         const char transa,
                                         const char transb,
                                         const int M,
                                         const int N,
                                         const int K,
                                         const std::complex<float>& alpha,
                                         const std::complex<float>* const A,
                                         const int lda,
                                         const std::complex<float>* const B,
                                         const int ldb,
                                         const std::complex<float>& beta,
                                         std::complex<float>* const C,
                                         const int ldc)
{
  return matmul_impl(handle, C, ldc, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta);
}

template<>
offloadBLAS_status mat_mat_mul<std::complex<double>>(offloadBLAS_handle& handle,
                                          const char transa,
                                          const char transb,
                                          const int M,
                                          const int N,
                                          const int K,
                                          const std::complex<double>& alpha,
                                          const std::complex<double>* const A,
                                          const int lda,
                                          const std::complex<double>* const B,
                                          const int ldb,
                                          const std::complex<double>& beta,
                                          std::complex<double>* const C,
                                          const int ldc)
{
  return matmul_impl(handle, C, ldc, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta);
}
#endif

template<bool A_TRANS, bool B_TRANS, typename T>
void gemm_batched_offload(const int M,
                          const int N,
                          const int K,
                          const T alpha,
                          const T* const Aarray[],
                          const int lda,
                          const T* const Barray[],
                          const int ldb,
                          const T beta,
                          T* const Carray[],
                          const int ldc,
                          const int batch_items)
{
  #pragma omp target teams distribute is_device_ptr(Aarray, Barray, Carray)
  for (size_t iw = 0; iw < batch_items; iw++)
  {
    auto A = Aarray[iw];
    auto B = Barray[iw];
    auto C = Carray[iw];
    #pragma omp parallel for collapse(2)
    for (size_t m = 0; m < M; m++)
      for (size_t n = 0; n < N; n++)
        gemm_update_entry<A_TRANS, B_TRANS>(m, n, K, alpha, A, lda, B, ldb, beta, C[n * ldc + m]);
  }
}

template<typename T>
offloadBLAS_status matmul_batched_impl(offloadBLAS_handle& handle,
                                 const int batch_items,
                                 const char transa,
                                 const char transb,
                                 const int M,
                                 const int N,
                                 const int K,
                                 const T alpha,
                                 const T* const Aarray[],
                                 const int lda,
                                 const T* const Barray[],
                                 const int ldb,
                                 const T beta,
                                 T* const Carray[],
                                 const int ldc)
{
  if (M == 0 || N == 0 || K == 0 || batch_items == 0)
    return 0;

  if (transa == 'T' && transb == 'N')
    gemm_batched_offload<true, false>(M, N, K, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batch_items);
  else if (transa == 'T' && transb == 'T')
    gemm_batched_offload<true, true>(M, N, K, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batch_items);
  else if (transa == 'N' && transb == 'T')
    gemm_batched_offload<false, true>(M, N, K, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batch_items);
  else if (transa == 'N' && transb == 'N')
    gemm_batched_offload<false, false>(M, N, K, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batch_items);
  else
    throw std::runtime_error("Error: trans=='C' not yet implemented for offloadBLAS::mat_mat_mul.");

  return 0;
}

template<>
offloadBLAS_status mat_mul_batched<float>(offloadBLAS_handle& handle,
                                   const char transa,
                                   const char transb,
                                   const int M,
                                   const int N,
                                   const int K,
                                   const float& alpha,
                                   const float* const A[],
                                   const int lda,
                                   const float* const B[],
                                   const int ldb,
                                   const float& beta,
                                   float* const C[],
                                   const int ldc,
                                   const int batch_items)
{
  return matmul_batched_impl(handle, batch_items, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

template<>
offloadBLAS_status mat_mul_batched<double>(offloadBLAS_handle& handle,
                                    const char transa,
                                    const char transb,
                                    const int M,
                                    const int N,
                                    const int K,
                                    const double& alpha,
                                    const double* const A[],
                                    const int lda,
                                    const double* const B[],
                                    const int ldb,
                                    const double& beta,
                                    double* const C[],
                                    const int ldc,
                                    const int batch_items)
{
  return matmul_batched_impl(handle, batch_items, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

#if !defined(OMP_SKIP_CPLX_REDUCE)
template<>
offloadBLAS_status mat_mul_batched<std::complex<float>>(offloadBLAS_handle& handle,
                                                 const char transa,
                                                 const char transb,
                                                 const int M,
                                                 const int N,
                                                 const int K,
                                                 const std::complex<float>& alpha,
                                                 const std::complex<float>* const A[],
                                                 const int lda,
                                                 const std::complex<float>* const B[],
                                                 const int ldb,
                                                 const std::complex<float>& beta,
                                                 std::complex<float>* const C[],
                                                 const int ldc,
                                                 const int batch_items)
{
  return matmul_batched_impl(handle, batch_items, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

template<>
offloadBLAS_status mat_mul_batched<std::complex<double>>(offloadBLAS_handle& handle,
                                                  const char transa,
                                                  const char transb,
                                                  const int M,
                                                  const int N,
                                                  const int K,
                                                  const std::complex<double>& alpha,
                                                  const std::complex<double>* const A[],
                                                  const int lda,
                                                  const std::complex<double>* const B[],
                                                  const int ldb,
                                                  const std::complex<double>& beta,
                                                  std::complex<double>* const C[],
                                                  const int ldc,
                                                  const int batch_items)
{
  return matmul_batched_impl(handle, batch_items, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}
#endif

template<typename T>
inline void scale_and_store(const T alpha, const T dot, const T beta, T& out)
{
  if (beta == T(0))
    out = alpha * dot;
  else
    out = alpha * dot + beta * out;
}

template<bool TRANSPOSED, typename T>
void gemv_offload(const int m,
                  const int n,
                  const T alpha,
                  const T* const A,
                  const int lda,
                  const T* const x,
                  const T beta,
                  T* const y)
{
  const int rows = TRANSPOSED ? n : m;
  const int cols = TRANSPOSED ? m : n;

  #pragma omp target teams distribute num_teams(rows) is_device_ptr(A, x, y)
  for (uint32_t i = 0; i < rows; i++)
  {
    T dot_accum(0);
    #pragma omp parallel for simd reduction(+: dot_accum)
    for (uint32_t j = 0; j < cols; j++)
      dot_accum += x[j] * A[TRANSPOSED ? i * lda + j : j * lda + i];
    scale_and_store(alpha, dot_accum, beta, y[i]);
  }
}

template<typename T>
offloadBLAS_status matvec_impl(offloadBLAS_handle& handle,
                         T* const y,
                         const int incy,
                         const char trans,
                         const int m,
                         const int n,
                         const T alpha,
                         const T* const A,
                         const int lda,
                         const T* const x,
                         const int incx,
                         const T beta)
{
  if (m == 0 || n == 0)
    return 0;

  if (trans == 'T')
  {
    if (incx != 1 || incy != 1)
      throw std::runtime_error("incx!=1 or incy!=1 are not implemented in offloadBLAS::matvec_impl trans='T'!");
    gemv_offload<true>(m, n, alpha, A, lda, x, beta, y);
  }
  else if (trans == 'N')
  {
    if (incx != 1 || incy != 1)
      throw std::runtime_error("incx !=1 or incy != 1 are not implemented in offloadBLAS::matvec_impl trans='N'!");
    gemv_offload<false>(m, n, alpha, A, lda, x, beta, y);
  }
  else
    throw std::runtime_error("Error: trans=='C' not yet implemented for offloadBLAS::matvec_impl.");
  return 0;
}

template<>
offloadBLAS_status mat_vec_mul<float>(offloadBLAS_handle& handle,
                           const char trans,
                           const int m,
                           const int n,
                           const float alpha,
                           const float* const A,
                           const int lda,
                           const float* const x,
                           const int incx,
                           const float beta,
                           float* const y,
                           const int incy)
{
  return matvec_impl(handle, y, incy, trans, m, n, alpha, A, lda, x, incx, beta);
}

template<>
offloadBLAS_status mat_vec_mul<double>(offloadBLAS_handle& handle,
                            const char trans,
                            const int m,
                            const int n,
                            const double alpha,
                            const double* const A,
                            const int lda,
                            const double* const x,
                            const int incx,
                            const double beta,
                            double* const y,
                            const int incy)
{
  return matvec_impl(handle, y, incy, trans, m, n, alpha, A, lda, x, incx, beta);
}

#if !defined(OMP_SKIP_CPLX_REDUCE)
template<>
offloadBLAS_status mat_vec_mul<std::complex<float>>(offloadBLAS_handle& handle,
                                         const char trans,
                                         const int m,
                                         const int n,
                                         const std::complex<float> alpha,
                                         const std::complex<float>* const A,
                                         const int lda,
                                         const std::complex<float>* const x,
                                         const int incx,
                                         const std::complex<float> beta,
                                         std::complex<float>* const y,
                                         const int incy)
{
  return matvec_impl(handle, y, incy, trans, m, n, alpha, A, lda, x, incx, beta);
}

template<>
offloadBLAS_status mat_vec_mul<std::complex<double>>(offloadBLAS_handle& handle,
                                          const char trans,
                                          const int m,
                                          const int n,
                                          const std::complex<double> alpha,
                                          const std::complex<double>* const A,
                                          const int lda,
                                          const std::complex<double>* const x,
                                          const int incx,
                                          const std::complex<double> beta,
                                          std::complex<double>* const y,
                                          const int incy)
{
  return matvec_impl(handle, y, incy, trans, m, n, alpha, A, lda, x, incx, beta);
}
#endif


/// One team per output entry of every walker: y = alpha * op(A) * x + beta * y,
/// with op(A) = A^T when TRANSPOSED and op(A) = A otherwise.
template<bool TRANSPOSED, typename T>
void batch_matvec_teams(const int m,
                        const int n,
                        const T* alpha,
                        const T* const A[],
                        const int lda,
                        const T* const x[],
                        const T* beta,
                        T* const y[],
                        const int incy,
                        const int batch_items)
{
  const int out_len = TRANSPOSED ? n : m;
  const int dot_len = TRANSPOSED ? m : n;

  #pragma omp target teams distribute collapse(2) num_teams(batch_items * out_len) \
      is_device_ptr(A, x, y, alpha, beta)
  for (uint32_t ib = 0; ib < batch_items; ib++)
    for (uint32_t i = 0; i < out_len; i++)
    {
      const T* const vec = x[ib];
      const T* const mat = A[ib];
      T dot_accum(0);
      #pragma omp parallel for simd reduction(+: dot_accum)
      for (uint32_t j = 0; j < dot_len; j++)
        if constexpr (TRANSPOSED)
          dot_accum += vec[j] * mat[i * lda + j];
        else
          dot_accum += vec[j] * mat[j * lda + i];

      T& out = y[ib][i * incy];
      if (beta[ib] == T(0))
        out = alpha[ib] * dot_accum;
      else
        out = alpha[ib] * dot_accum + beta[ib] * out;
    }
}

template<typename T>
offloadBLAS_status batch_matvec_impl(offloadBLAS_handle& handle,
                                 const int batch_items,
                                 const char trans,
                                 const int m,
                                 const int n,
                                 const T* alpha,
                                 const T* const A[],
                                 const int lda,
                                 const T* const x[],
                                 const int incx,
                                 const T* beta,
                                 T* const y[],
                                 const int incy)
{
  if (m == 0 || n == 0 || batch_items == 0)
    return 0;

  if (trans == 'T')
  {
    if (incx != 1)
      throw std::runtime_error("incx!=1 are not implemented in offloadBLAS::batch_matvec_impl trans='T'!");
    batch_matvec_teams<true>(m, n, alpha, A, lda, x, beta, y, incy, batch_items);
    return 0;
  }
  else if (trans == 'N')
  {
    if (incx != 1)
      throw std::runtime_error("incx!=1 are not implemented in offloadBLAS::batch_matvec_impl trans='N'!");
    batch_matvec_teams<false>(m, n, alpha, A, lda, x, beta, y, incy, batch_items);
    return 0;
  }
  else
    throw std::runtime_error("Error: trans=='C' not yet implemented for offloadBLAS::matvec_impl.");
}

template<>
offloadBLAS_status batch_matvec<float>(offloadBLAS_handle& handle,
                                   const char trans,
                                   const int m,
                                   const int n,
                                   const float* alpha,
                                   const float* const A[],
                                   const int lda,
                                   const float* const x[],
                                   const int incx,
                                   const float* beta,
                                   float* const y[],
                                   const int incy,
                                   const int batch_items)
{
  return batch_matvec_impl(handle, batch_items, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

template<>
offloadBLAS_status batch_matvec<double>(offloadBLAS_handle& handle,
                                    const char trans,
                                    const int m,
                                    const int n,
                                    const double* alpha,
                                    const double* const A[],
                                    const int lda,
                                    const double* const x[],
                                    const int incx,
                                    const double* beta,
                                    double* const y[],
                                    const int incy,
                                    const int batch_items)
{
  return batch_matvec_impl(handle, batch_items, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

#if !defined(OMP_SKIP_CPLX_REDUCE)
template<>
offloadBLAS_status batch_matvec<std::complex<float>>(offloadBLAS_handle& handle,
                                                 const char trans,
                                                 const int m,
                                                 const int n,
                                                 const std::complex<float>* alpha,
                                                 const std::complex<float>* const A[],
                                                 const int lda,
                                                 const std::complex<float>* const x[],
                                                 const int incx,
                                                 const std::complex<float>* beta,
                                                 std::complex<float>* const y[],
                                                 const int incy,
                                                 const int batch_items)
{
  return batch_matvec_impl(handle, batch_items, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

template<>
offloadBLAS_status batch_matvec<std::complex<double>>(offloadBLAS_handle& handle,
                                                  const char trans,
                                                  const int m,
                                                  const int n,
                                                  const std::complex<double>* alpha,
                                                  const std::complex<double>* const A[],
                                                  const int lda,
                                                  const std::complex<double>* const x[],
                                                  const int incx,
                                                  const std::complex<double>* beta,
                                                  std::complex<double>* const y[],
                                                  const int incy,
                                                  const int batch_items)
{
  return batch_matvec_impl(handle, batch_items, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}
#endif


template<typename T>
offloadBLAS_status rank1_update_impl(offloadBLAS_handle& handle,
                        T* const A,
                        const int lda,
                        const int m,
                        const int n,
                        const T alpha,
                        const T* const x,
                        const int incx,
                        const T* const y,
                        const int incy)
{
  if (m == 0 || n == 0)
    return 0;

  if (incx != 1 || incy != 1)
    throw std::runtime_error("incx !=1 or incy != 1 are not implemented in offloadBLAS::rank1_update_impl!");

  const uint32_t col_len = m;
  const uint32_t total   = n * col_len;
  #pragma omp target teams distribute parallel for is_device_ptr(A, x, y)
  for (uint32_t k = 0; k < total; k++)
  {
    const uint32_t col = k / col_len;
    const uint32_t row = k - col * col_len;
    A[col * lda + row] += alpha * x[row] * y[col];
  }
  return 0;
}

template<>
offloadBLAS_status ger<float>(offloadBLAS_handle& handle,
                          const int m,
                          const int n,
                          const float alpha,
                          const float* const x,
                          const int incx,
                          const float* const y,
                          const int incy,
                          float* const A,
                          const int lda)
{
  return rank1_update_impl(handle, A, lda, m, n, alpha, x, incx, y, incy);
}

template<>
offloadBLAS_status ger<double>(offloadBLAS_handle& handle,
                           const int m,
                           const int n,
                           const double alpha,
                           const double* const x,
                           const int incx,
                           const double* const y,
                           const int incy,
                           double* const A,
                           const int lda)
{
  return rank1_update_impl(handle, A, lda, m, n, alpha, x, incx, y, incy);
}

#if !defined(OMP_SKIP_CPLX_REDUCE)
template<>
offloadBLAS_status ger<std::complex<float>>(offloadBLAS_handle& handle,
                                        const int m,
                                        const int n,
                                        const std::complex<float> alpha,
                                        const std::complex<float>* const x,
                                        const int incx,
                                        const std::complex<float>* const y,
                                        const int incy,
                                        std::complex<float>* const A,
                                        const int lda)
{
  return rank1_update_impl(handle, A, lda, m, n, alpha, x, incx, y, incy);
}

template<>
offloadBLAS_status ger<std::complex<double>>(offloadBLAS_handle& handle,
                                         const int m,
                                         const int n,
                                         const std::complex<double> alpha,
                                         const std::complex<double>* const x,
                                         const int incx,
                                         const std::complex<double>* const y,
                                         const int incy,
                                         std::complex<double>* const A,
                                         const int lda)
{
  return rank1_update_impl(handle, A, lda, m, n, alpha, x, incx, y, incy);
}
#endif


template<typename T>
offloadBLAS_status batch_rank1_update_impl(offloadBLAS_handle& handle,
                                const int batch_items,
                                const int m,
                                const int n,
                                const T* alpha,
                                const T* const x[],
                                const int incx,
                                const T* const y[],
                                const int incy,
                                T* const A[],
                                const int lda)
{
  if (m == 0 || n == 0 || batch_items == 0)
    return 0;


  if (incx != 1)
    throw std::runtime_error("incx!=1 are not implemented in offloadBLAS::batch_rank1_update_impl!");

  const uint32_t rows = n;
  const uint32_t cols = m;
  #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(A, x, y, alpha)
  for (uint32_t ib = 0; ib < batch_items; ib++)
    for (uint32_t ij = 0; ij < rows * cols; ij++)
    {
      const uint32_t i = ij / cols;
      const uint32_t j = ij % cols;
      A[ib][i * lda + j] += alpha[ib] * x[ib][j] * y[ib][i * incy];
    }
  return 0;
}

template<>
offloadBLAS_status batch_rank1_update<float>(offloadBLAS_handle& handle,
                                  const int m,
                                  const int n,
                                  const float* alpha,
                                  const float* const x[],
                                  const int incx,
                                  const float* const y[],
                                  const int incy,
                                  float* const A[],
                                  const int lda,
                                  const int batch_items)
{
  return batch_rank1_update_impl(handle, batch_items, m, n, alpha, x, incx, y, incy, A, lda);
}

template<>
offloadBLAS_status batch_rank1_update<double>(offloadBLAS_handle& handle,
                                   const int m,
                                   const int n,
                                   const double* alpha,
                                   const double* const x[],
                                   const int incx,
                                   const double* const y[],
                                   const int incy,
                                   double* const A[],
                                   const int lda,
                                   const int batch_items)
{
  return batch_rank1_update_impl(handle, batch_items, m, n, alpha, x, incx, y, incy, A, lda);
}

#if !defined(OMP_SKIP_CPLX_REDUCE)
template<>
offloadBLAS_status batch_rank1_update<std::complex<float>>(offloadBLAS_handle& handle,
                                                const int m,
                                                const int n,
                                                const std::complex<float>* alpha,
                                                const std::complex<float>* const x[],
                                                const int incx,
                                                const std::complex<float>* const y[],
                                                const int incy,
                                                std::complex<float>* const A[],
                                                const int lda,
                                                const int batch_items)
{
  return batch_rank1_update_impl(handle, batch_items, m, n, alpha, x, incx, y, incy, A, lda);
}

template<>
offloadBLAS_status batch_rank1_update<std::complex<double>>(offloadBLAS_handle& handle,
                                                 const int m,
                                                 const int n,
                                                 const std::complex<double>* alpha,
                                                 const std::complex<double>* const x[],
                                                 const int incx,
                                                 const std::complex<double>* const y[],
                                                 const int incy,
                                                 std::complex<double>* const A[],
                                                 const int lda,
                                                 const int batch_items)
{
  return batch_rank1_update_impl(handle, batch_items, m, n, alpha, x, incx, y, incy, A, lda);
}
#endif


struct StridedLayout
{
  int start;
  int inc;
};

template<typename T>
offloadBLAS_status copy_batched_segments_impl(offloadBLAS_handle& handle,
                                        const int batch_items,
                                        const int n,
                                        const T* const x[],
                                        const StridedLayout src,
                                        T* const y[],
                                        const StridedLayout dst)
{
  if (n == 0 || batch_items == 0)
    return 0;

  const uint32_t len   = n;
  const uint32_t total = batch_items * len;
  #pragma omp target teams distribute parallel for is_device_ptr(x, y) firstprivate(src, dst)
  for (uint32_t k = 0; k < total; k++)
  {
    const uint32_t ib = k / len;
    const uint32_t i  = k % len;
    y[ib][dst.start + i * dst.inc] = x[ib][src.start + i * src.inc];
  }
  return 0;
}

template<typename T>
offloadBLAS_status batch_vector_copy_impl(offloadBLAS_handle& handle,
                                 const int batch_items,
                                 const int n,
                                 const T* const x[],
                                 const int incx,
                                 T* const y[],
                                 const int incy)
{
  return copy_batched_segments_impl(handle, batch_items, n, x, {0, incx}, y, {0, incy});
}

template<>
offloadBLAS_status batch_vector_copy<float>(offloadBLAS_handle& handle,
                                   const int n,
                                   const float* const x[],
                                   const int incx,
                                   float* const y[],
                                   const int incy,
                                   const int batch_items)
{
  return batch_vector_copy_impl(handle, batch_items, n, x, incx, y, incy);
}

template<>
offloadBLAS_status batch_vector_copy<double>(offloadBLAS_handle& handle,
                                    const int n,
                                    const double* const x[],
                                    const int incx,
                                    double* const y[],
                                    const int incy,
                                    const int batch_items)
{
  return batch_vector_copy_impl(handle, batch_items, n, x, incx, y, incy);
}

#if !defined(OMP_SKIP_CPLX_REDUCE)
template<>
offloadBLAS_status batch_vector_copy<std::complex<float>>(offloadBLAS_handle& handle,
                                                 const int n,
                                                 const std::complex<float>* const x[],
                                                 const int incx,
                                                 std::complex<float>* const y[],
                                                 const int incy,
                                                 const int batch_items)
{
  return batch_vector_copy_impl(handle, batch_items, n, x, incx, y, incy);
}

template<>
offloadBLAS_status batch_vector_copy<std::complex<double>>(offloadBLAS_handle& handle,
                                                  const int n,
                                                  const std::complex<double>* const x[],
                                                  const int incx,
                                                  std::complex<double>* const y[],
                                                  const int incy,
                                                  const int batch_items)
{
  return batch_vector_copy_impl(handle, batch_items, n, x, incx, y, incy);
}
#endif

template<>
offloadBLAS_status copy_batched_segments<float>(offloadBLAS_handle& handle,
                                          const int n,
                                          const float* const x[],
                                          const int x_start,
                                          const int incx,
                                          float* const y[],
                                          const int y_start,
                                          const int incy,
                                          const int batch_items)
{
  return copy_batched_segments_impl(handle, batch_items, n, x, {x_start, incx}, y, {y_start, incy});
}

template<>
offloadBLAS_status copy_batched_segments<double>(offloadBLAS_handle& handle,
                                           const int n,
                                           const double* const x[],
                                           const int x_start,
                                           const int incx,
                                           double* const y[],
                                           const int y_start,
                                           const int incy,
                                           const int batch_items)
{
  return copy_batched_segments_impl(handle, batch_items, n, x, {x_start, incx}, y, {y_start, incy});
}

#if !defined(OMP_SKIP_CPLX_REDUCE)
template<>
offloadBLAS_status copy_batched_segments<std::complex<float>>(offloadBLAS_handle& handle,
                                                        const int n,
                                                        const std::complex<float>* const x[],
                                                        const int x_start,
                                                        const int incx,
                                                        std::complex<float>* const y[],
                                                        const int y_start,
                                                        const int incy,
                                                        const int batch_items)
{
  return copy_batched_segments_impl(handle, batch_items, n, x, {x_start, incx}, y, {y_start, incy});
}

template<>
offloadBLAS_status copy_batched_segments<std::complex<double>>(offloadBLAS_handle& handle,
                                                         const int n,
                                                         const std::complex<double>* const x[],
                                                         const int x_start,
                                                         const int incx,
                                                         std::complex<double>* const y[],
                                                         const int y_start,
                                                         const int incy,
                                                         const int batch_items)
{
  return copy_batched_segments_impl(handle, batch_items, n, x, {x_start, incx}, y, {y_start, incy});
}
#endif

template<typename T>
offloadBLAS_status strided_copy_impl(offloadBLAS_handle& handle,
                         T* const y,
                         const StridedLayout dst,
                         const int n,
                         const T* const x,
                         const StridedLayout src)
{
  if (n == 0)
    return 0;
  #pragma omp target teams distribute parallel for is_device_ptr(x, y) firstprivate(src, dst)
  for (size_t i = 0; i < n; i++)
    y[dst.start + i * dst.inc] = x[src.start + i * src.inc];
  return 0;
}

template<>
offloadBLAS_status copy<float>(offloadBLAS_handle& handle,
                           const int n,
                           const float* const x,
                           const int incx,
                           float* const y,
                           const int incy)
{
  return strided_copy_impl(handle, y, {0, incy}, n, x, {0, incx});
}

template<>
offloadBLAS_status copy<double>(offloadBLAS_handle& handle,
                            const int n,
                            const double* const x,
                            const int incx,
                            double* const y,
                            const int incy)
{
  return strided_copy_impl(handle, y, {0, incy}, n, x, {0, incx});
}

template<>
offloadBLAS_status copy<std::complex<float>>(offloadBLAS_handle& handle,
                                         const int n,
                                         const std::complex<float>* const x,
                                         const int incx,
                                         std::complex<float>* const y,
                                         const int incy)
{
  return strided_copy_impl(handle, y, {0, incy}, n, x, {0, incx});
}

template<>
offloadBLAS_status copy<std::complex<double>>(offloadBLAS_handle& handle,
                                          const int n,
                                          const std::complex<double>* const x,
                                          const int incx,
                                          std::complex<double>* const y,
                                          const int incy)
{
  return strided_copy_impl(handle, y, {0, incy}, n, x, {0, incx});
}
}
}
