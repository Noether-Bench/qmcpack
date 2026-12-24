
#ifndef SIMLIB_DEVICE_BLAS_OFFLOAD_H
#define SIMLIB_DEVICE_BLAS_OFFLOAD_H

#include "PortableShared/DeviceBLASHandle.hpp"
#include "OffloadQueue.hpp"
#include "offloadBLAS.hpp"

namespace simlib
{
namespace accel_ops
{
template<>
class LinAlgHandle<BackendKind::OPENMP_OFFLOAD>
{
public:
  offloadBLAS::offloadBLAS_handle h_offload_blas;

  LinAlgHandle(ExecStream<BackendKind::OPENMP_OFFLOAD>& queue) : h_offload_blas(0) {}
};

namespace BLAS
{

template<typename T>
inline void mat_mat_mul(LinAlgHandle<BackendKind::OPENMP_OFFLOAD>& handle,
                 const char transa,
                 const char transb,
                 int m,
                 int n,
                 int k,
                 const T& alpha,
                 const T* A,
                 int lda,
                 const T* B,
                 int ldb,
                 const T& beta,
                 T* C,
                 int ldc)
{
  if (offloadBLAS::mat_mat_mul(handle.h_offload_blas, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc) != 0)
    throw std::runtime_error("offloadBLAS::mat_mat_mul failed!");
}

template<typename T>
inline void mat_mul_batched(LinAlgHandle<BackendKind::OPENMP_OFFLOAD>& handle,
                         const char transa,
                         const char transb,
                         int m,
                         int n,
                         int k,
                         const T& alpha,
                         const T* const A[],
                         int lda,
                         const T* const B[],
                         int ldb,
                         const T& beta,
                         T* const C[],
                         int ldc,
                         int batchCount)
{
  if (offloadBLAS::mat_mul_batched(handle.h_offload_blas, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                            batchCount) != 0)
    throw std::runtime_error("offloadBLAS::mat_mul_batched failed!");
}


template<typename T>
inline void mat_vec_mul(LinAlgHandle<BackendKind::OPENMP_OFFLOAD>& handle,
                         const char trans,
                         const int m,
                         const int n,
                         const T& alpha,
                         const T* const A,
                         const int lda,
                         const T* const x,
                         const int incx,
                         const T& beta,
                         T* const y,
                         const int incy)
{
  if (offloadBLAS::mat_vec_mul(handle.h_offload_blas, trans, m, n, alpha, A, lda, x, incx, beta, y, incy) != 0)
    throw std::runtime_error("offloadBLAS::batch_matvec failed!");
}

template<typename T>
inline void batch_matvec(LinAlgHandle<BackendKind::OPENMP_OFFLOAD>& handle,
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
                         const int incy,
                         const int batch_items)
{
  if (offloadBLAS::batch_matvec(handle.h_offload_blas, trans, m, n, alpha, A, lda, x, incx, beta, y, incy, batch_items) != 0)
    throw std::runtime_error("offloadBLAS::batch_matvec failed!");
}

template<typename T>
inline void ger(LinAlgHandle<BackendKind::OPENMP_OFFLOAD>& handle,
                        const int m,
                        const int n,
                        const T& alpha,
                        const T* const x,
                        const int incx,
                        const T* const y,
                        const int incy,
                        T* const A,
                        const int lda)
{
  if (offloadBLAS::ger(handle.h_offload_blas, m, n, alpha, x, incx, y, incy, A, lda) != 0)
    throw std::runtime_error("offloadBLAS::batch_rank1_update failed!");
}

template<typename T>
inline void batch_rank1_update(LinAlgHandle<BackendKind::OPENMP_OFFLOAD>& handle,
                        const int m,
                        const int n,
                        const T* alpha,
                        const T* const x[],
                        const int incx,
                        const T* const y[],
                        const int incy,
                        T* const A[],
                        const int lda,
                        const int batch_items)
{
  if (offloadBLAS::batch_rank1_update(handle.h_offload_blas, m, n, alpha, x, incx, y, incy, A, lda, batch_items) != 0)
    throw std::runtime_error("offloadBLAS::batch_rank1_update failed!");
}

template<typename T>
inline void batch_vector_copy(LinAlgHandle<BackendKind::OPENMP_OFFLOAD>& handle,
                         const int n,
                         const T* const x[],
                         const int incx,
                         T* const y[],
                         const int incy,
                         const int batch_items)
{
  if (offloadBLAS::batch_vector_copy(handle.h_offload_blas, n, x, incx, y, incy, batch_items) != 0)
    throw std::runtime_error("offloadBLAS::batch_vector_copy failed!");
}

}
}
}
#undef mapNativeType
#endif
