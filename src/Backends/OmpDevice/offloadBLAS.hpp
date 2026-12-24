

#ifndef SIMLIB_OFFLOAD_BLAS_H
#define SIMLIB_OFFLOAD_BLAS_H

#include <complex>

namespace simlib
{
namespace offloadBLAS
{

using offloadBLAS_status = int;
using offloadBLAS_handle = int;

template<typename T>
offloadBLAS_status mat_mat_mul(offloadBLAS_handle& handle,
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
                    const T& beta,
                    T* const C,
                    const int ldc);

template<typename T>
offloadBLAS_status mat_mul_batched(offloadBLAS_handle& handle,
                            const char transa,
                            const char transb,
                            const int M,
                            const int N,
                            const int K,
                            const T& alpha,
                            const T* const A[],
                            const int lda,
                            const T* const B[],
                            const int ldb,
                            const T& beta,
                            T* const C[],
                            const int ldc,
                            const int batch_items);

template<typename T>
offloadBLAS_status mat_vec_mul(offloadBLAS_handle& handle,
                    const char trans,
                    const int m,
                    const int n,
                    const T alpha,
                    const T* const A,
                    const int lda,
                    const T* const x,
                    const int incx,
                    const T beta,
                    T* const y,
                    const int incy);

template<typename T>
offloadBLAS_status batch_matvec(offloadBLAS_handle& handle,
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
                            const int batch_items);

template<typename T>
offloadBLAS_status ger(offloadBLAS_handle& handle,
                   const int m,
                   const int n,
                   const T alpha,
                   const T* const x,
                   const int incx,
                   const T* const y,
                   const int incy,
                   T* const A,
                   const int lda);

template<typename T>
offloadBLAS_status batch_rank1_update(offloadBLAS_handle& handle,
                           const int m,
                           const int n,
                           const T* alpha,
                           const T* const x[],
                           const int incx,
                           const T* const y[],
                           const int incy,
                           T* const A[],
                           const int lda,
                           const int batch_items);

template<typename T>
offloadBLAS_status batch_vector_copy(offloadBLAS_handle& handle,
                            const int n,
                            const T* const x[],
                            const int incx,
                            T* const y[],
                            const int incy,
                            const int batch_items);

template<typename T>
offloadBLAS_status copy_batched_segments(offloadBLAS_handle& handle,
                                   const int n,
                                   const T* const x[],
                                   const int x_start,
                                   const int incx,
                                   T* const y[],
                                   const int y_start,
                                   const int incy,
                                   const int batch_items);

template<typename T>
offloadBLAS_status copy(offloadBLAS_handle& handle, const int n, const T* const x, const int incx, T* const y, const int incy);

}

}
#endif
