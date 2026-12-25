

#ifndef SIMLIB_CUBLAS_BATCH_EXTRAS_H
#define SIMLIB_CUBLAS_BATCH_EXTRAS_H

#include <complex>
#include "config.h"
#include "DeviceRuntime.hpp"

namespace simlib
{
namespace cuBLAS_extras
{
cudaError_t batch_matvec(cudaStream_t handle,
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
                         const int batch_items);

cudaError_t batch_matvec(cudaStream_t handle,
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
                         const int batch_items);

cudaError_t batch_matvec(cudaStream_t handle,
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
                         const int batch_items);

cudaError_t batch_matvec(cudaStream_t handle,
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
                         const int batch_items);

cudaError_t batch_rank1_update(cudaStream_t handle,
                        const int m,
                        const int n,
                        const float* alpha,
                        const float* const x[],
                        const int incx,
                        const float* const y[],
                        const int incy,
                        float* const A[],
                        const int lda,
                        const int batch_items);

cudaError_t batch_rank1_update(cudaStream_t handle,
                        const int m,
                        const int n,
                        const double* alpha,
                        const double* const x[],
                        const int incx,
                        const double* const y[],
                        const int incy,
                        double* const A[],
                        const int lda,
                        const int batch_items);

cudaError_t batch_rank1_update(cudaStream_t handle,
                        const int m,
                        const int n,
                        const std::complex<float>* alpha,
                        const std::complex<float>* const x[],
                        const int incx,
                        const std::complex<float>* const y[],
                        const int incy,
                        std::complex<float>* const A[],
                        const int lda,
                        const int batch_items);

cudaError_t batch_rank1_update(cudaStream_t handle,
                        const int m,
                        const int n,
                        const std::complex<double>* alpha,
                        const std::complex<double>* const x[],
                        const int incx,
                        const std::complex<double>* const y[],
                        const int incy,
                        std::complex<double>* const A[],
                        const int lda,
                        const int batch_items);

cudaError_t batch_vector_copy(cudaStream_t launch_stream,
                         const int n,
                         const float* const in[],
                         const int incx,
                         float* const out[],
                         const int incy,
                         const int batch_items);

cudaError_t batch_vector_copy(cudaStream_t launch_stream,
                         const int n,
                         const double* const in[],
                         const int incx,
                         double* const out[],
                         const int incy,
                         const int batch_items);

cudaError_t batch_vector_copy(cudaStream_t launch_stream,
                         const int n,
                         const std::complex<float>* const in[],
                         const int incx,
                         std::complex<float>* const out[],
                         const int incy,
                         const int batch_items);

cudaError_t batch_vector_copy(cudaStream_t launch_stream,
                         const int n,
                         const std::complex<double>* const in[],
                         const int incx,
                         std::complex<double>* const out[],
                         const int incy,
                         const int batch_items);

}

}
#endif
