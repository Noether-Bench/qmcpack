
#ifndef SIMLIB_GPU_ACCELLINALG_GPU_H
#define SIMLIB_GPU_ACCELLINALG_GPU_H

#include "PortableShared/DeviceBLASHandle.hpp"
#include "CUDA/DeviceRuntime.hpp"
#include "CUDA/ExecStreamGpu.hpp"
#include "CUDA/gpuLinAlg.hpp"
#include "CUDA/cuBLAS_batch_extras.hpp"
#include "config.h"

#define mapNativeType mapGpuType

namespace simlib
{
namespace accel_ops
{
template<>
class LinAlgHandle<BackendKind::CUDA>
{
public:
  const cudaStream_t h_exec_stream;
  cublasHandle_t h_linalg;

  LinAlgHandle(ExecStream<BackendKind::CUDA>& queue) : h_exec_stream(queue.getBackendStream())
  {
    linAlgErrorCheck(cublasCreate(&h_linalg), "cublasCreate failed!");
    linAlgErrorCheck(cublasSetStream(h_linalg, h_exec_stream), "cublasSetStream failed!");
  }

  ~LinAlgHandle() { linAlgErrorCheck(cublasDestroy(h_linalg), "cublasDestroy failed!"); }
};

namespace BLAS
{
inline void mat_mat_mul(LinAlgHandle<BackendKind::CUDA>& handle,
                 const char transa,
                 const char transb,
                 int m,
                 int n,
                 int k,
                 const float& alpha,
                 const float* A,
                 int lda,
                 const float* B,
                 int ldb,
                 const float& beta,
                 float* C,
                 int ldc)
{
  linAlgErrorCheck(cublasSgemm(handle.h_linalg, gpuLinAlg::toBlasOp(transa), gpuLinAlg::toBlasOp(transb), m,
                               n, k, &alpha, A, lda, B, ldb, &beta, C, ldc),
                   "cublasSgemm failed!");
}

inline void mat_mat_mul(LinAlgHandle<BackendKind::CUDA>& handle,
                 const char transa,
                 const char transb,
                 int m,
                 int n,
                 int k,
                 const double& alpha,
                 const double* A,
                 int lda,
                 const double* B,
                 int ldb,
                 const double& beta,
                 double* C,
                 int ldc)
{
  linAlgErrorCheck(cublasDgemm(handle.h_linalg, gpuLinAlg::toBlasOp(transa), gpuLinAlg::toBlasOp(transb), m,
                               n, k, &alpha, A, lda, B, ldb, &beta, C, ldc),
                   "cublasDgemm failed!");
}

inline void mat_mat_mul(LinAlgHandle<BackendKind::CUDA>& handle,
                 const char transa,
                 const char transb,
                 int m,
                 int n,
                 int k,
                 const std::complex<float>& alpha,
                 const std::complex<float>* A,
                 int lda,
                 const std::complex<float>* B,
                 int ldb,
                 const std::complex<float>& beta,
                 std::complex<float>* C,
                 int ldc)
{
  const cuComplex mult_cu = make_cuComplex(alpha.real(), alpha.imag());
  const cuComplex accum_cu  = make_cuComplex(beta.real(), beta.imag());
  linAlgErrorCheck(cublasCgemm(handle.h_linalg, gpuLinAlg::toBlasOp(transa), gpuLinAlg::toBlasOp(transb), m,
                               n, k, &mult_cu, mapNativeType(A), lda, mapNativeType(B), ldb, &accum_cu,
                               mapNativeType(C), ldc),
                   "cublasCgemm failed!");
}

inline void mat_mat_mul(LinAlgHandle<BackendKind::CUDA>& handle,
                 const char transa,
                 const char transb,
                 int m,
                 int n,
                 int k,
                 const std::complex<double>& alpha,
                 const std::complex<double>* A,
                 int lda,
                 const std::complex<double>* B,
                 int ldb,
                 const std::complex<double>& beta,
                 std::complex<double>* C,
                 int ldc)
{
  const cuDoubleComplex mult_cu = make_cuDoubleComplex(alpha.real(), alpha.imag());
  const cuDoubleComplex accum_cu  = make_cuDoubleComplex(beta.real(), beta.imag());
  linAlgErrorCheck(cublasZgemm(handle.h_linalg, gpuLinAlg::toBlasOp(transa), gpuLinAlg::toBlasOp(transb), m,
                               n, k, &mult_cu, mapNativeType(A), lda, mapNativeType(B), ldb, &accum_cu,
                               mapNativeType(C), ldc),
                   "cublasZgemm failed!");
}

inline void mat_vec_mul(LinAlgHandle<BackendKind::CUDA>& handle,
                 const char trans,
                 const int m,
                 const int n,
                 const float& alpha,
                 const float* const A,
                 const int lda,
                 const float* const x,
                 const int incx,
                 const float& beta,
                 float* const y,
                 const int incy)
{
  linAlgErrorCheck(cublasSgemv(handle.h_linalg, gpuLinAlg::toBlasOp(trans), m, n, &alpha, A, lda, x, incx, &beta,
                               y, incy),
                   "cublasSgemv failed!");
}

inline void mat_vec_mul(LinAlgHandle<BackendKind::CUDA>& handle,
                 const char trans,
                 const int m,
                 const int n,
                 const double& alpha,
                 const double* const A,
                 const int lda,
                 const double* const x,
                 const int incx,
                 const double& beta,
                 double* const y,
                 const int incy)
{
  linAlgErrorCheck(cublasDgemv(handle.h_linalg, gpuLinAlg::toBlasOp(trans), m, n, &alpha, A, lda, x, incx, &beta,
                               y, incy),
                   "cublasDgemv failed!");
}

inline void mat_vec_mul(LinAlgHandle<BackendKind::CUDA>& handle,
                 const char trans,
                 const int m,
                 const int n,
                 const std::complex<float>& alpha,
                 const std::complex<float>* A,
                 const int lda,
                 const std::complex<float>* x,
                 const int incx,
                 const std::complex<float>& beta,
                 std::complex<float>* y,
                 const int incy)
{
  const cuComplex mult_cu = make_cuComplex(alpha.real(), alpha.imag());
  const cuComplex accum_cu  = make_cuComplex(beta.real(), beta.imag());
  linAlgErrorCheck(cublasCgemv(handle.h_linalg, gpuLinAlg::toBlasOp(trans), m, n, &mult_cu, mapNativeType(A),
                               lda, mapNativeType(x), incx, &accum_cu, mapNativeType(y), incy),
                   "cublasCgemv failed!");
}

inline void mat_vec_mul(LinAlgHandle<BackendKind::CUDA>& handle,
                 const char trans,
                 const int m,
                 const int n,
                 const std::complex<double>& alpha,
                 const std::complex<double>* A,
                 const int lda,
                 const std::complex<double>* x,
                 const int incx,
                 const std::complex<double>& beta,
                 std::complex<double>* y,
                 const int incy)
{
  const cuDoubleComplex mult_cu = make_cuDoubleComplex(alpha.real(), alpha.imag());
  const cuDoubleComplex accum_cu  = make_cuDoubleComplex(beta.real(), beta.imag());
  linAlgErrorCheck(cublasZgemv(handle.h_linalg, gpuLinAlg::toBlasOp(trans), m, n, &mult_cu, mapNativeType(A),
                               lda, mapNativeType(x), incx, &accum_cu, mapNativeType(y), incy),
                   "cublasZgemv failed!");
}

template<typename T>
inline void batch_matvec(LinAlgHandle<BackendKind::CUDA>& handle,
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
  gpuErrorCheck(cuBLAS_extras::batch_matvec(handle.h_exec_stream, trans, m, n, alpha, A, lda, x, incx, beta, y, incy,
                                          batch_items),
                 "cuBLAS_extras::batch_matvec failed!");
}

inline void ger(LinAlgHandle<BackendKind::CUDA>& handle,
                const int m,
                const int n,
                const float& alpha,
                const float* const x,
                const int incx,
                const float* const y,
                const int incy,
                float* const A,
                const int lda)
{
  linAlgErrorCheck(cublasSger(handle.h_linalg, m, n, &alpha, x, incx, y, incy, A, lda), "cublasSger failed!");
}

inline void ger(LinAlgHandle<BackendKind::CUDA>& handle,
                const int m,
                const int n,
                const double& alpha,
                const double* const x,
                const int incx,
                const double* const y,
                const int incy,
                double* const A,
                const int lda)
{
  linAlgErrorCheck(cublasDger(handle.h_linalg, m, n, &alpha, x, incx, y, incy, A, lda), "cublasDger failed!");
}

inline void ger(LinAlgHandle<BackendKind::CUDA>& handle,
                const int m,
                const int n,
                const std::complex<float>& alpha,
                const std::complex<float>* x,
                const int incx,
                const std::complex<float>* y,
                const int incy,
                std::complex<float>* A,
                const int lda)
{
  const cuComplex mult_cu = make_cuComplex(alpha.real(), alpha.imag());
  linAlgErrorCheck(cublasCgeru(handle.h_linalg, m, n, &mult_cu, mapNativeType(x), incx, mapNativeType(y), incy,
                               mapNativeType(A), lda),
                   "cublasCger failed!");
}

inline void ger(LinAlgHandle<BackendKind::CUDA>& handle,
                const int m,
                const int n,
                const std::complex<double>& alpha,
                const std::complex<double>* x,
                const int incx,
                const std::complex<double>* y,
                const int incy,
                std::complex<double>* A,
                const int lda)
{
  const cuDoubleComplex mult_cu = make_cuDoubleComplex(alpha.real(), alpha.imag());
  linAlgErrorCheck(cublasZgeru(handle.h_linalg, m, n, &mult_cu, mapNativeType(x), incx, mapNativeType(y), incy,
                               mapNativeType(A), lda),
                   "cublasZger failed!");
}

template<typename T>
inline void batch_rank1_update(LinAlgHandle<BackendKind::CUDA>& handle,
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
  gpuErrorCheck(cuBLAS_extras::batch_rank1_update(handle.h_exec_stream, m, n, alpha, x, incx, y, incy, A, lda, batch_items),
                 "cuBLAS_extras::batch_rank1_update failed!");
}

template<typename T>
inline void batch_vector_copy(LinAlgHandle<BackendKind::CUDA>& handle,
                         const int n,
                         const T* const in[],
                         const int incx,
                         T* const out[],
                         const int incy,
                         const int batch_items)
{
  gpuErrorCheck(cuBLAS_extras::batch_vector_copy(handle.h_exec_stream, n, in, incx, out, incy, batch_items),
                 "cuBLAS_extras::batch_vector_copy failed!");
}

inline void mat_mul_batched(LinAlgHandle<BackendKind::CUDA>& handle,
                         const char transa,
                         const char transb,
                         int m,
                         int n,
                         int k,
                         const float& alpha,
                         const float* const A[],
                         int lda,
                         const float* const B[],
                         int ldb,
                         const float& beta,
                         float* const C[],
                         int ldc,
                         int batchCount)
{
  linAlgErrorCheck(cublasSgemmBatched(handle.h_linalg, gpuLinAlg::toBlasOp(transa),
                                      gpuLinAlg::toBlasOp(transb), m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc,
                                      batchCount),
                   "cublasSgemmBatched failed!");
}

inline void mat_mul_batched(LinAlgHandle<BackendKind::CUDA>& handle,
                         const char transa,
                         const char transb,
                         int m,
                         int n,
                         int k,
                         const std::complex<float>& alpha,
                         const std::complex<float>* const A[],
                         int lda,
                         const std::complex<float>* const B[],
                         int ldb,
                         const std::complex<float>& beta,
                         std::complex<float>* const C[],
                         int ldc,
                         int batchCount)
{
  auto writable_A = const_cast<PointeeNonConst<decltype(A)>::type>(A);
  auto writable_B = const_cast<PointeeNonConst<decltype(B)>::type>(B);
  auto writable_C = const_cast<PointeeNonConst<decltype(C)>::type>(C);

  const cuComplex mult_cu = make_cuComplex(alpha.real(), alpha.imag());
  const cuComplex accum_cu  = make_cuComplex(beta.real(), beta.imag());

  linAlgErrorCheck(cublasCgemmBatched(handle.h_linalg, gpuLinAlg::toBlasOp(transa),
                                      gpuLinAlg::toBlasOp(transb), m, n, k, &mult_cu, mapNativeType(writable_A),
                                      lda, mapNativeType(writable_B), ldb, &accum_cu, mapNativeType(writable_C), ldc,
                                      batchCount),
                   "cublasCgemmBatched failed!");
}

inline void mat_mul_batched(LinAlgHandle<BackendKind::CUDA>& handle,
                         const char transa,
                         const char transb,
                         int m,
                         int n,
                         int k,
                         const double& alpha,
                         const double* const A[],
                         int lda,
                         const double* const B[],
                         int ldb,
                         const double& beta,
                         double* const C[],
                         int ldc,
                         int batchCount)
{
  linAlgErrorCheck(cublasDgemmBatched(handle.h_linalg, gpuLinAlg::toBlasOp(transa),
                                      gpuLinAlg::toBlasOp(transb), m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc,
                                      batchCount),
                   "cublasDgemmBatched failed!");
}

inline void mat_mul_batched(LinAlgHandle<BackendKind::CUDA>& handle,
                         const char transa,
                         const char transb,
                         int m,
                         int n,
                         int k,
                         const std::complex<double>& alpha,
                         const std::complex<double>* const A[],
                         int lda,
                         const std::complex<double>* const B[],
                         int ldb,
                         const std::complex<double>& beta,
                         std::complex<double>* const C[],
                         int ldc,
                         int batchCount)
{
  auto writable_A = const_cast<PointeeNonConst<decltype(A)>::type>(A);
  auto writable_B = const_cast<PointeeNonConst<decltype(B)>::type>(B);
  auto writable_C = const_cast<PointeeNonConst<decltype(C)>::type>(C);

  const cuDoubleComplex mult_cu = make_cuDoubleComplex(alpha.real(), alpha.imag());
  const cuDoubleComplex accum_cu  = make_cuDoubleComplex(beta.real(), beta.imag());

  linAlgErrorCheck(cublasZgemmBatched(handle.h_linalg, gpuLinAlg::toBlasOp(transa),
                                      gpuLinAlg::toBlasOp(transb), m, n, k, &mult_cu, mapNativeType(writable_A),
                                      lda, mapNativeType(writable_B), ldb, &accum_cu, mapNativeType(writable_C), ldc,
                                      batchCount),
                   "cublasZgemmBatched failed!");
}

}
}
}
#undef mapNativeType
#endif
