
#ifndef SIMLIB_GPU_LINALG_H
#define SIMLIB_GPU_LINALG_H

#include <complex>
#include <iostream>
#include <string>
#include <stdexcept>
#include "config.h"
#include <cublas_v2.h>
#define mapNativeType mapGpuType
#include "GpuNativeMapping.hpp"
#include "type_traits/const_adjust.hpp"

#define linAlgErrorCheck(ans, cause)                \
  {                                                 \
    linAlgAssert((ans), cause, __FILE__, __LINE__); \
  }

inline void linAlgAssert(cublasStatus_t code, const std::string& cause, const char* file, int line, bool abort = true)
{
  if (code != CUBLAS_STATUS_SUCCESS)
  {
    std::string linalg_error_text;
    switch (code)
    {
    case CUBLAS_STATUS_NOT_INITIALIZED:
      linalg_error_text = "CUBLAS_STATUS_NOT_INITIALIZED";
      break;
    case CUBLAS_STATUS_ALLOC_FAILED:
      linalg_error_text = "CUBLAS_STATUS_ALLOC_FAILED";
      break;
    case CUBLAS_STATUS_INVALID_VALUE:
      linalg_error_text = "CUBLAS_STATUS_INVALID_VALUE";
      break;
    case CUBLAS_STATUS_ARCH_MISMATCH:
      linalg_error_text = "CUBLAS_STATUS_ARCH_MISMATCH";
      break;
    case CUBLAS_STATUS_MAPPING_ERROR:
      linalg_error_text = "CUBLAS_STATUS_MAPPING_ERROR";
      break;
    case CUBLAS_STATUS_EXECUTION_FAILED:
      linalg_error_text = "CUBLAS_STATUS_EXECUTION_FAILED";
      break;
    case CUBLAS_STATUS_INTERNAL_ERROR:
      linalg_error_text = "CUBLAS_STATUS_INTERNAL_ERROR";
      break;
    case CUBLAS_STATUS_NOT_SUPPORTED:
      linalg_error_text = "CUBLAS_STATUS_NOT_SUPPORTED";
      break;
    case CUBLAS_STATUS_LICENSE_ERROR:
      linalg_error_text = "CUBLAS_STATUS_LICENSE_ERROR";
      break;
    default:
      linalg_error_text = "<unknown>";
    }

    std::ostringstream err;
    err << "linAlgAssert: " << linalg_error_text << ", file " << file << " , line " << line << std::endl
        << cause << std::endl;
    std::cerr << err.str();
    throw std::runtime_error(cause);
  }
}

namespace simlib
{
namespace gpuLinAlg
{

inline cublasOperation_t toBlasOp(const char trans)
{
  if (trans == 'N' || trans == 'n')
    return CUBLAS_OP_N;
  else if (trans == 'T' || trans == 't')
    return CUBLAS_OP_T;
  else if (trans == 'C' || trans == 'c')
    return CUBLAS_OP_C;
  else
    throw std::runtime_error(
        "gpuLinAlg::toBlasOp trans can only be 'N', 'T', 'C', 'n', 't', 'c'. Input value is " +
        std::string(1, trans));
}

inline cublasStatus_t mat_trans_add(cublasHandle_t& handle,
                           cublasOperation_t& transa,
                           cublasOperation_t& transb,
                           int m,
                           int n,
                           const float* alpha,
                           const float* A,
                           int lda,
                           const float* beta,
                           const float* B,
                           int ldb,
                           float* C,
                           int ldc)
{
  return cublasSgeam(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

inline cublasStatus_t mat_trans_add(cublasHandle_t& handle,
                           cublasOperation_t transa,
                           cublasOperation_t transb,
                           int m,
                           int n,
                           const double* alpha,
                           const double* A,
                           int lda,
                           const double* beta,
                           const double* B,
                           int ldb,
                           double* C,
                           int ldc)
{
  return cublasDgeam(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

inline cublasStatus_t mat_trans_add(cublasHandle_t& handle,
                           cublasOperation_t transa,
                           cublasOperation_t transb,
                           int m,
                           int n,
                           const std::complex<double>* alpha,
                           const std::complex<double>* A,
                           int lda,
                           const std::complex<double>* beta,
                           const std::complex<double>* B,
                           int ldb,
                           std::complex<double>* C,
                           int ldc)
{
  const cuDoubleComplex mult_cu = make_cuDoubleComplex(alpha->real(), alpha->imag());
  const cuDoubleComplex accum_cu  = make_cuDoubleComplex(beta->real(), beta->imag());

  return cublasZgeam(handle, transa, transb, m, n, &mult_cu, mapNativeType(A), lda, &accum_cu, mapNativeType(B), ldb,
                     mapNativeType(C), ldc);
}

inline cublasStatus_t mat_trans_add(cublasHandle_t& handle,
                           cublasOperation_t transa,
                           cublasOperation_t transb,
                           int m,
                           int n,
                           const std::complex<float>* alpha,
                           const std::complex<float>* A,
                           int lda,
                           const std::complex<float>* beta,
                           const std::complex<float>* B,
                           int ldb,
                           std::complex<float>* C,
                           int ldc)
{
  const cuComplex mult_cu = make_cuComplex(alpha->real(), alpha->imag());
  const cuComplex accum_cu  = make_cuComplex(beta->real(), beta->imag());

  return cublasCgeam(handle, transa, transb, m, n, &mult_cu, mapNativeType(A), lda, &accum_cu, mapNativeType(B), ldb,
                     mapNativeType(C), ldc);
}

inline cublasStatus_t lu_factor_batched(cublasHandle_t& handle,
                                    int n,
                                    float* A[],
                                    int lda,
                                    int* PivotIndices,
                                    int* batchInfo,
                                    int batchSize)
{
  return cublasSgetrfBatched(handle, n, A, lda, PivotIndices, batchInfo, batchSize);
}

inline cublasStatus_t lu_factor_batched(cublasHandle_t& handle,
                                    int n,
                                    double* A[],
                                    int lda,
                                    int* PivotIndices,
                                    int* batchInfo,
                                    int batchSize)
{
  return cublasDgetrfBatched(handle, n, A, lda, PivotIndices, batchInfo, batchSize);
}

inline cublasStatus_t lu_factor_batched(cublasHandle_t& handle,
                                    int n,
                                    std::complex<float>* A[],
                                    int lda,
                                    int* PivotIndices,
                                    int* batchInfo,
                                    int batchSize)
{
  return cublasCgetrfBatched(handle, n, mapGpuType(A), lda, PivotIndices, batchInfo, batchSize);
}

inline cublasStatus_t lu_factor_batched(cublasHandle_t& handle,
                                    int n,
                                    std::complex<double>* A[],
                                    int lda,
                                    int* PivotIndices,
                                    int* batchInfo,
                                    int batchSize)
{
  return cublasZgetrfBatched(handle, n, mapGpuType(A), lda, PivotIndices, batchInfo, batchSize);
}

inline cublasStatus_t lu_invert_batched(cublasHandle_t& handle,
                                    int n,
                                    float* A[],
                                    int lda,
                                    int* PivotIndices,
                                    float* C[],
                                    int ldc,
                                    int* batchInfo,
                                    int batchSize)
{
  return cublasSgetriBatched(handle, n, A, lda, PivotIndices, C, ldc, batchInfo, batchSize);
}

inline cublasStatus_t lu_invert_batched(cublasHandle_t& handle,
                                    int n,
                                    double* A[],
                                    int lda,
                                    int* PivotIndices,
                                    double* C[],
                                    int ldc,
                                    int* batchInfo,
                                    int batchSize)
{
  return cublasDgetriBatched(handle, n, A, lda, PivotIndices, C, ldc, batchInfo, batchSize);
}

inline cublasStatus_t lu_invert_batched(cublasHandle_t& handle,
                                    int n,
                                    std::complex<float>* A[],
                                    int lda,
                                    int* PivotIndices,
                                    std::complex<float>* C[],
                                    int ldc,
                                    int* batchInfo,
                                    int batchSize)
{
  return cublasCgetriBatched(handle, n, mapGpuType(A), lda, PivotIndices, mapGpuType(C), ldc, batchInfo, batchSize);
}

inline cublasStatus_t lu_invert_batched(cublasHandle_t& handle,
                                    int n,
                                    std::complex<double>* A[],
                                    int lda,
                                    int* PivotIndices,
                                    std::complex<double>* C[],
                                    int ldc,
                                    int* batchInfo,
                                    int batchSize)
{
  return cublasZgetriBatched(handle, n, mapGpuType(A), lda, PivotIndices, mapGpuType(C), ldc, batchInfo, batchSize);
}

};

}
#undef mapNativeType
#endif
