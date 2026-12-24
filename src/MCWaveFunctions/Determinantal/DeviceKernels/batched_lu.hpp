
#ifndef SIMLIB_BATCHED_LU_HPP
#define SIMLIB_BATCHED_LU_HPP

#include <complex>
#include <type_traits>
#include "config.h"
#include <CUDA/DeviceRuntime.hpp>
#include <cublas_v2.h>
#include <cuComplex.h>

namespace simlib
{
namespace batched_lu
{
template<typename T>
void invertWithLogDet_batched(cublasHandle_t& h_linalg,
                                     cudaStream_t& launch_stream,
                                     const int items_per_batch,
                                     const int n,
                                     const int lda,
                                     T* Ms[],
                                     T* Cs[],
                                     T* factor_diags,
                                     int* pivot_idx,
                                     int* host_status,
                                     int* device_status,
                                     std::complex<double>* det_log_results);

template<typename T>
void factorize_batched(cublasHandle_t& h_linalg,
                          cudaStream_t& launch_stream,
                          const int items_per_batch,
                          const int n,
                          const int lda,
                          T* Ms[],
                          int* pivot_idx,
                          int* host_status,
                          int* device_status);

template<typename T>
void logDet_batched(cudaStream_t& launch_stream,
                           const int items_per_batch,
                           const int n,
                           const int lda,
                           T** Ms,
                           const int* pivot_idx,
                           std::complex<double>* log_result);

template<typename T>
void invert_batched(cublasHandle_t& h_linalg,
                          cudaStream_t& launch_stream,
                          const int items_per_batch,
                          const int n,
                          const int lda,
                          T* Ms[],
                          T* Cs[],
                          int* pivot_idx,
                          int* host_status,
                          int* device_status);

extern template void invertWithLogDet_batched<double>(cublasHandle_t& h_linalg,
                                                             cudaStream_t& launch_stream,
                                                             const int items_per_batch,
                                                             const int n,
                                                             const int lda,
                                                             double* Ms[],
                                                             double* Cs[],
                                                             double* factor_diags,
                                                             int* pivot_idx,
                                                             int* host_status,
                                                             int* device_status,
                                                             std::complex<double>* det_log_results);

extern template void invertWithLogDet_batched<std::complex<double>>(cublasHandle_t& h_linalg,
                                                                           cudaStream_t& launch_stream,
                                                                           const int items_per_batch,
                                                                           const int n,
                                                                           const int lda,
                                                                           std::complex<double>* Ms[],
                                                                           std::complex<double>* Cs[],
                                                                           std::complex<double>* factor_diags,
                                                                           int* pivot_idx,
                                                                           int* host_status,
                                                                           int* device_status,
                                                                           std::complex<double>* det_log_results);

}
}
#endif
