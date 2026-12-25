
#include "batched_lu.hpp"
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include "Backends/CUDA/DeviceRuntime.hpp"
#include "Backends/CUDA/gpuLinAlg.hpp"
#include "Backends/CUDA/GpuNativeMapping.hpp"

namespace simlib
{
namespace batched_lu
{

__device__ inline double pivotParitySign(const int diag_index, const int rowSwaps)
{
  return 1 - 2 * (rowSwaps != diag_index + 1);
}

template<typename T>
__device__ cuDoubleComplex signedDiagLog(const T lu_diagonal, const int diag_index, const int rowSwaps)
{
  const double pivot_sign = pivotParitySign(diag_index, rowSwaps);
  cuDoubleComplex log_determinant;
  if constexpr (std::is_same<T, cuDoubleComplex>::value)
  {
    cuDoubleComplex diag;
    diag.x            = lu_diagonal.x * pivot_sign;
    diag.y            = lu_diagonal.y * pivot_sign;
    log_determinant.x = log(sqrt(diag.x * diag.x + diag.y * diag.y));
    log_determinant.y = atan2(diag.y, diag.x);
  }
  else
  {
    const double lud  = static_cast<double>(lu_diagonal) * pivot_sign;
    log_determinant.x = log(abs(lud));
    log_determinant.y = (lud < 0) * M_PI;
  }
  return log_determinant;
}

template<int TILE_COLS, typename T>
__device__ cuDoubleComplex sumThreadDiagLogs(const int n, const int lda, const T* factor_iw, const int* pivot_idx_iw)
{
  double log_mag   = 0.0;
  double log_phase = 0.0;
  for (int diag_index = threadIdx.x; diag_index < n; diag_index += TILE_COLS)
  {
    const T lu_diagonal                   = *(factor_iw + diag_index * lda + diag_index);
    const cuDoubleComplex factor_diag_log = signedDiagLog(lu_diagonal, diag_index, *(pivot_idx_iw + diag_index));
    log_mag += factor_diag_log.x;
    log_phase += factor_diag_log.y;
  }
  return make_cuDoubleComplex(log_mag, log_phase);
}

template<int TILE_COLS>
__device__ void foldPartialLogs(double* partial_log_mag, double* partial_log_phase, const int tid)
{
  for (int reduce_stride = TILE_COLS / 2; reduce_stride > 0; reduce_stride /= 2)
  {
    __syncthreads();
    if (tid < reduce_stride)
    {
      partial_log_mag[tid] += partial_log_mag[tid + reduce_stride];
      partial_log_phase[tid] += partial_log_phase[tid + reduce_stride];
    }
  }
}

template<typename T>
struct LuFactorBatch
{
  T** factors;
  const int* row_swaps;
  int n;
  int lda;
};

template<typename T>
LuFactorBatch<T> makeLuFactorBatch(T** factors, const int* row_swaps, const int n, const int lda)
{
  return {factors, row_swaps, n, lda};
}

template<int TILE_COLS, typename T>
__global__ void logDet_kernel(const LuFactorBatch<T> lu, cuDoubleComplex* log_result)
{
  static_assert(TILE_COLS != 0 && (TILE_COLS & (TILE_COLS - 1)) == 0, "TILE_COLS is not a radial_exponent of 2");
  const int iw  = blockIdx.x;
  const int tid = threadIdx.x;

  const cuDoubleComplex thread_log = sumThreadDiagLogs<TILE_COLS>(lu.n, lu.lda, lu.factors[iw], lu.row_swaps + iw * lu.n);

  __shared__ double partial_log_mag[TILE_COLS];
  __shared__ double partial_log_phase[TILE_COLS];
  partial_log_mag[tid]   = thread_log.x;
  partial_log_phase[tid] = thread_log.y;
  foldPartialLogs<TILE_COLS>(partial_log_mag, partial_log_phase, tid);

  if (tid == 0)
    log_result[iw] = make_cuDoubleComplex(-partial_log_mag[0], -partial_log_phase[0]);
}

template<typename MAT_VALUE, typename T>
cudaError_t logDet_batched_impl(cudaStream_t& launch_stream,
                                       const int items_per_batch,
                                       MAT_VALUE** factor_mat,
                                       const int* pivot_idx,
                                       const int n,
                                       const int lda,
                                       T* log_result)
{
  if (items_per_batch == 0 || n == 0)
    return cudaSuccess;

  const int TILE_COLS = 128;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(items_per_batch);
  logDet_kernel<TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(makeLuFactorBatch(mapGpuType(factor_mat), pivot_idx, n, lda),
                                                  mapGpuType(log_result));
  return cudaPeekAtLastError();
}

template<typename T>
void logDet_batched(cudaStream_t& launch_stream,
                           const int items_per_batch,
                           const int n,
                           const int lda,
                           T** factor_mat,
                           const int* pivot_idx,
                           std::complex<double>* det_log_results)
{
  gpuErrorCheck(logDet_batched_impl(launch_stream, items_per_batch, factor_mat, pivot_idx, n, lda, det_log_results),
                 "failed to calculate log determinant values in logDet_batched_impl");
}

/// copy the status codes of a solver call back to the host and throw if any entry failed
static void check_batched_status(cudaStream_t& launch_stream,
                                 const int items_per_batch,
                                 const char* routine,
                                 int* host_status,
                                 const int* device_status)
{
  gpuErrorCheck(cudaMemcpyAsync(host_status, device_status, sizeof(int) * items_per_batch, cudaMemcpyDeviceToHost, launch_stream),
                 std::string("cudaMemcpyAsync failed copying ") + routine + " status codes from device");
  gpuErrorCheck(cudaStreamSynchronize(launch_stream), "cudaStreamSynchronize failed!");

  std::ostringstream failed_entries;
  int failed_count = 0;
  for (int iw = 0; iw < items_per_batch; ++iw)
    if (host_status[iw] != 0)
    {
      failed_entries << "device_status[" << iw << "] = " << host_status[iw] << std::endl;
      ++failed_count;
    }
  if (failed_count > 0)
    throw std::runtime_error(std::string(routine) + " failed! Non-zero device_status:\n" + failed_entries.str());
}

template<typename T>
void factorize_batched(cublasHandle_t& h_linalg,
                          cudaStream_t& launch_stream,
                          const int items_per_batch,
                          const int n,
                          const int lda,
                          T* Ms[],
                          int* pivot_idx,
                          int* host_status,
                          int* device_status)
{
  linAlgErrorCheck(gpuLinAlg::lu_factor_batched(h_linalg, n, Ms, lda, pivot_idx, device_status, items_per_batch),
                   "gpuLinAlg::lu_factor_batched failed in invertWithLogDet_batched");
  check_batched_status(launch_stream, items_per_batch, "gpuLinAlg::lu_factor_batched", host_status, device_status);
}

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
                                     std::complex<double>* det_log_results)
{
  factorize_batched(h_linalg, launch_stream, items_per_batch, n, lda, Ms, pivot_idx, host_status, device_status);
  logDet_batched(launch_stream, items_per_batch, n, lda, Ms, pivot_idx, det_log_results);
  invert_batched(h_linalg, launch_stream, items_per_batch, n, lda, Ms, Cs, pivot_idx, host_status, device_status);
}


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
                          int* device_status)
{
  linAlgErrorCheck(gpuLinAlg::lu_invert_batched(h_linalg, n, Ms, lda, pivot_idx, Cs, lda, device_status, items_per_batch),
                   "gpuLinAlg::lu_invert_batched failed in invertWithLogDet_batched");
  check_batched_status(launch_stream, items_per_batch, "gpuLinAlg::lu_invert_batched", host_status, device_status);
}

template void factorize_batched<double>(cublasHandle_t& h_linalg,
                                           cudaStream_t& launch_stream,
                                           const int items_per_batch,
                                           const int n,
                                           const int lda,
                                           double* Ms[],
                                           int* pivot_idx,
                                           int* host_status,
                                           int* device_status);

template void factorize_batched<std::complex<double>>(cublasHandle_t& h_linalg,
                                                         cudaStream_t& launch_stream,
                                                         const int items_per_batch,
                                                         const int n,
                                                         const int lda,
                                                         std::complex<double>* Ms[],
                                                         int* pivot_idx,
                                                         int* host_status,
                                                         int* device_status);

template void invert_batched<double>(cublasHandle_t& h_linalg,
                                           cudaStream_t& launch_stream,
                                           const int items_per_batch,
                                           const int n,
                                           const int lda,
                                           double* Ms[],
                                           double* Cs[],
                                           int* pivot_idx,
                                           int* host_status,
                                           int* device_status);

template void invert_batched<std::complex<double>>(cublasHandle_t& h_linalg,
                                                         cudaStream_t& launch_stream,
                                                         const int items_per_batch,
                                                         const int n,
                                                         const int lda,
                                                         std::complex<double>* Ms[],
                                                         std::complex<double>* Cs[],
                                                         int* pivot_idx,
                                                         int* host_status,
                                                         int* device_status);

template void logDet_batched<std::complex<double>>(cudaStream_t& launch_stream,
                                                          const int items_per_batch,
                                                          const int n,
                                                          const int lda,
                                                          std::complex<double>** factor_mat,
                                                          const int* pivot_idx,
                                                          std::complex<double>* det_log_results);

template void logDet_batched<double>(cudaStream_t& launch_stream,
                                            const int items_per_batch,
                                            const int n,
                                            const int lda,
                                            double** factor_mat,
                                            const int* pivot_idx,
                                            std::complex<double>* det_log_results);

template void logDet_batched<float>(cudaStream_t& launch_stream,
                                           const int items_per_batch,
                                           const int n,
                                           const int lda,
                                           float** factor_mat,
                                           const int* pivot_idx,
                                           std::complex<double>* det_log_results);

template void invertWithLogDet_batched<double>(cublasHandle_t& h_linalg,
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

template void invertWithLogDet_batched<std::complex<double>>(cublasHandle_t& h_linalg,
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
