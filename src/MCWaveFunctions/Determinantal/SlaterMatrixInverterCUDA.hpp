
#ifndef SIMLIB_SLATER_MATRIX_COMPUTE_CUDA_H
#define SIMLIB_SLATER_MATRIX_COMPUTE_CUDA_H

#include <type_traits>

#include "ConfigDefs.h"
#include "CoreContainers/CoreMatrix.h"
#include "HybridAliases.hpp"
#include "Backends/CUDA/gpuLinAlg.hpp"
#include "Backends/CUDA/ExecStreamGpu.hpp"
#include "Determinantal/DeviceKernels/batched_lu.hpp"
#include "type_traits/complex_support.hpp"
#include "type_traits/template_kinds.hpp"
#include "Threading/OmpSupport.h"
#include "CPU/VECTORIZED/algorithm.hpp"
#include "SlaterMatrixInverter.hpp"

namespace simlib
{
template<typename VALUE_PREC, typename SCALAR = VALUE_PREC>
class SlaterMatrixInverterCUDA
    : public SlaterMatrixInverter<VALUE_PREC, SCALAR>
{
  using HighPrecNumber = RealOf<VALUE_PREC>;
  using LogPsiValue     = std::complex<HighPrecNumber>;

  template<typename T>
  using MirroredMatrix = Table2D<T, PinnedHybridAllocator<T>>;

  template<typename T>
  using MirroredVector = Vector<T, PinnedHybridAllocator<T>>;

  MirroredVector<VALUE_PREC> slaterStack_prec_;
  MirroredVector<VALUE_PREC> inverse_stack_prec_;

  MirroredVector<VALUE_PREC> factor_diags_prec_;
  MirroredVector<int> row_perms_;
  MirroredVector<int> status_codes_;


  MirroredVector<VALUE_PREC*> slaterInverse_ptrs_;

  VALUE_PREC scalar_one{1.0};
  VALUE_PREC scalar_zero{0.0};

  cublasHandle_t cublas_handle_;

  inline void launchBatchedInversion(cudaStream_t h_exec_stream,
                                     const int nw,
                                     const int n,
                                     const int lda,
                                     MirroredVector<LogPsiValue>& log_det_vec)
  {
    row_perms_.resize(n * nw);
    status_codes_.resize(nw);
    factor_diags_prec_.resize(n * nw);
    gpuErrorCheck(cudaMemcpyAsync(slaterInverse_ptrs_.offload_pointer(), slaterInverse_ptrs_.data(),
                                   slaterInverse_ptrs_.size() * sizeof(VALUE_PREC*), cudaMemcpyHostToDevice, h_exec_stream),
                   "cudaMemcpyAsync slaterInverse_ptrs_ failed!");
    batched_lu::invertWithLogDet_batched(cublas_handle_, h_exec_stream, nw, n, lda, slaterInverse_ptrs_.offload_pointer(),
                                         slaterInverse_ptrs_.offload_pointer() + nw, factor_diags_prec_.offload_pointer(),
                                         row_perms_.offload_pointer(), status_codes_.data(), status_codes_.offload_pointer(),
                                         log_det_vec.offload_pointer());
  }

  inline void clearLogDets(cudaStream_t h_exec_stream, MirroredVector<LogPsiValue>& log_det_vec)
  {
    std::fill(log_det_vec.begin(), log_det_vec.end(), LogPsiValue{0.0, 0.0});
    gpuErrorCheck(cudaMemcpyAsync(log_det_vec.offload_pointer(), log_det_vec.data(), log_det_vec.size() * sizeof(LogPsiValue),
                                   cudaMemcpyHostToDevice, h_exec_stream),
                   "cudaMemcpyAsync failed copying DiracMatrixBatch::log_det_vec to device");
  }

  inline void fetchLogDets(cudaStream_t h_exec_stream, MirroredVector<LogPsiValue>& log_det_vec)
  {
    gpuErrorCheck(cudaMemcpyAsync(log_det_vec.data(), log_det_vec.offload_pointer(), log_det_vec.size() * sizeof(LogPsiValue),
                                   cudaMemcpyDeviceToHost, h_exec_stream),
                   "cudaMemcpyAsync log_det_vec failed!");
    gpuErrorCheck(cudaStreamSynchronize(h_exec_stream), "cudaStreamSynchronize failed!");
  }

  template<typename MAT_VALUE>
  inline void storeInverse(cudaStream_t h_exec_stream,
                           VALUE_PREC* inverse_data,
                           const int rows,
                           const int cols,
                           MirroredMatrix<MAT_VALUE>& inverted_matrix)
  {
    MirroredMatrix<VALUE_PREC> view_mat;
    view_mat.attachExternal(inverse_data, rows, cols);
    inverted_matrix.assignTopLeft(view_mat);
    gpuErrorCheck(cudaMemcpyAsync(inverted_matrix.offload_pointer(), inverted_matrix.data(), inverted_matrix.size() * sizeof(MAT_VALUE),
                                   cudaMemcpyHostToDevice, h_exec_stream),
                   "cudaMemcpyAsync of inverted_matrix to device failed!");
  }

  inline void batch_computeInvertAndLog(accel_ops::ExecStream<BackendKind::CUDA>& queue,
                                     const int n,
                                     const RefList<const MirroredMatrix<VALUE_PREC>>& src_mats,
                                     const RefList<MirroredMatrix<VALUE_PREC>>& inverse_mats,
                                     MirroredVector<LogPsiValue>& log_det_vec)
  {
    const int nw = src_mats.size();
    assert(src_mats.size() == inverse_mats.size());

    slaterInverse_ptrs_.resize(nw * 2);
    const int lda         = src_mats[0].get().cols();
    const int inv_leading_dim       = inverse_mats[0].get().cols();
    cudaStream_t h_exec_stream = queue.getBackendStream();
    slaterStack_prec_.resize(n * inv_leading_dim * nw);

    for (int iw = 0; iw < nw; ++iw)
    {
      slaterInverse_ptrs_[iw]      = slaterStack_prec_.offload_pointer() + iw * n * inv_leading_dim;
      slaterInverse_ptrs_[iw + nw] = inverse_mats[iw].get().offload_pointer();
    }

    for (int iw = 0; iw < nw; ++iw)
    {
      const auto& walker_mat = src_mats[iw].get();
      auto& inv_mat          = inverse_mats[iw].get();
      simd::stridedCopy(n, n, walker_mat.data(), lda, inv_mat.data(), inv_leading_dim);
      gpuErrorCheck(cudaMemcpyAsync(inv_mat.offload_pointer(), inv_mat.data(), inv_mat.size() * sizeof(VALUE_PREC),
                                     cudaMemcpyHostToDevice, h_exec_stream),
                     "cudaMemcpyAsync failed copying DiracMatrixBatch::slaterMat to device");
      linAlgErrorCheck(gpuLinAlg::mat_trans_add(cublas_handle_, CUBLAS_OP_T, CUBLAS_OP_N, n, n, &scalar_one,
                                    inv_mat.offload_pointer(), inv_leading_dim, &scalar_zero, walker_mat.offload_pointer(), lda,
                                    slaterInverse_ptrs_[iw], inv_leading_dim),
                       "gpuLinAlg::mat_trans_add failed.");
    }
    launchBatchedInversion(h_exec_stream, nw, n, inv_leading_dim, log_det_vec);
    for (int iw = 0; iw < nw; ++iw)
    {
      auto& inv_mat = inverse_mats[iw].get();
      gpuErrorCheck(cudaMemcpyAsync(inv_mat.data(), inv_mat.offload_pointer(), inv_mat.size() * sizeof(VALUE_PREC),
                                     cudaMemcpyDeviceToHost, h_exec_stream),
                     "cudaMemcpyAsync failed copying DiracMatrixBatch::inv_psiM to host");
    }
    fetchLogDets(h_exec_stream, log_det_vec);
  }


  inline void batch_computeInvertAndLog_stride(accel_ops::ExecStream<BackendKind::CUDA>& queue,
                                            const int n,
                                            const int lda,
                                            MirroredVector<VALUE_PREC>& slater_stack,
                                            MirroredVector<VALUE_PREC>& inverse_stack,
                                            MirroredVector<LogPsiValue>& log_det_vec)
  {
    const int nw          = log_det_vec.size();
    const int matrix_size = n * lda;
    slaterInverse_ptrs_.resize(nw * 2);
    auto* const slater_base  = slater_stack.offload_pointer();
    auto* const inverse_base = inverse_stack.offload_pointer();
    for (int iw = 0; iw < nw; ++iw)
      slaterInverse_ptrs_[iw] = slater_base + iw * matrix_size;
    for (int iw = 0; iw < nw; ++iw)
      slaterInverse_ptrs_[nw + iw] = inverse_base + iw * matrix_size;

    cudaStream_t h_exec_stream = queue.getBackendStream();
    gpuErrorCheck(cudaMemcpyAsync(slater_stack.offload_pointer(), slater_stack.data(), slater_stack.size() * sizeof(VALUE_PREC),
                                   cudaMemcpyHostToDevice, h_exec_stream),
                   "cudaMemcpyAsync failed copying DiracMatrixBatch::slaterMat_prec to device");
    launchBatchedInversion(h_exec_stream, nw, n, lda, log_det_vec);
    gpuErrorCheck(cudaMemcpyAsync(inverse_stack.data(), inverse_stack.offload_pointer(), inverse_stack.size() * sizeof(VALUE_PREC),
                                   cudaMemcpyDeviceToHost, h_exec_stream),
                   "cudaMemcpyAsync failed copying back DiracMatrixBatch::invM_fp from device");
    fetchLogDets(h_exec_stream, log_det_vec);
  }

public:
  SlaterMatrixInverterCUDA() { linAlgErrorCheck(cublasCreate(&cublas_handle_), "cublasCreate failed!"); }

  SlaterMatrixInverterCUDA(const SlaterMatrixInverterCUDA& other)
  { linAlgErrorCheck(cublasCreate(&cublas_handle_), "cublasCreate failed!"); }

  ~SlaterMatrixInverterCUDA()
      override
  { linAlgErrorCheck(cublasDestroy(cublas_handle_), "cublasDestroy failed!"); }

  template<typename MAT_VALUE>
  void inverse_transposed(accel_ops::ExecStream<BackendKind::CUDA>& queue,
                        MirroredMatrix<MAT_VALUE>& src_mat,
                        MirroredMatrix<MAT_VALUE>& inverted_matrix,
                        MirroredVector<LogPsiValue>& log_det_vec)
  {
    cudaStream_t h_exec_stream = queue.getBackendStream();
    linAlgErrorCheck(cublasSetStream(cublas_handle_, h_exec_stream), "cublasSetStream failed!");
    const int n   = src_mat.rows();
    const int lda = src_mat.cols();
    slaterStack_prec_.resize(n * lda);
    inverse_stack_prec_.resize(n * lda);
    clearLogDets(h_exec_stream, log_det_vec);
    simd::swapped_axes(src_mat.data(), n, lda, slaterStack_prec_.data(), n, lda);
    gpuErrorCheck(cudaMemcpyAsync(slaterStack_prec_.offload_pointer(), slaterStack_prec_.data(), slaterStack_prec_.size() * sizeof(VALUE_PREC),
                                   cudaMemcpyHostToDevice, h_exec_stream),
                   "cudaMemcpyAsync failed copying DiracMatrixBatch::slaterMat_prec to device");
    batch_computeInvertAndLog_stride(queue, n, lda, slaterStack_prec_, inverse_stack_prec_, log_det_vec);
    storeInverse(h_exec_stream, inverse_stack_prec_.data(), n, n, inverted_matrix);
  }

  template<typename MAT_VALUE>
  inline void batch_inverseTransposed(accel_ops::ExecStream<BackendKind::CUDA>& queue,
                                      const RefList<const MirroredMatrix<MAT_VALUE>>& src_mats,
                                      const RefList<MirroredMatrix<MAT_VALUE>>& inverse_mats,
                                      MirroredVector<LogPsiValue>& log_det_vec)
  {
    cudaStream_t h_exec_stream = queue.getBackendStream();
    linAlgErrorCheck(cublasSetStream(cublas_handle_, h_exec_stream), "cublasSetStream failed!");
    assert(log_det_vec.size() == src_mats.size());
    const int n = src_mats[0].get().rows();
    if constexpr (std::is_same<VALUE_PREC, MAT_VALUE>::value)
      batch_computeInvertAndLog(queue, n, src_mats, inverse_mats, log_det_vec);
    else
    {
      const int nw  = src_mats.size();
      const int lda = src_mats[0].get().cols();
      size_t square_size   = n * n;
      slaterStack_prec_.resize(n * lda * nw);
      inverse_stack_prec_.resize(n * lda * nw);
      clearLogDets(h_exec_stream, log_det_vec);
      for (int iw = 0; iw < nw; ++iw)
        simd::swapped_axes(src_mats[iw].get().data(), n, src_mats[iw].get().cols(), slaterStack_prec_.data() + square_size * iw, n, lda);
      batch_computeInvertAndLog_stride(queue, n, lda, slaterStack_prec_, inverse_stack_prec_, log_det_vec);
      for (int iw = 0; iw < src_mats.size(); ++iw)
        storeInverse(h_exec_stream, inverse_stack_prec_.data() + square_size * iw, n, lda, inverse_mats[iw].get());
    }
  }

  void batch_inverse_transposed(accel_ops::WorkQueueBase& queue,
                           const RefList<const MirroredMatrix<SCALAR>>& src_mats,
                           const RefList<MirroredMatrix<SCALAR>>& inverse_mats,
                           MirroredVector<LogPsiValue>& log_det_vec) override
  {
    auto& cuda_queue = dynamic_cast<accel_ops::ExecStream<BackendKind::CUDA>&>(queue);
    batch_inverseTransposed(cuda_queue, src_mats, inverse_mats, log_det_vec);
  }
};

extern template class SlaterMatrixInverterCUDA<double, float>;
extern template class SlaterMatrixInverterCUDA<double, double>;
extern template class SlaterMatrixInverterCUDA<std::complex<double>, std::complex<float>>;
extern template class SlaterMatrixInverterCUDA<std::complex<double>, std::complex<double>>;
}

#endif
