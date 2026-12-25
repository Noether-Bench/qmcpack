

#include "matrix_update_kernels.hpp"
#include <complex>
#include <type_traits>
#include "config.h"
#include <cuComplex.h>
#include "decrementByUnit.h"
#include <thrust/complex.h>
#include "Backends/CUDA/raw_array.h"

namespace simlib
{
namespace CUDA
{
using simlib::device::raw_array;

template<typename T>
__device__ inline T opposite(const T& v)
{
  if constexpr (std::is_same_v<T, cuComplex> || std::is_same_v<T, cuDoubleComplex>)
    return T{-v.x, -v.y};
  else
    return -v;
}

template<typename T>
__device__ inline void unpackGradLapColumn(const T* __restrict__ phi_src,
                                           const size_t phi_vdl_stride,
                                           const int column_index,
                                           T* __restrict__ dphi_dst,
                                           T* __restrict__ d2phi_dst)
{
  dphi_dst[column_index * 3]     = phi_src[column_index + phi_vdl_stride * 2];
  dphi_dst[column_index * 3 + 1] = phi_src[column_index + phi_vdl_stride * 3];
  dphi_dst[column_index * 3 + 2] = phi_src[column_index + phi_vdl_stride * 4];
  d2phi_dst[column_index]        = opposite<T>(phi_src[column_index + phi_vdl_stride]);
}

template<typename T, int TILE_COLS>
__global__ void copyInverseRow_storeGradLap_kernel(const int changedRow,
                                          const int n,
                                          const T* const Ainv[],
                                          const int lda,
                                          T* const workspace_buf[],
                                          T* const row_copy[],
                                          const T* const orbital_vdl_in[],
                                          const size_t phi_vdl_stride,
                                          T* const orbital_grad_out[],
                                          T* const orbital_lap_out[])
{
  const int iw                    = blockIdx.x;
  const T* __restrict__ inverse_row_iw = Ainv[iw] + changedRow * lda;
  T* __restrict__ scratch_iw         = workspace_buf[iw];
  T* __restrict__ row_copy_iw        = row_copy[iw];
  const T* __restrict__ phi_src_iw = orbital_vdl_in[iw];
  T* __restrict__ dphi_dst_iw     = orbital_grad_out[iw];
  T* __restrict__ d2phi_dst_iw    = orbital_lap_out[iw];

  const int tid = threadIdx.x;
  if (tid == 0)
    scratch_iw[changedRow] = decrementByUnit<T>(scratch_iw[changedRow]);

  const int col_tile_count = (n + TILE_COLS - 1) / TILE_COLS;
  for (int ib = 0; ib < col_tile_count; ib++)
  {
    const int column_index = ib * TILE_COLS + threadIdx.x;
    if (column_index < n)
      row_copy_iw[column_index] = inverse_row_iw[column_index];
  }

  for (int ib = 0; ib < col_tile_count; ib++)
  {
    const int column_index = ib * TILE_COLS + threadIdx.x;
    if (column_index < n)
      unpackGradLapColumn(phi_src_iw, phi_vdl_stride, column_index, dphi_dst_iw, d2phi_dst_iw);
  }
}

template<>
cudaError_t stash_inv_row_grads_batched<float>(cudaStream_t launch_stream,
                                              const int changedRow,
                                              const int n,
                                              const float* const Ainv[],
                                              const int lda,
                                              float* const workspace_buf[],
                                              float* const row_copy[],
                                              const float* const orbital_vdl_in[],
                                              const size_t phi_vdl_stride,
                                              float* const orbital_grad_out[],
                                              float* const orbital_lap_out[],
                                              const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  copyInverseRow_storeGradLap_kernel<float, TILE_COLS><<<gridDims, blockDims, 0, launch_stream>>>(changedRow, n, Ainv, lda, workspace_buf, row_copy,
                                                                             orbital_vdl_in, phi_vdl_stride, orbital_grad_out,
                                                                             orbital_lap_out);
  return cudaPeekAtLastError();
}

template<>
cudaError_t stash_inv_row_grads_batched<double>(cudaStream_t launch_stream,
                                               const int changedRow,
                                               const int n,
                                               const double* const Ainv[],
                                               const int lda,
                                               double* const workspace_buf[],
                                               double* const row_copy[],
                                               const double* const orbital_vdl_in[],
                                               const size_t phi_vdl_stride,
                                               double* const orbital_grad_out[],
                                               double* const orbital_lap_out[],
                                               const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  copyInverseRow_storeGradLap_kernel<double, TILE_COLS><<<gridDims, blockDims, 0, launch_stream>>>(changedRow, n, Ainv, lda, workspace_buf, row_copy,
                                                                              orbital_vdl_in, phi_vdl_stride, orbital_grad_out,
                                                                              orbital_lap_out);
  return cudaPeekAtLastError();
}

template<>
cudaError_t stash_inv_row_grads_batched<std::complex<float>>(cudaStream_t launch_stream,
                                                            const int changedRow,
                                                            const int n,
                                                            const std::complex<float>* const Ainv[],
                                                            const int lda,
                                                            std::complex<float>* const workspace_buf[],
                                                            std::complex<float>* const row_copy[],
                                                            const std::complex<float>* const orbital_vdl_in[],
                                                            const size_t phi_vdl_stride,
                                                            std::complex<float>* const orbital_grad_out[],
                                                            std::complex<float>* const orbital_lap_out[],
                                                            const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  copyInverseRow_storeGradLap_kernel<cuComplex, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(changedRow, n, (const cuComplex**)Ainv, lda, (cuComplex**)workspace_buf,
                                          (cuComplex**)row_copy, (const cuComplex**)orbital_vdl_in, phi_vdl_stride,
                                          (cuComplex**)orbital_grad_out, (cuComplex**)orbital_lap_out);
  return cudaPeekAtLastError();
}

template<>
cudaError_t stash_inv_row_grads_batched<std::complex<double>>(cudaStream_t launch_stream,
                                                             const int changedRow,
                                                             const int n,
                                                             const std::complex<double>* const Ainv[],
                                                             const int lda,
                                                             std::complex<double>* const workspace_buf[],
                                                             std::complex<double>* const row_copy[],
                                                             const std::complex<double>* const orbital_vdl_in[],
                                                             const size_t phi_vdl_stride,
                                                             std::complex<double>* const orbital_grad_out[],
                                                             std::complex<double>* const orbital_lap_out[],
                                                             const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  copyInverseRow_storeGradLap_kernel<cuDoubleComplex, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(changedRow, n, (const cuDoubleComplex**)Ainv, lda, (cuDoubleComplex**)workspace_buf,
                                          (cuDoubleComplex**)row_copy, (const cuDoubleComplex**)orbital_vdl_in, phi_vdl_stride,
                                          (cuDoubleComplex**)orbital_grad_out, (cuDoubleComplex**)orbital_lap_out);
  return cudaPeekAtLastError();
}

template<int DIM>
__device__ inline int axisSlot(const int tid, const int cart_axis)
{
  return tid * DIM + cart_axis;
}

template<typename T, int TILE_COLS, int DIM = 3>
__global__ void dotGradients_kernel(const int n,
                                     const T* const inv_row_ptrs[],
                                     const T* const dpsi_row_ptrs[],
                                     T* const grads_current)
{
  const int iw                    = blockIdx.x;
  const T* __restrict__ cached_inv_row    = inv_row_ptrs[iw];
  const T* __restrict__ grad_mat_row = dpsi_row_ptrs[iw];

  constexpr int TILE_ELEMS = DIM * TILE_COLS;
  __shared__ raw_array<T, TILE_ELEMS> sum;
  const int tid            = threadIdx.x;
  const int col_tile_count = (n + TILE_COLS - 1) / TILE_COLS;
  for (int cart_axis = 0; cart_axis < DIM; cart_axis++)
  {
    sum[axisSlot<DIM>(tid, cart_axis)] = T(0);
    for (int ib = 0; ib < col_tile_count; ib++)
    {
      const int column_index = ib * TILE_COLS + tid;
      if (column_index < n)
        sum[axisSlot<DIM>(tid, cart_axis)] += cached_inv_row[column_index] * grad_mat_row[column_index * DIM + cart_axis];
    }
  }

  for (int reduce_stride = TILE_COLS / 2; reduce_stride > 0; reduce_stride /= 2)
  {
    __syncthreads();
    for (int cart_axis = 0; cart_axis < DIM; cart_axis++)
      if (tid < reduce_stride)
        sum[axisSlot<DIM>(tid, cart_axis)] += sum[axisSlot<DIM>(tid + reduce_stride, cart_axis)];
  }

  if (tid == 0)
    for (int cart_axis = 0; cart_axis < DIM; cart_axis++)
      grads_current[gridDim.x * cart_axis + iw] = sum[axisSlot<DIM>(0, cart_axis)];
}

template<>
cudaError_t row_dot_grads_batched<float>(cudaStream_t launch_stream,
                                         const int n,
                                         const float* const inv_row_ptrs[],
                                         const float* const dpsi_row_ptrs[],
                                         float* const grads_current,
                                         const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  dotGradients_kernel<float, TILE_COLS><<<gridDims, blockDims, 0, launch_stream>>>(n, inv_row_ptrs, dpsi_row_ptrs, grads_current);
  return cudaPeekAtLastError();
}

template<>
cudaError_t row_dot_grads_batched<double>(cudaStream_t launch_stream,
                                          const int n,
                                          const double* const inv_row_ptrs[],
                                          const double* const dpsi_row_ptrs[],
                                          double* const grads_current,
                                          const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  dotGradients_kernel<double, TILE_COLS><<<gridDims, blockDims, 0, launch_stream>>>(n, inv_row_ptrs, dpsi_row_ptrs, grads_current);
  return cudaPeekAtLastError();
}

template<>
cudaError_t row_dot_grads_batched<std::complex<float>>(cudaStream_t launch_stream,
                                                       const int n,
                                                       const std::complex<float>* const inv_row_ptrs[],
                                                       const std::complex<float>* const dpsi_row_ptrs[],
                                                       std::complex<float>* const grads_current,
                                                       const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  dotGradients_kernel<thrust::complex<float>, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(n, (const thrust::complex<float>**)inv_row_ptrs,
                                          (const thrust::complex<float>**)dpsi_row_ptrs, (thrust::complex<float>*)grads_current);
  return cudaPeekAtLastError();
}

template<>
cudaError_t row_dot_grads_batched<std::complex<double>>(cudaStream_t launch_stream,
                                                        const int n,
                                                        const std::complex<double>* const inv_row_ptrs[],
                                                        const std::complex<double>* const dpsi_row_ptrs[],
                                                        std::complex<double>* const grads_current,
                                                        const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  dotGradients_kernel<thrust::complex<double>, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(n, (const thrust::complex<double>**)inv_row_ptrs,
                                          (const thrust::complex<double>**)dpsi_row_ptrs,
                                          (thrust::complex<double>*)grads_current);
  return cudaPeekAtLastError();
}

template<typename T, int TILE_COLS>
__device__ void scaleNewDelayRow(int* __restrict__ pending_list_iw,
                                 T* __restrict__ delay_inverse_row_iw,
                                 const int changedRow,
                                 const int pending_count,
                                 const T inv_ratio_iw,
                                 const int tid)
{
  if (tid == 0)
  {
    pending_list_iw[pending_count]      = changedRow + 1;
    delay_inverse_row_iw[pending_count] = -inv_ratio_iw;
  }

  const int delay_col_chunks = (pending_count + TILE_COLS - 1) / TILE_COLS;
  for (int ib = 0; ib < delay_col_chunks; ib++)
  {
    const int column_index = ib * TILE_COLS + tid;
    if (column_index < pending_count)
      delay_inverse_row_iw[column_index] *= inv_ratio_iw;
  }
}

template<typename T, int TILE_COLS>
__device__ void storeOrbitalRowVGL(const T* __restrict__ phi_src_iw,
                                   const size_t phi_vdl_stride,
                                   const int orbital_total,
                                   T* __restrict__ phi_dst_iw,
                                   T* __restrict__ dphi_dst_iw,
                                   T* __restrict__ d2phi_dst_iw,
                                   const int tid)
{
  const int col_tile_count = (orbital_total + TILE_COLS - 1) / TILE_COLS;
  for (int ib = 0; ib < col_tile_count; ib++)
  {
    const int column_index = ib * TILE_COLS + tid;
    if (column_index < orbital_total)
    {
      phi_dst_iw[column_index] = phi_src_iw[column_index];
      unpackGradLapColumn(phi_src_iw, phi_vdl_stride, column_index, dphi_dst_iw, d2phi_dst_iw);
    }
  }
}

template<typename T, int TILE_COLS>
__device__ void resetDelaySlot(int* __restrict__ pending_list_iw,
                               T* __restrict__ delay_inverse_iw,
                               const int delay_inv_lda,
                               const int pending_count,
                               T* __restrict__ update_row_iw,
                               const int orbital_total,
                               const int tid)
{
  const int norb_chunks = (orbital_total + TILE_COLS - 1) / TILE_COLS;
  for (int ib = 0; ib < norb_chunks; ib++)
  {
    const int column_index = ib * TILE_COLS + tid;
    if (column_index < orbital_total)
      update_row_iw[column_index] = T(0);
  }

  const int delay_chunks = (pending_count + TILE_COLS - 1) / TILE_COLS;
  for (int ib = 0; ib < delay_chunks; ib++)
  {
    const int column_index = ib * TILE_COLS + tid;
    if (column_index < pending_count)
      delay_inverse_iw[pending_count + delay_inv_lda * column_index] = T(0);
  }

  if (tid == 0)
  {
    delay_inverse_iw[pending_count * delay_inv_lda + pending_count] = T(-1);
    pending_list_iw[pending_count]                                  = 0;
  }
}

template<typename T, int TILE_COLS>
__global__ void queue_delay_store_sigma_VDL_kernel(int* const delay_rows[],
                                                     const int changedRow,
                                                     const int pending_count,
                                                     T* const delay_inv[],
                                                     const int delay_inv_lda,
                                                     const T* const ratio_reciprocal,
                                                     const T* const orbital_vdl_in[],
                                                     const size_t phi_vdl_stride,
                                                     T* const orbital_val_out[],
                                                     T* const orbital_grad_out[],
                                                     T* const orbital_lap_out[],
                                                     const int orbital_total,
                                                     const int accepted_tally)
{
  const int tid = threadIdx.x;
  const int iw  = blockIdx.x;

  if (iw < accepted_tally)
  {
    const T inv_ratio_iw = ratio_reciprocal[iw];
    scaleNewDelayRow<T, TILE_COLS>(delay_rows[iw], delay_inv[iw] + pending_count * delay_inv_lda, changedRow, pending_count,
                                   inv_ratio_iw, tid);
    storeOrbitalRowVGL<T, TILE_COLS>(orbital_vdl_in[iw], phi_vdl_stride, orbital_total, orbital_val_out[iw],
                                     orbital_grad_out[iw], orbital_lap_out[iw], tid);
  }
  else
    resetDelaySlot<T, TILE_COLS>(delay_rows[iw], delay_inv[iw], delay_inv_lda, pending_count, orbital_val_out[iw],
                                 orbital_total, tid);
}

template<>
cudaError_t append_delay_rows_VDL_batched<float>(cudaStream_t launch_stream,
                                                         int* const delay_rows[],
                                                         const int changedRow,
                                                         const int pending_count,
                                                         float* const delay_inv[],
                                                         const int delay_inv_lda,
                                                         const float* const ratio_reciprocal,
                                                         const float* const orbital_vdl_in[],
                                                         const size_t phi_vdl_stride,
                                                         float* const orbital_val_out[],
                                                         float* const orbital_grad_out[],
                                                         float* const orbital_lap_out[],
                                                         const int orbital_total,
                                                         const int accepted_tally,
                                                         const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  queue_delay_store_sigma_VDL_kernel<float, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(delay_rows, changedRow, pending_count, delay_inv, delay_inv_lda, ratio_reciprocal, orbital_vdl_in,
                                          phi_vdl_stride, orbital_val_out, orbital_grad_out, orbital_lap_out, orbital_total, accepted_tally);
  return cudaPeekAtLastError();
}

template<>
cudaError_t append_delay_rows_VDL_batched<double>(cudaStream_t launch_stream,
                                                          int* const delay_rows[],
                                                          const int changedRow,
                                                          const int pending_count,
                                                          double* const delay_inv[],
                                                          const int delay_inv_lda,
                                                          const double* const ratio_reciprocal,
                                                          const double* const orbital_vdl_in[],
                                                          const size_t phi_vdl_stride,
                                                          double* const orbital_val_out[],
                                                          double* const orbital_grad_out[],
                                                          double* const orbital_lap_out[],
                                                          const int orbital_total,
                                                          const int accepted_tally,
                                                          const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  queue_delay_store_sigma_VDL_kernel<double, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(delay_rows, changedRow, pending_count, delay_inv, delay_inv_lda, ratio_reciprocal, orbital_vdl_in,
                                          phi_vdl_stride, orbital_val_out, orbital_grad_out, orbital_lap_out, orbital_total, accepted_tally);
  return cudaPeekAtLastError();
}

template<>
cudaError_t append_delay_rows_VDL_batched<std::complex<float>>(cudaStream_t launch_stream,
                                                                       int* const delay_rows[],
                                                                       const int changedRow,
                                                                       const int pending_count,
                                                                       std::complex<float>* const delay_inv[],
                                                                       const int delay_inv_lda,
                                                                       const std::complex<float>* const ratio_reciprocal,
                                                                       const std::complex<float>* const orbital_vdl_in[],
                                                                       const size_t phi_vdl_stride,
                                                                       std::complex<float>* const orbital_val_out[],
                                                                       std::complex<float>* const orbital_grad_out[],
                                                                       std::complex<float>* const orbital_lap_out[],
                                                                       const int orbital_total,
                                                                       const int accepted_tally,
                                                                       const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  queue_delay_store_sigma_VDL_kernel<thrust::complex<float>, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(delay_rows, changedRow, pending_count, (thrust::complex<float>**)delay_inv, delay_inv_lda,
                                          (const thrust::complex<float>*)ratio_reciprocal,
                                          (const thrust::complex<float>**)orbital_vdl_in, phi_vdl_stride,
                                          (thrust::complex<float>**)orbital_val_out, (thrust::complex<float>**)orbital_grad_out,
                                          (thrust::complex<float>**)orbital_lap_out, orbital_total, accepted_tally);
  return cudaPeekAtLastError();
}

template<>
cudaError_t append_delay_rows_VDL_batched<std::complex<double>>(cudaStream_t launch_stream,
                                                                        int* const delay_rows[],
                                                                        const int changedRow,
                                                                        const int pending_count,
                                                                        std::complex<double>* const delay_inv[],
                                                                        const int delay_inv_lda,
                                                                        const std::complex<double>* const ratio_reciprocal,
                                                                        const std::complex<double>* const orbital_vdl_in[],
                                                                        const size_t phi_vdl_stride,
                                                                        std::complex<double>* const orbital_val_out[],
                                                                        std::complex<double>* const orbital_grad_out[],
                                                                        std::complex<double>* const orbital_lap_out[],
                                                                        const int orbital_total,
                                                                        const int accepted_tally,
                                                                        const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  queue_delay_store_sigma_VDL_kernel<thrust::complex<double>, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(delay_rows, changedRow, pending_count, (thrust::complex<double>**)delay_inv,
                                          delay_inv_lda, (const thrust::complex<double>*)ratio_reciprocal,
                                          (const thrust::complex<double>**)orbital_vdl_in, phi_vdl_stride,
                                          (thrust::complex<double>**)orbital_val_out, (thrust::complex<double>**)orbital_grad_out,
                                          (thrust::complex<double>**)orbital_lap_out, orbital_total, accepted_tally);
  return cudaPeekAtLastError();
}

template<typename T, int TILE_COLS>
__global__ void decrement_delayed_kernel(const int* const delay_rows[], const int pending_count, T* const scratch_mat[], const int lda)
{
  const int iw                          = blockIdx.x;
  const int* __restrict__ pending_list_iw = delay_rows[iw];
  T* __restrict__ work_mat_iw            = scratch_mat[iw];

  for (int column_index = threadIdx.x; column_index < pending_count; column_index += TILE_COLS)
  {
    const int row_index = pending_list_iw[column_index];
    if (row_index > 0)
    {
      T& delayed_entry = (work_mat_iw + (row_index - 1) * lda)[column_index];
      delayed_entry    = decrementByUnit<T>(delayed_entry);
    }
  }
}

template<>
cudaError_t apply_delay_block_batched<float>(cudaStream_t launch_stream,
                                  const int* const delay_rows[],
                                  const int pending_count,
                                  float* const scratch_mat[],
                                  const int lda,
                                  const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 32;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  decrement_delayed_kernel<float, TILE_COLS><<<gridDims, blockDims, 0, launch_stream>>>(delay_rows, pending_count, scratch_mat, lda);
  return cudaPeekAtLastError();
}

template<>
cudaError_t apply_delay_block_batched<double>(cudaStream_t launch_stream,
                                   const int* const delay_rows[],
                                   const int pending_count,
                                   double* const scratch_mat[],
                                   const int lda,
                                   const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 32;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  decrement_delayed_kernel<double, TILE_COLS><<<gridDims, blockDims, 0, launch_stream>>>(delay_rows, pending_count, scratch_mat, lda);
  return cudaPeekAtLastError();
}

template<>
cudaError_t apply_delay_block_batched<std::complex<float>>(cudaStream_t launch_stream,
                                                const int* const delay_rows[],
                                                const int pending_count,
                                                std::complex<float>* const scratch_mat[],
                                                const int lda,
                                                const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 32;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  decrement_delayed_kernel<cuComplex, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(delay_rows, pending_count, (cuComplex**)scratch_mat, lda);
  return cudaPeekAtLastError();
}

template<>
cudaError_t apply_delay_block_batched<std::complex<double>>(cudaStream_t launch_stream,
                                                 const int* const delay_rows[],
                                                 const int pending_count,
                                                 std::complex<double>* const scratch_mat[],
                                                 const int lda,
                                                 const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 32;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  decrement_delayed_kernel<cuDoubleComplex, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(delay_rows, pending_count, (cuDoubleComplex**)scratch_mat, lda);
  return cudaPeekAtLastError();
}

__global__ void dump_delay_list_kernel(int* const delay_rows[], const int pending_count)
{
  const int tid                   = threadIdx.x;
  const int iw                    = blockIdx.x;
  int* __restrict__ pending_list_iw = delay_rows[iw];

  if (tid == 0)
    printf("check delay_rows %p %d last %d\n", pending_list_iw, pending_list_iw[pending_count],
           pending_list_iw[(pending_count - 1 < 0) ? 0 : (pending_count - 1)]);
}

cudaError_t dump_delay_list_batched(cudaStream_t launch_stream,
                                     int* const delay_rows[],
                                     const int pending_count,
                                     const int batch_items)
{
  if (batch_items == 0)
    return cudaSuccess;

  const int TILE_COLS = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items);
  dump_delay_list_kernel<<<gridDims, blockDims, 0, launch_stream>>>(delay_rows, pending_count);
  return cudaPeekAtLastError();
}

}
}
