

#include "cuBLAS_batch_extras.hpp"
#include "config.h"
#include <cuComplex.h>
#include <thrust/complex.h>
#include "raw_array.h"

namespace simlib
{
namespace cuBLAS_extras
{
using simlib::device::raw_array;

/// Row-major view of a block of partial dot products, TILE_COLS lanes per row.
template<typename T, int TILE_COLS>
struct lane_tile_view
{
  T* data;

  __device__ T& operator()(const int row, const int lane) const { return data[row * TILE_COLS + lane]; }
};

/// y = alpha * dot, or y = alpha * dot + beta * y when beta is nonzero.
template<typename T>
__device__ __forceinline__ void store_scaled(T& out, const T alpha, const T beta, const T dot)
{
  if (beta == T(0))
    out = alpha * dot;
  else
    out = alpha * dot + beta * out;
}

/// Each lane accumulates its share of the dot products of the rows [first_row, first_row + row_count)
/// with the vector, striding over the columns by the tile width.
template<typename T, int TILE_ROWS, int TILE_COLS>
__device__ void accumulate_row_tile(const lane_tile_view<T, TILE_COLS> partial,
                                    const T* __restrict__ mat,
                                    const int lda,
                                    const T* __restrict__ vec,
                                    const int incx,
                                    const int m,
                                    const int first_row,
                                    const int row_count,
                                    const int lane)
{
  for (int i = 0; i < TILE_ROWS; i++)
    partial(i, lane) = T(0.0);

  const int col_tile_count = (m + TILE_COLS - 1) / TILE_COLS;
  for (int ib = 0; ib < col_tile_count; ib++)
    if (const int column_index = ib * TILE_COLS + lane; column_index < m)
    {
      const T x = vec[column_index * incx];
      for (int row_index = first_row; row_index < first_row + row_count; row_index++)
        partial(row_index - first_row, lane) += x * mat[row_index * lda + column_index];
    }
}

/// Tree reduction over the lanes of every row; lane 0 of a row ends up with the full sum.
template<typename T, int TILE_COLS>
__device__ void reduce_row_tile(const lane_tile_view<T, TILE_COLS> partial, const int row_count, const int lane)
{
  for (int reduce_stride = TILE_COLS / 2; reduce_stride > 0; reduce_stride /= 2)
  {
    __syncthreads();
    for (int subset_row = 0; subset_row < row_count; subset_row++)
      if (lane < reduce_stride)
        partial(subset_row, lane) += partial(subset_row, lane + reduce_stride);
  }
}

template<typename T, int TILE_ROWS, int TILE_COLS>
__global__ void batch_matvec_trans_kernel(const int m,
                                     const int n,
                                     const T* __restrict__ alpha,
                                     const T* const A[],
                                     const int lda,
                                     const T* const x[],
                                     const int incx,
                                     const T* __restrict__ beta,
                                     T* const y[],
                                     const int incy)
{
  static_assert(TILE_ROWS <= TILE_COLS, "Row block size must not be larger than column block size!");

  constexpr int TILE_ELEMS = TILE_ROWS * TILE_COLS;
  __shared__ raw_array<T, TILE_ELEMS> sum;

  const lane_tile_view<T, TILE_COLS> partial{sum.data()};

  const int tid = threadIdx.x;
  const int tile_row_start = blockIdx.y * TILE_ROWS;
  const int tile_row_count   = (n - tile_row_start) < TILE_ROWS ? (n - tile_row_start) : TILE_ROWS;

  accumulate_row_tile<T, TILE_ROWS, TILE_COLS>(partial, A[blockIdx.x], lda, x[blockIdx.x], incx, m, tile_row_start,
                                               tile_row_count, tid);
  reduce_row_tile<T, TILE_COLS>(partial, tile_row_count, tid);

  __syncthreads();
  T* __restrict__ batch_result_ptr = y[blockIdx.x];
  if (tid < tile_row_count)
    store_scaled(batch_result_ptr[(tile_row_start + tid) * incy], alpha[blockIdx.x], beta[blockIdx.x], partial(tid, 0));
}

template<typename T, int TILE_ROWS>
__global__ void batch_matvec_notrans_kernel(const int m,
                                     const int n,
                                     const T* __restrict__ alpha,
                                     const T* const A[],
                                     const int lda,
                                     const T* const x[],
                                     const int incx,
                                     const T* __restrict__ beta,
                                     T* const y[],
                                     const int incy)
{
  const T* __restrict__ batch_mat_ptr = A[blockIdx.x];
  const T* __restrict__ batch_vec_ptr = x[blockIdx.x];
  T* __restrict__ batch_result_ptr       = y[blockIdx.x];

  const int row = blockIdx.y * TILE_ROWS + threadIdx.x;

  if (row < m)
  {
    const T* __restrict__ row_entries = batch_mat_ptr + row;
    T sum(0);
    for (int column_index = 0; column_index < n; column_index++)
      sum += row_entries[column_index * lda] * batch_vec_ptr[column_index * incx];
    store_scaled(batch_result_ptr[row * incy], alpha[blockIdx.x], beta[blockIdx.x], sum);
  }
}

/// Number of tiles of the given width needed to cover extent elements.
inline int tiles_to_cover(const int extent, const int tile)
{
  return (extent + tile - 1) / tile;
}

template<typename T>
cudaError_t batch_matvec_impl(cudaStream_t handle,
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
  if (batch_items == 0 || m == 0 || n == 0)
    return cudaSuccess;

  if (trans == 'T')
  {
    const int TILE_ROWS          = 4;
    const int TILE_COLS          = 64;
    dim3 blockDims(TILE_COLS);
    dim3 gridDims(batch_items, tiles_to_cover(n, TILE_ROWS));
    batch_matvec_trans_kernel<T, TILE_ROWS, TILE_COLS>
        <<<gridDims, blockDims, 0, handle>>>(m, n, alpha, A, lda, x, incx, beta, y, incy);
  }
  else
  {
    const int TILE_ROWS          = 64;
    dim3 blockDims(TILE_ROWS);
    dim3 gridDims(batch_items, tiles_to_cover(m, TILE_ROWS));
    batch_matvec_notrans_kernel<T, TILE_ROWS><<<gridDims, blockDims, 0, handle>>>(m, n, alpha, A, lda, x, incx, beta, y, incy);
  }
  return cudaPeekAtLastError();
}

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
                         const int batch_items)
{
  return batch_matvec_impl(handle, batch_items, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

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
                         const int batch_items)
{
  return batch_matvec_impl(handle, batch_items, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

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
                         const int batch_items)
{
  return batch_matvec_impl(handle, batch_items, trans, m, n, (const thrust::complex<float>*)alpha, (const thrust::complex<float>**)A,
                           lda, (const thrust::complex<float>**)x, incx, (const thrust::complex<float>*)beta,
                           (thrust::complex<float>**)y, incy);
}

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
                         const int batch_items)
{
  return batch_matvec_impl(handle, batch_items, trans, m, n, (const thrust::complex<double>*)alpha,
                           (const thrust::complex<double>**)A, lda, (const thrust::complex<double>**)x, incx,
                           (const thrust::complex<double>*)beta, (thrust::complex<double>**)y, incy);
}


template<typename T, int TILE_ROWS, int TILE_COLS>
__global__ void batch_rank1_update_kernel(const int m,
                                   const int n,
                                   const T* __restrict__ alpha,
                                   const T* const x[],
                                   const int incx,
                                   const T* const y[],
                                   const int incy,
                                   T* const A[],
                                   const int lda)
{
  const int iw               = blockIdx.x;
  const T* __restrict__ batch_vec_ptr = x[iw];
  const T* __restrict__ batch_result_ptr = y[iw];
  T* __restrict__ batch_mat_ptr       = A[iw];

  const int tile_row_start = blockIdx.y * TILE_ROWS;
  const int tile_row_stop   = (tile_row_start + TILE_ROWS) < n ? (tile_row_start + TILE_ROWS) : n;
  const int tid       = threadIdx.x;
  const int column_index    = blockIdx.z * TILE_COLS + tid;

  __shared__ raw_array<T, TILE_COLS> shared_vec_tile;
  if (column_index >= m)
    return;
  shared_vec_tile[tid] = batch_vec_ptr[column_index * incx];

  auto column_entry = [=](const int row) -> T& { return batch_mat_ptr[row * lda + column_index]; };

  const T scaled_x = alpha[iw] * shared_vec_tile[tid];
  for (int row_index = tile_row_start; row_index < tile_row_stop; row_index++)
    column_entry(row_index) += scaled_x * batch_result_ptr[row_index * incy];
}

template<typename T>
cudaError_t batch_rank1_update_impl(cudaStream_t handle,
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
  if (batch_items == 0 || m == 0 || n == 0)
    return cudaSuccess;

  const int TILE_ROWS          = 16;
  const int TILE_COLS          = 64;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items, tiles_to_cover(n, TILE_ROWS), tiles_to_cover(m, TILE_COLS));
  batch_rank1_update_kernel<T, TILE_ROWS, TILE_COLS><<<gridDims, blockDims, 0, handle>>>(m, n, alpha, x, incx, y, incy, A, lda);
  return cudaPeekAtLastError();
}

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
                        const int batch_items)
{
  return batch_rank1_update_impl(handle, batch_items, m, n, alpha, x, incx, y, incy, A, lda);
}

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
                        const int batch_items)
{
  return batch_rank1_update_impl(handle, batch_items, m, n, alpha, x, incx, y, incy, A, lda);
}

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
                        const int batch_items)
{
  return batch_rank1_update_impl(handle, batch_items, m, n, (const thrust::complex<float>*)alpha, (const thrust::complex<float>**)x, incx,
                          (const thrust::complex<float>**)y, incy, (thrust::complex<float>**)A, lda);
}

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
                        const int batch_items)
{
  return batch_rank1_update_impl(handle, batch_items, m, n, (const thrust::complex<double>*)alpha, (const thrust::complex<double>**)x, incx,
                          (const thrust::complex<double>**)y, incy, (thrust::complex<double>**)A, lda);
}

/// One strided vector per walker.
template<typename T>
struct strided_vector_batch
{
  T* const* vectors;
  int inc;
};

template<typename T, int TILE_COLS>
__global__ void batch_vector_copy_kernel(const int n, const strided_vector_batch<const T> src, const strided_vector_batch<T> dst)
{
  const int iw                = blockIdx.x;
  const T* __restrict__ batch_src_ptr = src.vectors[iw];
  T* __restrict__ batch_dst_ptr      = dst.vectors[iw];

  const int column_index = blockIdx.y * TILE_COLS + threadIdx.x;
  if (column_index >= n)
    return;

  if (src.inc == 1 && dst.inc == 1)
    batch_dst_ptr[column_index] = batch_src_ptr[column_index];
  else
    batch_dst_ptr[column_index * dst.inc] = batch_src_ptr[column_index * src.inc];
}

template<typename T>
cudaError_t batch_vector_copy_impl(cudaStream_t launch_stream,
                              const int batch_items,
                              const int n,
                              const T* const in[],
                              const int incx,
                              T* const out[],
                              const int incy)
{
  if (batch_items == 0 || n == 0)
    return cudaSuccess;

  const int TILE_COLS          = 128;
  dim3 blockDims(TILE_COLS);
  dim3 gridDims(batch_items, tiles_to_cover(n, TILE_COLS));
  batch_vector_copy_kernel<T, TILE_COLS>
      <<<gridDims, blockDims, 0, launch_stream>>>(n, strided_vector_batch<const T>{in, incx}, strided_vector_batch<T>{out, incy});
  return cudaPeekAtLastError();
}

cudaError_t batch_vector_copy(cudaStream_t launch_stream,
                         const int n,
                         const float* const in[],
                         const int incx,
                         float* const out[],
                         const int incy,
                         const int batch_items)
{
  return batch_vector_copy_impl(launch_stream, batch_items, n, in, incx, out, incy);
}

cudaError_t batch_vector_copy(cudaStream_t launch_stream,
                         const int n,
                         const double* const in[],
                         const int incx,
                         double* const out[],
                         const int incy,
                         const int batch_items)
{
  return batch_vector_copy_impl(launch_stream, batch_items, n, in, incx, out, incy);
}

cudaError_t batch_vector_copy(cudaStream_t launch_stream,
                         const int n,
                         const std::complex<float>* const in[],
                         const int incx,
                         std::complex<float>* const out[],
                         const int incy,
                         const int batch_items)
{
  return batch_vector_copy_impl(launch_stream, batch_items, n, (const cuComplex**)in, incx, (cuComplex**)out, incy);
}

cudaError_t batch_vector_copy(cudaStream_t launch_stream,
                         const int n,
                         const std::complex<double>* const in[],
                         const int incx,
                         std::complex<double>* const out[],
                         const int incy,
                         const int batch_items)
{
  return batch_vector_copy_impl(launch_stream, batch_items, n, (const cuDoubleComplex**)in, incx, (cuDoubleComplex**)out, incy);
}

}
}
