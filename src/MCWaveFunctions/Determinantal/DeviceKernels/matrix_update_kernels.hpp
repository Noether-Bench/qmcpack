

#ifndef CUDA_MATRIX_UPDATE_KERNELS_H
#define CUDA_MATRIX_UPDATE_KERNELS_H

#include "config.h"
#include <cuda_runtime_api.h>

namespace simlib
{
namespace CUDA
{
template<typename T>
cudaError_t stash_inv_row_grads_batched(cudaStream_t launch_stream,
                                       const int changedRow,
                                       const int n,
                                       const T* const Ainv[],
                                       const int lda,
                                       T* const workspace_buf[],
                                       T* const row_copy[],
                                       const T* const orbital_vdl_in[],
                                       const size_t phi_vdl_stride,
                                       T* const orbital_grad_out[],
                                       T* const orbital_lap_out[],
                                       const int batch_items);

template<typename T>
cudaError_t row_dot_grads_batched(cudaStream_t launch_stream,
                                  const int n,
                                  const T* const inv_row_ptrs[],
                                  const T* const dpsi_row_ptrs[],
                                  T* const grads_current,
                                  const int batch_items);

template<typename T>
cudaError_t append_delay_rows_VDL_batched(cudaStream_t launch_stream,
                                                  int* const delay_rows[],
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
                                                  const int accepted_tally,
                                                  const int batch_items);

template<typename T>
cudaError_t apply_delay_block_batched(cudaStream_t launch_stream,
                           const int* const delay_rows[],
                           const int pending_count,
                           T* const scratch_mat[],
                           const int lda,
                           const int batch_items);

cudaError_t dump_delay_list_batched(cudaStream_t launch_stream,
                                     int* const delay_rows[],
                                     const int pending_count,
                                     const int batch_items);

}
}
#endif
