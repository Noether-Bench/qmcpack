

#ifndef SIMLIB_DEVICE_MATRIX_UPDATE_CUDA_H
#define SIMLIB_DEVICE_MATRIX_UPDATE_CUDA_H

#include <QueueTypes.hpp>
#include "matrix_update_kernels.hpp"
#include "OffloadMatrixUpdate.hpp"

namespace simlib
{

namespace accel_ops
{

template<typename T>
void stash_inv_row_grads_batched(ExecStream<BackendKind::CUDA>& queue,
                                const int batch_items,
                                const int changedRow,
                                const int n,
                                const T* const Ainv[],
                                const int lda,
                                T* const workspace_buf[],
                                T* const row_copy[],
                                const StagedOrbitalRows<T>& orbital_rows)
{
  gpuErrorCheck(CUDA::stash_inv_row_grads_batched(queue.getBackendStream(), changedRow, n, Ainv, lda, workspace_buf, row_copy,
                                                  orbital_rows.packed_in, orbital_rows.packed_stride, orbital_rows.grad_out,
                                                  orbital_rows.lap_out, batch_items),
                 "CUDA::copyAinvRow_saveGL_cuda failed!");
}

template<typename T>
void row_dot_grads_batched(ExecStream<BackendKind::CUDA>& queue,
                           const int batch_items,
                           const int n,
                           const T* const inv_row_ptrs[],
                           const T* const dpsi_row_ptrs[],
                           T* const grads_current)
{
  gpuErrorCheck(CUDA::row_dot_grads_batched(queue.getBackendStream(), n, inv_row_ptrs, dpsi_row_ptrs, grads_current, batch_items),
                 "CUDA::calcGradients_cuda failed!");
}

template<typename T>
void append_delay_rows_VDL_batched(ExecStream<BackendKind::CUDA>& queue,
                                           const int batch_items,
                                           const int accepted_tally,
                                           int* const delay_rows[],
                                           const int changedRow,
                                           const int pending_count,
                                           T* const delay_inv[],
                                           const int delay_inv_lda,
                                           const T* const ratio_reciprocal,
                                           const StagedOrbitalRows<T>& orbital_rows,
                                           const int orbital_total)
{
  gpuErrorCheck(CUDA::append_delay_rows_VDL_batched(queue.getBackendStream(), delay_rows, changedRow, pending_count,
                                                             delay_inv, delay_inv_lda, ratio_reciprocal, orbital_rows.packed_in,
                                                             orbital_rows.packed_stride, orbital_rows.value_out, orbital_rows.grad_out,
                                                             orbital_rows.lap_out, orbital_total, accepted_tally, batch_items),
                 "CUDA::add_delay_list_save_y_VGL_batched failed!");
}


template<typename T>
void apply_delay_block_batched(ExecStream<BackendKind::CUDA>& queue,
                    const int batch_items,
                    const int* const delay_rows[],
                    const int pending_count,
                    T* const scratch_mat[],
                    const int lda)
{
  gpuErrorCheck(CUDA::apply_delay_block_batched(queue.getBackendStream(), delay_rows, pending_count, scratch_mat, lda, batch_items),
                 "CUDA::apply_delay_block_batched failed!");
}

}
}
#endif
