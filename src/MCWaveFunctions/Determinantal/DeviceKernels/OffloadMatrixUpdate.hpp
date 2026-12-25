

#ifndef SIMLIB_COMPUTE_OFFLOAD_MATRIX_UPDATE_H
#define SIMLIB_COMPUTE_OFFLOAD_MATRIX_UPDATE_H

#include <QueueTypes.hpp>
#include "OmpDevice/offloadReductionComplex.hpp"

namespace simlib
{

namespace accel_ops
{

template<typename T>
struct StagedOrbitalRows
{
  const T* const* packed_in;
  size_t packed_stride;
  /// null when the values are not staged
  T* const* value_out;
  T* const* grad_out;
  T* const* lap_out;
};

/// copy the first and second derivatives of column col out of the packed rows
template<typename T>
inline void scatter_orbital_derivs(const T* __restrict__ packed_vdl,
                                   const size_t packed_stride,
                                   const size_t col,
                                   T* __restrict__ grad_dst,
                                   T* __restrict__ lap_dst)
{
  grad_dst[col * 3]     = packed_vdl[col + packed_stride * 2];
  grad_dst[col * 3 + 1] = packed_vdl[col + packed_stride * 3];
  grad_dst[col * 3 + 2] = packed_vdl[col + packed_stride * 4];
  lap_dst[col]          = -packed_vdl[col + packed_stride];
}

/// subtract one from an entry in place
template<typename T>
inline void subtract_one(T& entry)
{
  entry = entry - T(1);
}

template<typename T>
void stash_inv_row_grads_batched(ExecStream<BackendKind::OPENMP_OFFLOAD>& queue,
                                const int batch_items,
                                const int changedRow,
                                const int n,
                                const T* const Ainv[],
                                const int lda,
                                T* const workspace_buf[],
                                T* const row_copy[],
                                const StagedOrbitalRows<T>& orbital_rows)
{
  const T* const* orbital_vdl_in = orbital_rows.packed_in;
  const size_t phi_vdl_stride    = orbital_rows.packed_stride;
  T* const* orbital_grad_out     = orbital_rows.grad_out;
  T* const* orbital_lap_out      = orbital_rows.lap_out;

  #pragma omp target teams distribute is_device_ptr(Ainv, workspace_buf, row_copy, orbital_vdl_in, orbital_grad_out, orbital_lap_out)
  for (size_t iw = 0; iw < batch_items; iw++)
  {
    const T* __restrict__ inverse_iw   = Ainv[iw];
    T* __restrict__ scratch_iw         = workspace_buf[iw];
    T* __restrict__ row_copy_iw        = row_copy[iw];
    const T* __restrict__ phi_src_iw = orbital_vdl_in[iw];
    T* __restrict__ dphi_dst_iw     = orbital_grad_out[iw];
    T* __restrict__ d2phi_dst_iw    = orbital_lap_out[iw];

    subtract_one(scratch_iw[changedRow]);

    const T* __restrict__ inverse_row_iw = inverse_iw + changedRow * lda;
    #pragma omp parallel for
    for (size_t column_index = 0; column_index < n; column_index++)
      row_copy_iw[column_index] = inverse_row_iw[column_index];

    #pragma omp parallel for
    for (size_t column_index = 0; column_index < n; column_index++)
      scatter_orbital_derivs(phi_src_iw, phi_vdl_stride, column_index, dphi_dst_iw, d2phi_dst_iw);
  }
}

template<typename T>
void row_dot_grads_batched(ExecStream<BackendKind::OPENMP_OFFLOAD>& queue,
                           const int batch_items,
                           const int n,
                           const T* const inv_row_ptrs[],
                           const T* const dpsi_row_ptrs[],
                           T* const grads_current)
{
  #pragma omp target teams distribute is_device_ptr(inv_row_ptrs, dpsi_row_ptrs, grads_current)
  for (size_t iw = 0; iw < batch_items; iw++)
  {
    const T* __restrict__ cached_inv_row    = inv_row_ptrs[iw];
    const T* __restrict__ grad_mat_row = dpsi_row_ptrs[iw];

    T grad_accum_x = 0;
    T grad_accum_y = 0;
    T grad_accum_z = 0;

    #pragma omp parallel for reduction(+: grad_accum_x,grad_accum_y,grad_accum_z)
    for (size_t column_index = 0; column_index < n; column_index++)
    {
      const T inv_c                = cached_inv_row[column_index];
      const T* __restrict__ dpsi_c = grad_mat_row + column_index * 3;
      grad_accum_x += inv_c * dpsi_c[0];
      grad_accum_y += inv_c * dpsi_c[1];
      grad_accum_z += inv_c * dpsi_c[2];
    }

    grads_current[iw]                   = grad_accum_x;
    grads_current[batch_items + iw]     = grad_accum_y;
    grads_current[batch_items * 2 + iw] = grad_accum_z;
  }
}

template<typename T>
void append_delay_rows_VDL_batched(ExecStream<BackendKind::OPENMP_OFFLOAD>& queue,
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
  const T* const* orbital_vdl_in = orbital_rows.packed_in;
  const size_t phi_vdl_stride    = orbital_rows.packed_stride;
  T* const* orbital_val_out      = orbital_rows.value_out;
  T* const* orbital_grad_out     = orbital_rows.grad_out;
  T* const* orbital_lap_out      = orbital_rows.lap_out;

  #pragma omp target teams distribute \
      is_device_ptr(delay_rows, delay_inv, ratio_reciprocal, orbital_vdl_in, orbital_val_out, orbital_grad_out, orbital_lap_out)
  for (size_t iw = 0; iw < batch_items; iw++)
    if (iw < accepted_tally)
    {
      int* __restrict__ pending_list_iw = delay_rows[iw];
      T* __restrict__ delay_inverse_row_iw      = delay_inv[iw] + pending_count * delay_inv_lda;
      const T* __restrict__ phi_src_iw = orbital_vdl_in[iw];
      T* __restrict__ phi_dst_iw      = orbital_val_out[iw];
      T* __restrict__ dphi_dst_iw     = orbital_grad_out[iw];
      T* __restrict__ d2phi_dst_iw    = orbital_lap_out[iw];

      const T ratio_inv_iw = ratio_reciprocal[iw];

      pending_list_iw[pending_count]      = changedRow + 1;
      delay_inverse_row_iw[pending_count] = -ratio_inv_iw;

      #pragma omp parallel for
      for (size_t column_index = 0; column_index < pending_count; column_index++)
        delay_inverse_row_iw[column_index] *= ratio_inv_iw;

      #pragma omp parallel for
      for (size_t column_index = 0; column_index < orbital_total; column_index++)
        phi_dst_iw[column_index] = phi_src_iw[column_index];

      #pragma omp parallel for
      for (size_t column_index = 0; column_index < orbital_total; column_index++)
        scatter_orbital_derivs(phi_src_iw, phi_vdl_stride, column_index, dphi_dst_iw, d2phi_dst_iw);
    }
    else
    {
      T* __restrict__ delay_inverse_iw = delay_inv[iw];
      #pragma omp parallel for
      for (size_t column_index = 0; column_index < pending_count; column_index++)
        delay_inverse_iw[pending_count * delay_inv_lda + column_index] = T(0);

      #pragma omp parallel for
      for (size_t row_index = 0; row_index < pending_count; row_index++)
        delay_inverse_iw[pending_count + delay_inv_lda * row_index] = T(0);

      int* __restrict__ pending_list_iw               = delay_rows[iw];
      delay_inverse_iw[pending_count * delay_inv_lda + pending_count] = T(-1);
      pending_list_iw[pending_count]                    = 0;

      T* __restrict__ update_row_iw = orbital_val_out[iw];
      #pragma omp parallel for
      for (size_t column_index = 0; column_index < orbital_total; column_index++)
      {
        update_row_iw[column_index] = T(0);
      }
    }
}


template<typename T>
void apply_delay_block_batched(ExecStream<BackendKind::OPENMP_OFFLOAD>& queue,
                    const int batch_items,
                    const int* const delay_rows[],
                    const int pending_count,
                    T* const scratch_mat[],
                    const int lda)
{
  #pragma omp target teams distribute is_device_ptr(delay_rows, scratch_mat)
  for (size_t iw = 0; iw < batch_items; iw++)
  {
    const int* __restrict__ pending_list_iw = delay_rows[iw];
    T* __restrict__ work_mat_iw            = scratch_mat[iw];

    #pragma omp parallel for
    for (size_t column_index = 0; column_index < pending_count; column_index++)
    {
      const int row_index = pending_list_iw[column_index];
      if (row_index > 0)
      {
        T* __restrict__ work_row = work_mat_iw + (row_index - 1) * lda;
        subtract_one(work_row[column_index]);
      }
    }
  }
}


}
}
#endif
