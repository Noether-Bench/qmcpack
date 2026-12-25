
#ifndef SIMLIB_PENDING_UPDATE_BATCHED_H
#define SIMLIB_PENDING_UPDATE_BATCHED_H

#include <cassert>
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/CoreMatrix.h"
#include "MCWaveFunctions/Determinantal/SlaterMatrix.h"
#include "Backends/OmpDevice/offloadBLAS.hpp"
#include "PsiTypes.hpp"
#include "QueueTypes.hpp"
#include "DeviceLinalg.hpp"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "OmpDevice/offloadReductionComplex.hpp"
#include "config.h"
#include "MCWaveFunctions/Determinantal/DeviceKernels/DeviceMatrixUpdateCUDA.hpp"
#include "MCWaveFunctions/Determinantal/DeviceKernels/OffloadMatrixUpdate.hpp"

namespace simlib
{

template<BackendKind PL, typename SCALAR>
class PendingUpdateBatched
{
public:
  using Self_t  = PendingUpdateBatched<PL, SCALAR>;
  using NumScalar   = SCALAR;
  using WorkFloat    = RealOf<NumScalar>;
  using ComplexNumber = std::complex<WorkFloat>;

  template<typename DT>
  using UnpinnedMirroredVector = Vector<DT, AlignedMappedAllocator<DT>>;
  template<typename DT>
  using UnpinnedMirroredMatrix = Table2D<DT, AlignedMappedAllocator<DT>>;
  template<typename DT>
  using MirroredVector = Vector<DT, PageLockedMappedAllocator<DT>>;
  template<typename DT>
  using MirroredMatrix = Table2D<DT, PageLockedMappedAllocator<DT>>;
  template<typename DT>
  using MirroredVDLVector = SoaStorage<DT, MCTraits::DIM + 2, PageLockedMappedAllocator<DT>>;
  template<typename DT>
  using OffloadBatchVDLArray = NdArray<DT, 3, PageLockedMappedAllocator<DT>>;
  template<typename DT>
  using StagedMatrix = Table2D<DT, PageLockedMappedAllocator<DT>>;
  using PointerStagingBuffer = MirroredVector<char>;

  accel_ops::ExecStream<PL> queue;
  accel_ops::LinAlgHandle<PL> linalg_handle;

private:
  UnpinnedMirroredVector<NumScalar> one_vec;
  UnpinnedMirroredVector<NumScalar> minus_one_dual;
  UnpinnedMirroredVector<NumScalar> zero_vec;
  MirroredMatrix<NumScalar> grad_result_mat;
  MirroredVector<ComplexNumber> spin_result_vec;
  PointerStagingBuffer row_apply_buffer_H2D;
  PointerStagingBuffer prepare_cached_row_buffer_H2D;
  PointerStagingBuffer commit_row_buffer_H2D;
  PointerStagingBuffer inv_apply_buffer_H2D;
  PointerStagingBuffer grad_query_buffer_H2D;
  UnpinnedMirroredVector<NumScalar> batch_temp_buffer;
  UnpinnedMirroredVector<NumScalar> batch_row_copy;

  UnpinnedMirroredMatrix<NumScalar> cached_inv_row;
  int cached_inv_row_id = -1;

  template<typename DT>
  using DeviceResidentMatrix = Table2D<DT, DeviceResidentAllocator<DT>>;
  DeviceResidentMatrix<NumScalar> left_gpu;
  DeviceResidentMatrix<NumScalar> right_gpu;
  DeviceResidentMatrix<NumScalar> pending_inv_gpu;
  DeviceResidentMatrix<NumScalar> scratch_mat_gpu;
  DeviceResidentMatrix<NumScalar> proj_gpu;
  DeviceResidentMatrix<int> pending_list_gpu;
  int pending_count = 0;
  bool no_pending_update_ = true;
  size_t max_pending_ = 0;

  void batch_prepare_cached_row(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs, const int changedRow)
  {
    const int nw   = cached_inv_row.rows();
    const int orbital_total = cached_inv_row.cols();
    assert(nw == slater_inverse_refs.size());

    constexpr size_t packed_ptr_count = 7;
    prepare_cached_row_buffer_H2D.resize(sizeof(NumScalar*) * packed_ptr_count * nw);
    resize_fill_fixed_arrays(nw);

    const int lda_pending_inv = max_pending_;
    Table2D<NumScalar*> row_ptr_table(reinterpret_cast<NumScalar**>(prepare_cached_row_buffer_H2D.data()), packed_ptr_count, nw);
    for (int iw = 0; iw < nw; iw++)
    {
      MirroredMatrix<NumScalar>& detInverse = slater_inverse_refs[iw];
      row_ptr_table[0][iw] = detInverse.offload_pointer() + changedRow * detInverse.cols();
      row_ptr_table[1][iw] = cached_inv_row_at(iw);
    }
    const int pending_inv_row_offset = pending_count * lda_pending_inv;
    for (int iw = 0; iw < nw; iw++)
    {
      NumScalar* const pending_inv_iw = pending_inv_gpu[iw];
      row_ptr_table[2][iw] = left_gpu[iw];
      row_ptr_table[3][iw] = proj_gpu[iw];
      row_ptr_table[4][iw] = pending_inv_iw;
      row_ptr_table[5][iw] = pending_inv_iw + pending_inv_row_offset;
      row_ptr_table[6][iw] = right_gpu[iw];
    }

    queue.stageToDevice(prepare_cached_row_buffer_H2D);
    correct_cached_rows(nw, orbital_total);
    cached_inv_row_id = changedRow;
  }

  void correct_cached_rows(const int nw, const int orbital_total)
  {
    const int lda_pending_inv = max_pending_;
    NumScalar** old_row_batch_ptr  = devPtr<NumScalar*>(prepare_cached_row_buffer_H2D, 0, nw);
    NumScalar** cached_inv_row_batch_ptr  = devPtr<NumScalar*>(prepare_cached_row_buffer_H2D, 1, nw);
    NumScalar** left_batch_ptr       = devPtr<NumScalar*>(prepare_cached_row_buffer_H2D, 2, nw);
    NumScalar** proj_batch_ptr       = devPtr<NumScalar*>(prepare_cached_row_buffer_H2D, 3, nw);
    NumScalar** pending_inv_batch_ptr    = devPtr<NumScalar*>(prepare_cached_row_buffer_H2D, 4, nw);
    NumScalar** pending_inv_row_batch_ptr = devPtr<NumScalar*>(prepare_cached_row_buffer_H2D, 5, nw);
    NumScalar** right_batch_ptr       = devPtr<NumScalar*>(prepare_cached_row_buffer_H2D, 6, nw);

    accel_ops::BLAS::batch_vector_copy(linalg_handle, orbital_total, old_row_batch_ptr, 1, cached_inv_row_batch_ptr, 1, nw);
    accel_ops::BLAS::batch_matvec(linalg_handle, 'T', orbital_total, pending_count, one_vec.offload_pointer(), left_batch_ptr, orbital_total,
                                cached_inv_row_batch_ptr, 1, zero_vec.offload_pointer(), proj_batch_ptr, 1, nw);
    accel_ops::BLAS::batch_matvec(linalg_handle, 'N', pending_count, pending_count, minus_one_dual.offload_pointer(), pending_inv_batch_ptr,
                                lda_pending_inv, proj_batch_ptr, 1, zero_vec.offload_pointer(), pending_inv_row_batch_ptr, 1, nw);
    accel_ops::BLAS::batch_matvec(linalg_handle, 'N', orbital_total, pending_count, minus_one_dual.offload_pointer(), right_batch_ptr, orbital_total,
                                pending_inv_row_batch_ptr, 1, one_vec.offload_pointer(), cached_inv_row_batch_ptr, 1, nw);
  }

  void batch_update_row(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs,
                    const int changedRow,
                    const std::vector<NumScalar*>& slater_grad_list,
                    const std::vector<NumScalar*>& slater_lap_list,
                    const std::vector<bool>& accepted_flags,
                    const OffloadBatchVDLArray<NumScalar>& batch_vdl_arr,
                    const std::vector<NumScalar>& ratio_values)
  {
    const int nw   = cached_inv_row.rows();
    const int orbital_total = cached_inv_row.cols();
    assert(nw == slater_inverse_refs.size());
    assert(nw == accepted_flags.size());
    assert(nw == ratio_values.size());
    assert(nw == batch_vdl_arr.size(1));
    guard_no_pending();

    const size_t accepted_tally = slater_grad_list.size();
#ifndef NDEBUG
    size_t num_accepted_flags = std::count_if(accepted_flags.begin(), accepted_flags.end(), [](bool accept_flags) { return accept_flags; });
    assert(accepted_tally == num_accepted_flags);
#endif
    if (accepted_tally == 0)
      return;

    const int lda               = slater_inverse_refs[0].get().cols();
    const size_t phi_vdl_stride = nw * orbital_total;
    batch_temp_buffer.resize(orbital_total * accepted_tally);
    batch_row_copy.resize(orbital_total * accepted_tally);

    constexpr size_t packed_ptr_count = 6;
    row_apply_buffer_H2D.resize((sizeof(NumScalar*) * packed_ptr_count + sizeof(NumScalar)) * accepted_tally);

    Table2D<NumScalar*> row_ptr_table(reinterpret_cast<NumScalar**>(row_apply_buffer_H2D.data()), packed_ptr_count, accepted_tally);
    NumScalar* neg_inv_ratio =
        reinterpret_cast<NumScalar*>(row_apply_buffer_H2D.data() + sizeof(NumScalar*) * packed_ptr_count * accepted_tally);
    NumScalar* const temp_dev   = batch_temp_buffer.offload_pointer();
    NumScalar* const row_copy_dev = batch_row_copy.offload_pointer();
    for (int iw = 0, count = 0; iw < accepted_flags.size(); iw++)
    {
      if (!accepted_flags[iw])
        continue;
      const int row_offset = orbital_total * count;
      row_ptr_table[0][count] = slater_inverse_refs[iw].get().offload_pointer();
      row_ptr_table[1][count] = const_cast<NumScalar*>(batch_vdl_arr.device_ptr_at(0, iw, 0));
      row_ptr_table[2][count] = temp_dev + row_offset;
      row_ptr_table[3][count] = row_copy_dev + row_offset;
      row_ptr_table[4][count] = slater_grad_list[count];
      row_ptr_table[5][count] = slater_lap_list[count];

      neg_inv_ratio[count] = NumScalar(-1) / ratio_values[iw];
      count++;
    }

    resize_fill_fixed_arrays(accepted_tally);

    queue.stageToDevice(row_apply_buffer_H2D);
    apply_accepted_rows(accepted_tally, changedRow, orbital_total, lda, phi_vdl_stride);
  }

  void apply_accepted_rows(const size_t accepted_tally,
                           const int changedRow,
                           const int orbital_total,
                           const int lda,
                           const size_t phi_vdl_stride)
  {
    NumScalar** inv_mat_batch_ptr   = devPtr<NumScalar*>(row_apply_buffer_H2D, 0, accepted_tally);
    NumScalar** phiVDL_batch_ptr = devPtr<NumScalar*>(row_apply_buffer_H2D, 1, accepted_tally);
    NumScalar** scratch_batch_ptr   = devPtr<NumScalar*>(row_apply_buffer_H2D, 2, accepted_tally);
    NumScalar** row_copy_batch_ptr  = devPtr<NumScalar*>(row_apply_buffer_H2D, 3, accepted_tally);
    NumScalar** slater_grad_batch_out  = devPtr<NumScalar*>(row_apply_buffer_H2D, 4, accepted_tally);
    NumScalar** slater_lap_batch_out = devPtr<NumScalar*>(row_apply_buffer_H2D, 5, accepted_tally);
    NumScalar* ratio_inv_batch   = devPtr<NumScalar>(row_apply_buffer_H2D, 6, accepted_tally);

    accel_ops::BLAS::batch_matvec(linalg_handle, 'T', orbital_total, orbital_total, one_vec.offload_pointer(), inv_mat_batch_ptr, lda, phiVDL_batch_ptr,
                                1, zero_vec.offload_pointer(), scratch_batch_ptr, 1, accepted_tally);

    const accel_ops::StagedOrbitalRows<NumScalar> staged_rows{phiVDL_batch_ptr, phi_vdl_stride, nullptr, slater_grad_batch_out,
                                                              slater_lap_batch_out};
    accel_ops::stash_inv_row_grads_batched(queue, accepted_tally, changedRow, orbital_total, inv_mat_batch_ptr, lda, scratch_batch_ptr,
                                           row_copy_batch_ptr, staged_rows);

    accel_ops::BLAS::batch_rank1_update(linalg_handle, orbital_total, orbital_total, ratio_inv_batch, row_copy_batch_ptr, 1, scratch_batch_ptr, 1, inv_mat_batch_ptr,
                               lda, accepted_tally);
  }

  void resize_fill_fixed_arrays(size_t nw)
  {
    if (one_vec.size() < nw)
    {
      one_vec.resize(nw);
      std::fill_n(one_vec.data(), nw, NumScalar(1));
      one_vec.syncToDevice();
      minus_one_dual.resize(nw);
      std::fill_n(minus_one_dual.data(), nw, NumScalar(-1));
      minus_one_dual.syncToDevice();
      zero_vec.resize(nw);
      std::fill_n(zero_vec.data(), nw, NumScalar(0));
      zero_vec.syncToDevice();
    }
  }

  template<typename T>
  static T* devPtr(PointerStagingBuffer& buf, size_t delay_buffer_pos, size_t n)
  { return reinterpret_cast<T*>(buf.offload_pointer() + sizeof(NumScalar*) * n * delay_buffer_pos); }

  NumScalar* cached_inv_row_at(size_t iw) { return cached_inv_row.offload_pointer() + cached_inv_row.cols() * iw; }

  /// pack the current row changedRow of each detInverse, then each row of slater_grad_row_list,
  /// into grad_query_buffer_H2D
  void stage_inverse_and_grad_rows(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs,
                                   const std::vector<const NumScalar*>& slater_grad_row_list,
                                   const int changedRow,
                                   const int nw)
  {
    constexpr size_t packed_ptr_count = 2;
    grad_query_buffer_H2D.resize(sizeof(NumScalar*) * packed_ptr_count * nw);
    Table2D<const NumScalar*> row_ptr_table(reinterpret_cast<const NumScalar**>(grad_query_buffer_H2D.data()), packed_ptr_count, nw);
    for (int iw = 0; iw < nw; iw++)
    {
      if (no_pending_update_)
      {
        MirroredMatrix<NumScalar>& detInverse = slater_inverse_refs[iw];
        row_ptr_table[0][iw]          = detInverse.offload_pointer() + changedRow * detInverse.cols();
      }
      else
        row_ptr_table[0][iw] = cached_inv_row_at(iw);
      row_ptr_table[1][iw] = slater_grad_row_list[iw];
    }
  }

  template<typename GT>
  void unpack_grad_results(std::vector<GT>& grad_current)
  {
    for (size_t iw = 0; iw < grad_current.size(); iw++)
      grad_current[iw] = {grad_result_mat[0][iw], grad_result_mat[1][iw], grad_result_mat[2][iw]};
  }

  void make_row_current(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs, const int row_index)
  {
    if (!no_pending_update_)
    {
      if (cached_inv_row_id == row_index)
        return;
      batch_prepare_cached_row(slater_inverse_refs, row_index);
    }
    queue.sync();
  }

  inline void guard_no_pending() const
  {
    if (pending_count != 0)
      throw std::runtime_error("BUG: unexpected call sequence pending_count is not 0");
  }

public:
  PendingUpdateBatched() : linalg_handle(queue) {}

  PendingUpdateBatched(const PendingUpdateBatched&) = delete;

  template<typename GT>
  void batch_computeGradient(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs,
                   const int changedRow,
                   const std::vector<const NumScalar*>& slater_grad_row_list,
                   std::vector<GT>& grad_current)
  {
    const int nw   = cached_inv_row.rows();
    const int orbital_total = cached_inv_row.cols();
    assert(nw == slater_inverse_refs.size());
    assert(nw == slater_grad_row_list.size());
    assert(nw == grad_current.size());
    if (!no_pending_update_)
      batch_prepare_cached_row(slater_inverse_refs, changedRow);

    stage_inverse_and_grad_rows(slater_inverse_refs, slater_grad_row_list, changedRow, nw);
    contract_grad_rows(nw, orbital_total, GT::NumStored);
    unpack_grad_results(grad_current);
  }

  void contract_grad_rows(const int nw, const int orbital_total, const size_t grad_dim)
  {
    queue.stageToDevice(grad_query_buffer_H2D);

    if (grad_result_mat.rows() != grad_dim || grad_result_mat.cols() != nw)
      grad_result_mat.resize(grad_dim, nw);

    const NumScalar** slaterInverseRow_ptr    = devPtr<const NumScalar*>(grad_query_buffer_H2D, 0, nw);
    const NumScalar** slater_grad_row_ptr = devPtr<const NumScalar*>(grad_query_buffer_H2D, 1, nw);

    accel_ops::row_dot_grads_batched(queue, nw, orbital_total, slaterInverseRow_ptr, slater_grad_row_ptr, grad_result_mat.offload_pointer());
    queue.stageToHost(grad_result_mat);
    queue.sync();
  }

  template<typename GT>
  void batch_computeGradientWithSpin(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs,
                           const int changedRow,
                           const std::vector<const NumScalar*>& slater_grad_row_list,
                           StagedMatrix<ComplexNumber>& batch_spin_deriv,
                           std::vector<GT>& grad_current,
                           std::vector<ComplexNumber>& spin_deriv_current)
  {
    const int nw     = cached_inv_row.rows();
    const int orbital_total   = cached_inv_row.cols();
    assert(nw == slater_inverse_refs.size());
    assert(nw == slater_grad_row_list.size());
    assert(nw == batch_spin_deriv.rows());
    assert(nw == grad_current.size());
    assert(nw == spin_deriv_current.size());
    if (!no_pending_update_)
      batch_prepare_cached_row(slater_inverse_refs, changedRow);
    queue.sync();
    auto& upload_buffer = grad_query_buffer_H2D;
    stage_inverse_and_grad_rows(slater_inverse_refs, slater_grad_row_list, changedRow, nw);
    constexpr unsigned DIM = GT::NumStored;
    grad_result_mat.resize(DIM, nw);
    spin_result_vec.resize(nw);
    auto* __restrict__ grad_result_ptr     = grad_result_mat.data();
    auto* __restrict__ spin_result_ptr = spin_result_vec.data();
    auto* staging_buffer_ptr                     = upload_buffer.data();
    auto* batch_spin_deriv_ptr                       = batch_spin_deriv.data();

    #pragma omp target teams distribute num_teams(nw) \
        map(always, to: staging_buffer_ptr[:upload_buffer.size()]) \
        map(always, from: grad_result_ptr[:grad_result_mat.size()]) \
        map(always, from: spin_result_ptr[:spin_result_vec.size()])
    for (int iw = 0; iw < nw; iw++)
    {
      const NumScalar* const* staged_rows        = reinterpret_cast<const NumScalar**>(staging_buffer_ptr);
      const NumScalar* __restrict__ inverse_row  = staged_rows[iw];
      const NumScalar* __restrict__ deriv_row     = staged_rows[nw + iw];
      const ComplexNumber* spin_deriv_row        = batch_spin_deriv_ptr + iw * orbital_total;
      NumScalar* grad_out                        = grad_result_ptr + iw;
      NumScalar gradient_sum_x(0), gradient_sum_y(0), gradient_sum_z(0);
      ComplexNumber spin_derivative(0);
#if defined(MC_COMPLEX)
      #pragma omp parallel for reduction(+: gradient_sum_x, gradient_sum_y, gradient_sum_z, spin_derivative)
#endif
      for (int orbital_index = 0; orbital_index < orbital_total; orbital_index++)
      {
        const NumScalar inv_elem      = inverse_row[orbital_index];
        const NumScalar* orbital_grad = deriv_row + orbital_index * DIM;
        gradient_sum_x += inv_elem * orbital_grad[0];
        gradient_sum_y += inv_elem * orbital_grad[1];
        gradient_sum_z += inv_elem * orbital_grad[2];
        spin_derivative += inv_elem * spin_deriv_row[orbital_index];
      }
      grad_out[0]         = gradient_sum_x;
      grad_out[nw]        = gradient_sum_y;
      grad_out[nw * 2]    = gradient_sum_z;
      spin_result_ptr[iw] = spin_derivative;
    }

    unpack_grad_results(grad_current);
    for (int iw = 0; iw < nw; iw++)
      spin_deriv_current[iw] = spin_result_vec[iw];
  }

  void batch_commit_row(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs,
                           const int changedRow,
                           const std::vector<NumScalar*>& slater_grad_list,
                           const std::vector<NumScalar*>& slater_lap_list,
                           const std::vector<bool>& accepted_flags,
                           const OffloadBatchVDLArray<NumScalar>& batch_vdl_arr,
                           const std::vector<NumScalar>& ratio_values)
  {
    const int nw   = cached_inv_row.rows();
    const int orbital_total = cached_inv_row.cols();
    assert(nw == slater_inverse_refs.size());
    assert(nw == accepted_flags.size());
    assert(nw == ratio_values.size());
    assert(nw == batch_vdl_arr.size(1));
    cached_inv_row_id = -1;

    if (no_pending_update_)
    {
      batch_update_row(slater_inverse_refs, changedRow, slater_grad_list, slater_lap_list, accepted_flags, batch_vdl_arr, ratio_values);
      return;
    }

    const int lda_pending_inv          = max_pending_;
    const int accepted_tally        = slater_grad_list.size();
    const size_t phi_vdl_stride = nw * orbital_total;
    // offsets of this move in the delayed-update buffers
    const int delay_row_offset     = orbital_total * pending_count;
    const int pending_inv_row_offset = pending_count * lda_pending_inv;

    constexpr size_t packed_ptr_count = 12;
    commit_row_buffer_H2D.resize((sizeof(NumScalar*) * packed_ptr_count + sizeof(NumScalar)) * nw);
    resize_fill_fixed_arrays(nw);

    Table2D<NumScalar*> row_ptr_table(reinterpret_cast<NumScalar**>(commit_row_buffer_H2D.data()), packed_ptr_count, nw);
    NumScalar* neg_inv_ratio =
        reinterpret_cast<NumScalar*>(commit_row_buffer_H2D.data() + sizeof(NumScalar*) * packed_ptr_count * nw);
    // columns of accepted_flags set come first, the rest follow them
    auto stage_delay_rows = [&](const int iw, const int col) {
      MirroredMatrix<NumScalar>& detInverse = slater_inverse_refs[iw];
      const int lda                         = detInverse.cols();
      NumScalar* const right_iw             = right_gpu[iw];
      NumScalar* const pending_inv_iw       = pending_inv_gpu[iw];
      row_ptr_table[0][col] = detInverse.offload_pointer() + lda * changedRow;
      row_ptr_table[1][col] = right_iw;
      row_ptr_table[2][col] = left_gpu[iw] + delay_row_offset;
      row_ptr_table[3][col] = proj_gpu[iw];
      row_ptr_table[4][col] = pending_inv_iw;
      row_ptr_table[5][col] = pending_inv_iw + pending_inv_row_offset;
      row_ptr_table[6][col] = pending_inv_iw + pending_count;
      row_ptr_table[7][col] = reinterpret_cast<NumScalar*>(pending_list_gpu[iw]);
      row_ptr_table[8][col] = right_iw + delay_row_offset;
    };

    for (int iw = 0, accepted_cursor = 0, rejected_cursor = 0; iw < nw; iw++)
      if (accepted_flags[iw])
      {
        stage_delay_rows(iw, accepted_cursor);
        row_ptr_table[9][accepted_cursor]  = const_cast<NumScalar*>(batch_vdl_arr.device_ptr_at(0, iw, 0));
        row_ptr_table[10][accepted_cursor] = slater_grad_list[accepted_cursor];
        row_ptr_table[11][accepted_cursor] = slater_lap_list[accepted_cursor];
        neg_inv_ratio[accepted_cursor]     = NumScalar(1) / ratio_values[iw];
        accepted_cursor++;
      }
      else
        stage_delay_rows(iw, accepted_tally + rejected_cursor++);

    queue.stageToDevice(commit_row_buffer_H2D);

    NumScalar** cached_inv_row_batch_ptr   = devPtr<NumScalar*>(commit_row_buffer_H2D, 0, nw);
    NumScalar** right_batch_ptr        = devPtr<NumScalar*>(commit_row_buffer_H2D, 1, nw);
    NumScalar** left_row_batch_ptr    = devPtr<NumScalar*>(commit_row_buffer_H2D, 2, nw);
    NumScalar** proj_batch_ptr        = devPtr<NumScalar*>(commit_row_buffer_H2D, 3, nw);
    NumScalar** pending_inv_batch_ptr     = devPtr<NumScalar*>(commit_row_buffer_H2D, 4, nw);
    NumScalar** pending_inv_row_batch_ptr  = devPtr<NumScalar*>(commit_row_buffer_H2D, 5, nw);
    NumScalar** pending_inv_col_batch_ptr  = devPtr<NumScalar*>(commit_row_buffer_H2D, 6, nw);
    int** pending_list_batch_ptr = devPtr<int*>(commit_row_buffer_H2D, 7, nw);
    NumScalar** right_row_batch_ptr    = devPtr<NumScalar*>(commit_row_buffer_H2D, 8, nw);
    NumScalar** phiVDL_batch_ptr   = devPtr<NumScalar*>(commit_row_buffer_H2D, 9, nw);
    NumScalar** slater_grad_batch_out    = devPtr<NumScalar*>(commit_row_buffer_H2D, 10, nw);
    NumScalar** slater_lap_batch_out   = devPtr<NumScalar*>(commit_row_buffer_H2D, 11, nw);
    NumScalar* ratio_inv_batch_ptr = devPtr<NumScalar>(commit_row_buffer_H2D, 12, nw);

    accel_ops::BLAS::batch_vector_copy(linalg_handle, orbital_total, cached_inv_row_batch_ptr, 1, right_row_batch_ptr, 1, nw);
    accel_ops::BLAS::batch_matvec(linalg_handle, 'T', orbital_total, pending_count, minus_one_dual.offload_pointer(), right_batch_ptr, orbital_total,
                                phiVDL_batch_ptr, 1, zero_vec.offload_pointer(), proj_batch_ptr, 1, accepted_tally);
    accel_ops::BLAS::batch_matvec(linalg_handle, 'T', pending_count, pending_count, ratio_inv_batch_ptr, pending_inv_batch_ptr, lda_pending_inv,
                                proj_batch_ptr, 1, zero_vec.offload_pointer(), pending_inv_col_batch_ptr, lda_pending_inv, accepted_tally);
    accel_ops::BLAS::batch_rank1_update(linalg_handle, pending_count, pending_count, minus_one_dual.offload_pointer(), pending_inv_row_batch_ptr, 1,
                               pending_inv_col_batch_ptr, lda_pending_inv, pending_inv_batch_ptr, lda_pending_inv, accepted_tally);
    const accel_ops::StagedOrbitalRows<NumScalar> staged_rows{phiVDL_batch_ptr, phi_vdl_stride, left_row_batch_ptr,
                                                              slater_grad_batch_out, slater_lap_batch_out};
    accel_ops::append_delay_rows_VDL_batched(queue, nw, accepted_tally, pending_list_batch_ptr, changedRow, pending_count,
                                                   pending_inv_batch_ptr, lda_pending_inv, ratio_inv_batch_ptr, staged_rows, orbital_total);
    pending_count++;
    if (pending_count == lda_pending_inv)
      batch_update_inv_mat(slater_inverse_refs);
  }

  void batch_update_inv_mat(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs)
  {
    const int nw   = cached_inv_row.rows();
    const int orbital_total = cached_inv_row.cols();
    assert(nw == slater_inverse_refs.size());
    if (pending_count == 0)
      return;
    const int lda = slater_inverse_refs[0].get().cols();

    constexpr size_t packed_ptr_count = 6;
    inv_apply_buffer_H2D.resize(sizeof(NumScalar*) * packed_ptr_count * nw);
    resize_fill_fixed_arrays(nw);

    Table2D<NumScalar*> row_ptr_table(reinterpret_cast<NumScalar**>(inv_apply_buffer_H2D.data()), packed_ptr_count, nw);
    for (int iw = 0; iw < nw; iw++)
      row_ptr_table[1][iw] = slater_inverse_refs[iw].get().offload_pointer();
    for (int iw = 0; iw < nw; iw++)
    {
      row_ptr_table[0][iw] = left_gpu[iw];
      row_ptr_table[2][iw] = scratch_mat_gpu[iw];
      row_ptr_table[3][iw] = reinterpret_cast<NumScalar*>(pending_list_gpu[iw]);
      row_ptr_table[4][iw] = right_gpu[iw];
      row_ptr_table[5][iw] = pending_inv_gpu[iw];
    }

    queue.stageToDevice(inv_apply_buffer_H2D);
    fold_pending_block(nw, orbital_total, lda);
    pending_count = 0;
  }

  void fold_pending_block(const int nw, const int orbital_total, const int lda)
  {
    const int lda_pending_inv = max_pending_;
    NumScalar** left_batch_ptr        = devPtr<NumScalar*>(inv_apply_buffer_H2D, 0, nw);
    NumScalar** inv_mat_batch_ptr     = devPtr<NumScalar*>(inv_apply_buffer_H2D, 1, nw);
    NumScalar** scratch_mat_batch_ptr  = devPtr<NumScalar*>(inv_apply_buffer_H2D, 2, nw);
    int** pending_list_batch_ptr = devPtr<int*>(inv_apply_buffer_H2D, 3, nw);
    NumScalar** right_batch_ptr        = devPtr<NumScalar*>(inv_apply_buffer_H2D, 4, nw);
    NumScalar** pending_inv_batch_ptr     = devPtr<NumScalar*>(inv_apply_buffer_H2D, 5, nw);

    accel_ops::BLAS::mat_mul_batched(linalg_handle, 'T', 'N', pending_count, orbital_total, orbital_total, NumScalar(1), left_batch_ptr, orbital_total, inv_mat_batch_ptr,
                                lda, NumScalar(0), scratch_mat_batch_ptr, lda_pending_inv, nw);
    accel_ops::apply_delay_block_batched(queue, nw, pending_list_batch_ptr, pending_count, scratch_mat_batch_ptr, lda_pending_inv);
    accel_ops::BLAS::mat_mul_batched(linalg_handle, 'N', 'N', orbital_total, pending_count, pending_count, NumScalar(1), right_batch_ptr, orbital_total,
                                pending_inv_batch_ptr, lda_pending_inv, NumScalar(0), left_batch_ptr, orbital_total, nw);
    accel_ops::BLAS::mat_mul_batched(linalg_handle, 'N', 'N', orbital_total, orbital_total, pending_count, NumScalar(1), left_batch_ptr, orbital_total,
                                scratch_mat_batch_ptr, lda_pending_inv, NumScalar(1), inv_mat_batch_ptr, lda, nw);
  }

  void resize(size_t nw, size_t orbital_total, size_t update_depth)
  {
    max_pending_         = update_depth;
    no_pending_update_ = (update_depth == 1);
    pending_count        = 0;
    cached_inv_row_id          = -1;
    right_gpu.resize(nw, update_depth * orbital_total);
    left_gpu.resize(nw, update_depth * orbital_total);
    proj_gpu.resize(nw, update_depth);
    scratch_mat_gpu.resize(nw, orbital_total * update_depth);
    pending_inv_gpu.resize(nw, update_depth * update_depth);
    pending_list_gpu.resize(nw, update_depth);
    cached_inv_row.resize(nw, orbital_total);
  }

  std::vector<const NumScalar*> batch_fetch_row(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs,
                                         const int row_index,
                                         bool read_from_host)
  {
    const size_t nw = cached_inv_row.rows();
    assert(nw == slater_inverse_refs.size());
    make_row_current(slater_inverse_refs, row_index);

    std::vector<const NumScalar*> row_view_list;
    row_view_list.reserve(slater_inverse_refs.size());
    if (no_pending_update_)
      for (MirroredMatrix<NumScalar>& detInverse : slater_inverse_refs)
      {
        const size_t column_total = detInverse.cols();
        if (!read_from_host)
          row_view_list.push_back(detInverse.offload_pointer() + row_index * column_total);
        else
        {
          detInverse.syncFromDevice(column_total, row_index * column_total);
          row_view_list.push_back(detInverse.data() + row_index * column_total);
        }
      }
    else
    {
      if (read_from_host)
        cached_inv_row.syncFromDevice();
      for (size_t iw = 0; iw < nw; iw++)
        row_view_list.push_back(read_from_host ? cached_inv_row[iw] : cached_inv_row_at(iw));
    }
    return row_view_list;
  }

  void batch_transfer_inv_D2H(const RefList<MirroredMatrix<NumScalar>>& slater_inverse_refs)
  {
    assert(cached_inv_row.rows() == slater_inverse_refs.size());
    guard_no_pending();

    for (MirroredMatrix<NumScalar>& detInverse : slater_inverse_refs)
      queue.stageToHost(detInverse);
    queue.sync();
  }
};
}

#endif
