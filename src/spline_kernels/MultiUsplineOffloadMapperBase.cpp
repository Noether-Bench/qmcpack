

#include "MultiUsplineOffloadMapperBase.hpp"
#include "OmpDevice/DeviceIntrinsics.hpp"
#include "spline_kernels/MultiUsplineOffloadEval.hpp"

namespace simlib
{
namespace
{
/// Splines handled by one team of the offload kernels.
constexpr size_t splines_per_team = 512;

/// Number of teams to cover spline_count splines per position.
inline int teamCountFor(size_t spline_count) { return (spline_count + splines_per_team - 1) / splines_per_team; }

/// The splines [first, last) handled by one team.
inline void teamSplineRange(int team, size_t spline_count, size_t& first, size_t& last)
{
  first = splines_per_team * team;
  last  = device_math::min(first + splines_per_team, spline_count);
}
} // namespace

template<typename T>
MultiUsplineOffloadMapperBase<T>::MultiUsplineOffloadMapperBase(const HostSplineSet& host_splines)
    : host_splines_(host_splines)
{}

template<typename T>
template<typename VT>
void MultiUsplineOffloadMapperBase<T>::batch_evaluate_v_impl(int position_count,
                                                          VT* position_batch,
                                                          int pos_record_stride,
                                                          VT* spline_v,
                                                          size_t batch_entry_stride)
{
  const auto block_starts = host_splines_.getBlockStarts();
  for (size_t ib = 0; ib < host_splines_.splineBlockTotal(); ib++)
  {
    const auto& host_spline_block = host_splines_.blockAt(ib);
    if (host_spline_block.aligned_spline_count == 0)
      continue;

    const size_t aligned_spline_count = host_spline_block.aligned_spline_count;
    const int ChunkTeamCount          = teamCountFor(aligned_spline_count);

    const auto* spline_ptr   = &host_spline_block;
    const auto* spline_coefs = block_device_ptrs_[ib];
    const auto block_base_index  = block_starts[ib];

    #pragma omp target teams distribute collapse(2) num_teams(ChunkTeamCount * position_count) is_device_ptr(spline_coefs)
    for (int iw = 0; iw < position_count; iw++)
      for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      {
        size_t first, last;
        teamSplineRange(offload_team_id, aligned_spline_count, first, last);

        auto* pos         = position_batch + pos_record_stride * iw;
        auto* team_values = spline_v + batch_entry_stride * iw + block_base_index + first;
        spline_offload_kernels::StencilWeights<VT> stencil;
        spline_kernels::locateCellFraction<T, VT>(spline_ptr, pos[0], pos[1], pos[2], stencil.ix, stencil.iy, stencil.iz, stencil.a,
                                                  stencil.b, stencil.c);

        #pragma omp parallel for
        for (int index = 0; index < last - first; index++)
          spline_offload_kernels::interpolate_value_by_index<T, VT>(spline_ptr, spline_coefs, stencil, first + index,
                                                                    team_values + index);
      }
  }
}

template<typename T>
template<typename VT>
void MultiUsplineOffloadMapperBase<T>::batch_evaluate_vdh_impl(int position_count,
                                                            VT* position_batch,
                                                            int pos_record_stride,
                                                            VT* spline_vgh,
                                                            size_t batch_entry_stride,
                                                            size_t field_pitch)
{
  const auto block_starts = host_splines_.getBlockStarts();
  for (size_t ib = 0; ib < host_splines_.splineBlockTotal(); ib++)
  {
    const auto& host_spline_block = host_splines_.blockAt(ib);
    if (host_spline_block.aligned_spline_count == 0)
      continue;

    const size_t aligned_spline_count = host_spline_block.aligned_spline_count;
    const int ChunkTeamCount          = teamCountFor(aligned_spline_count);

    const auto* spline_ptr   = &host_spline_block;
    const auto* spline_coefs = block_device_ptrs_[ib];
    const auto block_base_index  = block_starts[ib];

    #pragma omp target teams distribute collapse(2) num_teams(ChunkTeamCount * position_count) is_device_ptr(spline_coefs)
    for (int iw = 0; iw < position_count; iw++)
      for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      {
        size_t first, last;
        teamSplineRange(offload_team_id, aligned_spline_count, first, last);

        auto* team_vgh = spline_vgh + batch_entry_stride * iw + block_base_index + first;
        auto* pos      = position_batch + pos_record_stride * iw;
        spline_offload_kernels::StencilWeightsVGH<VT> stencil;
        spline_kernels::locateCellFraction<T, VT>(spline_ptr, pos[0], pos[1], pos[2], stencil.ix, stencil.iy, stencil.iz, stencil.a,
                                                  stencil.b, stencil.c, stencil.da, stencil.db, stencil.dc, stencil.d2a, stencil.d2b, stencil.d2c);

        #pragma omp parallel for
        for (int index = 0; index < last - first; index++)
          spline_offload_kernels::interpolate_vdh_by_index<T, VT>(spline_ptr, spline_coefs, stencil, first + index,
                                                                  team_vgh + index, field_pitch);
      }
  }
}

template<typename T>
void MultiUsplineOffloadMapperBase<T>::batch_evaluate_v(int position_count,
                                                     float* position_batch,
                                                     int pos_record_stride,
                                                     float* spline_v,
                                                     size_t batch_entry_stride)
{ batch_evaluate_v_impl(position_count, position_batch, pos_record_stride, spline_v, batch_entry_stride); }

template<typename T>
void MultiUsplineOffloadMapperBase<T>::batch_evaluate_v(int position_count,
                                                     double* position_batch,
                                                     int pos_record_stride,
                                                     double* spline_v,
                                                     size_t batch_entry_stride)
{ batch_evaluate_v_impl(position_count, position_batch, pos_record_stride, spline_v, batch_entry_stride); }

template<typename T>
void MultiUsplineOffloadMapperBase<T>::batch_evaluate_vdh(int position_count,
                                                       float* position_batch,
                                                       int pos_record_stride,
                                                       float* spline_vgh,
                                                       size_t batch_entry_stride,
                                                       size_t field_pitch)
{ batch_evaluate_vdh_impl(position_count, position_batch, pos_record_stride, spline_vgh, batch_entry_stride, field_pitch); }

template<typename T>
void MultiUsplineOffloadMapperBase<T>::batch_evaluate_vdh(int position_count,
                                                       double* position_batch,
                                                       int pos_record_stride,
                                                       double* spline_vgh,
                                                       size_t batch_entry_stride,
                                                       size_t field_pitch)
{ batch_evaluate_vdh_impl(position_count, position_batch, pos_record_stride, spline_vgh, batch_entry_stride, field_pitch); }
template class MultiUsplineOffloadMapperBase<float>;
template class MultiUsplineOffloadMapperBase<double>;
}
