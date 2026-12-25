
#include "MultiUsplineSetter.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace simlib
{

template<typename T>
MultiUsplineSetter<T>::MultiUsplineSetter(SplineBlockBase<T>& grid_store)
    : MultiUsplineSetter(grid_store, grid_store.aligned_spline_count())
{}

template<typename T>
MultiUsplineSetter<T>::MultiUsplineSetter(SplineBlockBase<T>& grid_store,
                                          size_t expected_spline_count,
                                          size_t items_per_batch,
                                          size_t stage_byte_limit)
    : target_splines_(grid_store),
      stage_width_(items_per_batch),
      stage_byte_limit_(stage_byte_limit),
      stage_enabled_(items_per_batch > 0 && expected_spline_count >= items_per_batch)
{}

template<typename T>
MultiUsplineSetter<T>::~MultiUsplineSetter()
{
  flush();
}

template<typename T>
bool MultiUsplineSetter<T>::isStagingEligible(const SplineTable& block, size_t anchor_points) const
{
  if (stage_width_ == 0 || static_cast<size_t>(block.z_step) < default_min_z_step)
    return false;

  const size_t ny       = static_cast<size_t>(block.y_axis.num) + 3;
  const size_t nz       = static_cast<size_t>(block.z_axis.num) + 3;
  const size_t z_step = static_cast<size_t>(block.z_step);

  return anchor_points <= stage_byte_limit_ / (stage_width_ * sizeof(T)) &&
      static_cast<size_t>(block.x_pitch) == ny * nz * z_step &&
      static_cast<size_t>(block.y_coef_stride) == nz * z_step &&
      static_cast<size_t>(block.coef_count) == anchor_points * z_step;
}

template<typename T>
bool MultiUsplineSetter<T>::isSourceContiguous(const UniformSpline_3d_d& source_spline, const SplineTable& block, size_t anchor_points)
{
  const intptr_t ny = block.y_axis.num + 3;
  const intptr_t nz = block.z_axis.num + 3;
  return source_spline.x_axis.num == block.x_axis.num && source_spline.y_axis.num == block.y_axis.num &&
      source_spline.z_axis.num == block.z_axis.num && source_spline.x_pitch == ny * nz && source_spline.y_coef_stride == nz &&
      static_cast<size_t>(source_spline.coef_count) == anchor_points;
}

template<typename T>
void MultiUsplineSetter<T>::writeSplineDirect(const UniformSpline_3d_d& source_spline, size_t block_rank, size_t block_local_index)
{
  auto& dest_spline = target_splines_.blockAt(block_rank);

  if (source_spline.x_axis.num != dest_spline.x_axis.num || source_spline.y_axis.num != dest_spline.y_axis.num ||
      source_spline.z_axis.num != dest_spline.z_axis.num)
    throw std::runtime_error("Cannot copy a single spline to MultiSpline with a different grid!\n");

  const intptr_t src_step_x  = source_spline.x_pitch;
  const intptr_t src_step_y  = source_spline.y_coef_stride;
  const intptr_t dst_step_x = dest_spline.x_pitch;
  const intptr_t dst_step_y = dest_spline.y_coef_stride;
  const intptr_t dst_step_z = dest_spline.z_step;
  const intptr_t start_cursor       = static_cast<intptr_t>(block_local_index);
  const intptr_t n0 = dest_spline.x_axis.num + 3, n1 = dest_spline.y_axis.num + 3, n2 = dest_spline.z_axis.num + 3;
  for (intptr_t ix = 0; ix < n0; ++ix)
    for (intptr_t iy = 0; iy < n1; ++iy)
    {
      auto* __restrict__ out      = dest_spline.param_vec + ix * dst_step_x + iy * dst_step_y + start_cursor;
      const auto* __restrict__ in = source_spline.param_vec + ix * src_step_x + iy * src_step_y;
      for (intptr_t iz = 0; iz < n2; ++iz)
        out[iz * dst_step_z] = in[iz];
    }
}

template<typename T>
void MultiUsplineSetter<T>::flush()
{
  if (pending_count_ == 0)
    return;

  auto& block           = target_splines_.blockAt(pending_block_);
  const size_t z_step = static_cast<size_t>(block.z_step);
  const size_t anchor_points   = paddedGridCount(block);
  const size_t count    = pending_count_;
  const size_t start    = pending_start_;
  T* const param_vec        = block.param_vec;
  const T* const src    = stage_buf_.data();

  for (size_t point = 0; point < anchor_points; ++point)
  {
    T* const out = param_vec + point * z_step + start;
    for (size_t s = 0; s < count; ++s)
      out[s] = src[s * anchor_points + point];
  }

  pending_count_ = 0;
}

template<typename T>
size_t MultiUsplineSetter<T>::blockForIndex(int i) const
{
  const auto& offsets        = target_splines_.getBlockStarts();
  const size_t total_block_count    = target_splines_.splineBlockTotal();
  const size_t spline_total = total_block_count > 0 ? offsets[total_block_count] : 0;
  if (i < 0 || static_cast<size_t>(i) >= spline_total)
    throw std::runtime_error("MultiUsplineSetter::storeOrbitalGrid: spline index " + std::to_string(i) +
                             " is out of range [0, " + std::to_string(spline_total) + ")");
  const size_t index = static_cast<size_t>(i);
  size_t block_rank      = 0;
  while (index >= offsets[block_rank + 1])
    ++block_rank;
  return block_rank;
}

template<typename T>
size_t MultiUsplineSetter<T>::paddedGridCount(const SplineTable& block)
{
  const size_t nx = static_cast<size_t>(block.x_axis.num) + 3;
  const size_t ny = static_cast<size_t>(block.y_axis.num) + 3;
  const size_t nz = static_cast<size_t>(block.z_axis.num) + 3;
  return nx * ny * nz;
}

template<typename T>
void MultiUsplineSetter<T>::storeOrbitalGrid(const UniformSpline_3d_d& source_spline, int i)
{
  const size_t block_rank  = blockForIndex(i);
  const size_t block_local_index = static_cast<size_t>(i) - target_splines_.getBlockStarts()[block_rank];

  if (!stage_enabled_)
  {
    writeSplineDirect(source_spline, block_rank, block_local_index);
    return;
  }

  const auto& block   = target_splines_.blockAt(block_rank);
  const size_t anchor_points = paddedGridCount(block);
  if (!isStagingEligible(block, anchor_points) || !isSourceContiguous(source_spline, block, anchor_points))
  {
    flush();
    writeSplineDirect(source_spline, block_rank, block_local_index);
    return;
  }

  if (pending_count_ > 0 && (block_rank != pending_block_ || block_local_index != pending_start_ + pending_count_))
    flush();

  if (pending_count_ == 0)
  {
    pending_block_              = block_rank;
    pending_start_              = block_local_index;
    const size_t buf_size_needed = anchor_points * stage_width_;
    if (stage_buf_.size() < buf_size_needed)
      stage_buf_.resize(buf_size_needed);
  }

  std::copy_n(source_spline.param_vec, anchor_points, stage_buf_.data() + pending_count_ * anchor_points);
  ++pending_count_;
  ++queued_total_;

  if (pending_count_ == stage_width_)
    flush();
}

template class MultiUsplineSetter<float>;
template class MultiUsplineSetter<double>;

}
