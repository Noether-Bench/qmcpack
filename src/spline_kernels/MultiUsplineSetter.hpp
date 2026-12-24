#ifndef SIMLIB_MULTI_USPLINE_SETTER_HPP
#define SIMLIB_MULTI_USPLINE_SETTER_HPP

#include <cstddef>
#include <vector>
#include "spline_kernels/SplineBlockBase.hpp"

namespace simlib
{

template<typename T>
class MultiUsplineSetter
{
public:
  static constexpr size_t default_stage_width = 8;
  static constexpr size_t default_min_z_step = 64;
  static constexpr size_t default_stage_byte_limit = 64 * 1024 * 1024;

  explicit MultiUsplineSetter(SplineBlockBase<T>& grid_store);

  MultiUsplineSetter(SplineBlockBase<T>& grid_store,
                     size_t expected_spline_count,
                     size_t items_per_batch        = default_stage_width,
                     size_t stage_byte_limit = default_stage_byte_limit);

  MultiUsplineSetter(const MultiUsplineSetter&)            = delete;
  MultiUsplineSetter& operator=(const MultiUsplineSetter&) = delete;

  ~MultiUsplineSetter();

  void storeOrbitalGrid(const UniformSpline_3d_d& source_spline, int i);

  size_t queuedSplineCount() const { return queued_total_; }

private:
  using SplineTable = typename spline_storage_traits<T, 3>::SplineTable;

  void flush();

  static size_t paddedGridCount(const SplineTable& block);

  static bool isSourceContiguous(const UniformSpline_3d_d& source_spline, const SplineTable& block, size_t anchor_points);

  bool isStagingEligible(const SplineTable& block, size_t anchor_points) const;

  size_t blockForIndex(int i) const;

  void writeSplineDirect(const UniformSpline_3d_d& source_spline, size_t block_rank, size_t block_local_index);

  SplineBlockBase<T>& target_splines_;
  const size_t stage_width_;
  const size_t stage_byte_limit_;
  const bool stage_enabled_;

  std::vector<T> stage_buf_;
  size_t pending_block_ = 0;
  size_t pending_start_ = 0;
  size_t pending_count_ = 0;
  size_t queued_total_ = 0;
};

extern template class MultiUsplineSetter<float>;
extern template class MultiUsplineSetter<double>;

}

#endif
