#ifndef SIMLIB_MULTI_USPLINE_HPP
#define SIMLIB_MULTI_USPLINE_HPP

#include "SplineBlockBase.hpp"
#include "CPU/VECTORIZED/simd_default_allocator.hpp"

namespace simlib
{
template<typename T>
class SplineBlock : public SplineBlockBase<T>
{
private:
  using ParentTable  = SplineBlockBase<T>;
  using MemPolicy = simd_default_allocator<T>;
  MemPolicy buffer_allocator;

public:
  template<typename BCT>
  SplineBlock(const UniformAxis bin_counts[3], const BCT& bc, size_t aligned_spline_count) : ParentTable({0, aligned_spline_count})
  {
    ParentTable::spline_blocks.resize(1, nullptr);
    auto* spline_m         = new typename ParentTable::SplineTable;
    ParentTable::spline_blocks[0] = spline_m;
    ParentTable::configureSpline(*spline_m, bin_counts[0], bin_counts[1], bin_counts[2], ParentTable::buildEdgeConditions(bc).data(), aligned_spline_count,
                      paddedElemCount<T, MemPolicy::alignment>(aligned_spline_count));
    spline_m->param_vec = buffer_allocator.allocate(spline_m->coef_count);
  }

  ~SplineBlock() override;
};

extern template class SplineBlock<float>;
extern template class SplineBlock<double>;
}

#endif
