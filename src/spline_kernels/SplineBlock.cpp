

#include "SplineBlock.hpp"

namespace simlib
{
template<typename T>
SplineBlock<T>::~SplineBlock()
{
  for (auto spline_m : ParentTable::spline_blocks)
  {
    buffer_allocator.deallocate(spline_m->param_vec, spline_m->coef_count);
    delete spline_m;
  }
}

template class SplineBlock<float>;
template class SplineBlock<double>;
}
