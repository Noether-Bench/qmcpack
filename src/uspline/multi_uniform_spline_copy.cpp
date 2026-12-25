
#include "multi_uniform_spline_create.h"
#include "multi_uniform_spline_copy.h"
#include "spline_build.h"

void copy_UniformSpline_1d_d(multi_UniformSpline_1d_d* dest_spline, int i, const UniformSpline_1d_d* source_spline, const int offset, const int N)
{
  for (int ix = 0; ix < N; ++ix)
  {
    intptr_t out      = ix * dest_spline->x_pitch + i;
    intptr_t in       = ix + offset;
    dest_spline->param_vec[out] = source_spline->param_vec[in];
  }
}

void copy_UniformSpline_1d_d_s(multi_UniformSpline_1d_s* dest_spline, int i, const UniformSpline_1d_d* source_spline, const int offset, const int N)
{
  for (int ix = 0; ix < N; ++ix)
  {
    intptr_t out      = ix * dest_spline->x_pitch + i;
    intptr_t in       = ix + offset;
    dest_spline->param_vec[out] = static_cast<float>(source_spline->param_vec[in]);
  }
}
