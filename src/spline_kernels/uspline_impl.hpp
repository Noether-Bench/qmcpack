

#ifndef SIMLIB_USPLINE_IMPL_H
#define SIMLIB_USPLINE_IMPL_H

#include "CPU/VECTORIZED/algorithm.hpp"
#include "uspline/multi_uniform_spline.h"
#include "uspline/multi_uniform_spline_copy.h"

namespace simlib
{
namespace uspline
{


template<typename VT, typename IT>
UniformSpline_3d_d* make_uniform_3d_d(VT& start, VT& end, IT& ng, IT& half_grid_flags)
{
  UniformAxis x_axis, y_axis, z_axis;
  BoundarySpec_d xBC, yBC, zBC;
  x_axis.start = start[0];
  x_axis.end   = end[0];
  x_axis.num   = ng[0];
  y_axis.start = start[1];
  y_axis.end   = end[1];
  y_axis.num   = ng[1];
  z_axis.start = start[2];
  z_axis.end   = end[2];
  z_axis.num   = ng[2];
  xBC.left_kind = xBC.rBoundCode = (half_grid_flags[0]) ? SIGN_FLIP_PERIODIC : CYCLIC;
  yBC.left_kind = yBC.rBoundCode = (half_grid_flags[1]) ? SIGN_FLIP_PERIODIC : CYCLIC;
  zBC.left_kind = zBC.rBoundCode = (half_grid_flags[2]) ? SIGN_FLIP_PERIODIC : CYCLIC;

  return make_uniform_3d_d(x_axis, y_axis, z_axis, xBC, yBC, zBC, NULL);
}

inline void rebuild_state(UniformSpline_3d_d* s, double* restrict data) { refit_uniform_3d_d(s, data); }

template<typename T>
UniformSpline_1d_d* make_uniform_1d_d(const T start,
                                    const T end,
                                    const int spline_npoints,
                                    double* source_values,
                                    bool use_flat_bc)
{
  BoundarySpec_d bc;
  if (use_flat_bc)
    bc.left_kind = CLAMPED;
  else
    bc.left_kind = ZERO_CURVATURE;
  bc.rBoundCode = ZERO_CURVATURE;
  UniformAxis bin_counts;
  bin_counts.start = start;
  bin_counts.end   = end;
  bin_counts.num   = spline_npoints;
  return make_uniform_1d_d(bin_counts, bc, source_values);
}

template<typename SplineTable>
inline void destroy(SplineTable* restrict& spline)
{
  if (spline != NULL)
  {
    if (spline->param_vec != NULL)
      free(spline->param_vec);
    free(spline);
    spline = NULL;
  }
}

inline void set(multi_UniformSpline_1d_d* spline, int i, UniformSpline_1d_d* spline_in, const int offset, const int N)
{ copy_UniformSpline_1d_d(spline, i, spline_in, offset, N); }

inline void set(multi_UniformSpline_1d_s* spline, int i, UniformSpline_1d_d* spline_in, const int offset, const int N)
{ copy_UniformSpline_1d_d_s(spline, i, spline_in, offset, N); }

inline multi_UniformSpline_1d_d* create(multi_UniformSpline_1d_d* s, UniformAxis& bin_counts, BoundarySpec_d& bc, int aligned_spline_count)
{
  multi_UniformSpline_1d_d* zeroed_spline = create_multi_UniformSpline_1d_d(bin_counts, bc, aligned_spline_count);
  std::fill(zeroed_spline->param_vec, zeroed_spline->param_vec + zeroed_spline->coef_count, 0.0);
  return zeroed_spline;
}

inline multi_UniformSpline_1d_s* create(multi_UniformSpline_1d_s* s, UniformAxis& bin_counts, BoundarySpec_s& bc, int aligned_spline_count)
{
  multi_UniformSpline_1d_s* zeroed_spline = create_multi_UniformSpline_1d_s(bin_counts, bc, aligned_spline_count);
  std::fill(zeroed_spline->param_vec, zeroed_spline->param_vec + zeroed_spline->coef_count, 0.0f);
  return zeroed_spline;
}

}
}
#endif
