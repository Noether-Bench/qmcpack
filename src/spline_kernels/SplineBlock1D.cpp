

#include "SplineBlock1D.hpp"

namespace simlib
{

template<typename T>
inline void SplineBlock1D<T>::interpolate_value_impl(T x, T* restrict out_values) const
{
  x -= spline_m->x_axis.start;
  T tx;
  int ix;
  simlib::splitSplinePosition(ix, tx, x * spline_m->x_axis.inv_step, spline_m->x_axis.num - 2);

  T a[4];
  spline_kernels::UsplineBasis<T>::compute_basis_weights(a, tx);

  const intptr_t xs = spline_m->x_pitch;

  const T* restrict knot_row0 = spline_m->param_vec + ((ix)*xs);
  const T* restrict knot_row1 = spline_m->param_vec + ((ix + 1) * xs);
  const T* restrict knot_row2 = spline_m->param_vec + ((ix + 2) * xs);
  const T* restrict knot_row3 = spline_m->param_vec + ((ix + 3) * xs);

#pragma omp simd aligned(out_values, knot_row0, knot_row1, knot_row2, knot_row3 : MC_SIMD_ALIGNMENT)
  for (int n = 0; n < spline_m->aligned_spline_count; n++)
    out_values[n] = a[0] * knot_row0[n] + a[1] * knot_row1[n] + a[2] * knot_row2[n] + a[3] * knot_row3[n];
}

template<typename T>
inline void SplineBlock1D<T>::evaluate_vdl_impl(T x, T* restrict out_values, T* restrict particle_gradient, T* restrict laplacian_values) const
{
  x -= spline_m->x_axis.start;
  T tx;
  int ix;
  simlib::splitSplinePosition(ix, tx, x * spline_m->x_axis.inv_step, spline_m->x_axis.num - 2);

  T a[4], da[4], d2a[4];
  spline_kernels::UsplineBasis<T>::compute_basis_weights(a, da, d2a, tx);

  const intptr_t xs = spline_m->x_pitch;
  const T invSpacingX     = spline_m->x_axis.inv_step;

  const T* restrict knot_row0 = spline_m->param_vec + ((ix)*xs);
  const T* restrict knot_row1 = spline_m->param_vec + ((ix + 1) * xs);
  const T* restrict knot_row2 = spline_m->param_vec + ((ix + 2) * xs);
  const T* restrict knot_row3 = spline_m->param_vec + ((ix + 3) * xs);

#pragma omp simd aligned(out_values, particle_gradient, laplacian_values, knot_row0, knot_row1, knot_row2, knot_row3 : MC_SIMD_ALIGNMENT)
  for (int n = 0; n < spline_m->aligned_spline_count; n++)
  {
    const T knot_value_0 = knot_row0[n];
    const T knot_value_1 = knot_row1[n];
    const T knot_value_2 = knot_row2[n];
    const T knot_value_3 = knot_row3[n];
    out_values[n]        = a[0] * knot_value_0 + a[1] * knot_value_1 + a[2] * knot_value_2 + a[3] * knot_value_3;
    particle_gradient[n]       = (da[0] * knot_value_0 + da[1] * knot_value_1 + da[2] * knot_value_2 + da[3] * knot_value_3) * invSpacingX;
    laplacian_values[n]        = (d2a[0] * knot_value_0 + d2a[1] * knot_value_1 + d2a[2] * knot_value_2 + d2a[3] * knot_value_3) * invSpacingX * invSpacingX;
  }
}

template class SplineBlock1D<float>;
template class SplineBlock1D<double>;
}
