#ifndef SIMLIB_MULTI_USPLINE_OFFLOAD_EVAL_H
#define SIMLIB_MULTI_USPLINE_OFFLOAD_EVAL_H

#include "OmpDevice/DeviceIntrinsics.hpp"
#include "spline_kernels/UsplineBasis.hpp"
#include "spline_kernels/MultiUsplineEval_helper.hpp"

namespace spline_offload_kernels
{
/// Starting knot of the 4x4x4 stencil around one position on each axis, and the B-spline factors along x, y and z.
template<typename T>
struct StencilWeights
{
  int ix, iy, iz;
  T a[4], b[4], c[4];
};

/// As above, with the first and second derivatives of the factors.
template<typename T>
struct StencilWeightsVGH : StencilWeights<T>
{
  T da[4], db[4], dc[4], d2a[4], d2b[4], d2c[4];
};

/// Sum of four values along z, weighted by the z factors w, in the wider of the two precisions.
template<typename ST, typename T>
inline auto contract_z(const ST* restrict zline, const T w[4])
{
  return w[0] * zline[0] + w[1] * zline[1] + w[2] * zline[2] + w[3] * zline[3];
}

/// Four z factors times four spline values along z, summed in order.
template<typename T>
inline T dot4(const T w[4], const T v[4])
{
  return w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
}

template<typename ST, typename T>
inline void interpolate_value_by_index(const typename simlib::spline_storage_traits<ST, 3>::SplineTable* restrict spline_m,
                               const ST* restrict spline_coefs,
                               const StencilWeights<T>& stencil,
                               const int index,
                               T* restrict out_values)
{
  const intptr_t xs = spline_m->x_pitch;
  const intptr_t ys = spline_m->y_coef_stride;
  const intptr_t zs = spline_m->z_step;

  const ST* restrict spline_column = spline_coefs + index * (ys / zs) + stencil.iz;

  T val = T();
  for (int i = 0; i < 4; i++)
  {
    const ST* restrict x_plane = spline_column + (stencil.ix + i) * xs;
    for (int j = 0; j < 4; j++)
      val += stencil.a[i] * stencil.b[j] * contract_z(x_plane + (stencil.iy + j) * ys, stencil.c);
  }
  *out_values = val;
}

template<typename ST, typename T>
inline void interpolate_vdh_by_index(const typename simlib::spline_storage_traits<ST, 3>::SplineTable* restrict spline_m,
                                 const ST* restrict spline_coefs,
                                 const StencilWeightsVGH<T>& stencil,
                                 const int index,
                                 T* restrict out_value_deriv,
                                 const size_t output_start_index)
{
  const intptr_t xs = spline_m->x_pitch;
  const intptr_t ys = spline_m->y_coef_stride;
  const intptr_t zs = spline_m->z_step;

  // z contractions of the 16 columns of the stencil: value, first and second z derivative
  T zcol[3][16];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
    {
      const ST* restrict param_vec = spline_coefs + ((stencil.ix + i) * xs + (stencil.iy + j) * ys + index * (ys / zs) + stencil.iz);
      T zvals[4];
      for (int k = 0; k < 4; k++)
        zvals[k] = param_vec[k];

      const int col = 4 * i + j;
      zcol[0][col]  = dot4(stencil.c, zvals);
      zcol[1][col]  = dot4(stencil.dc, zvals);
      zcol[2][col]  = dot4(stencil.d2c, zvals);
    }

  // value, first derivatives (x, y, z) and Hessian (xx, xy, xz, yy, yz, zz)
  T sum[10] = {};
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
    {
      const T weight20 = stencil.d2a[i] * stencil.b[j];
      const T weight10 = stencil.da[i] * stencil.b[j];
      const T weight00 = stencil.a[i] * stencil.b[j];
      const T weight11 = stencil.da[i] * stencil.db[j];
      const T weight01 = stencil.a[i] * stencil.db[j];
      const T weight02 = stencil.a[i] * stencil.d2b[j];

      const int col = 4 * i + j;
      sum[4] += weight20 * zcol[0][col];
      sum[5] += weight11 * zcol[0][col];
      sum[6] += weight10 * zcol[1][col];
      sum[7] += weight02 * zcol[0][col];
      sum[8] += weight01 * zcol[1][col];
      sum[9] += weight00 * zcol[2][col];
      sum[1] += weight10 * zcol[0][col];
      sum[2] += weight01 * zcol[0][col];
      sum[3] += weight00 * zcol[1][col];
      sum[0] += weight00 * zcol[0][col];
    }

  const T invSpacingX = spline_m->x_axis.inv_step;
  const T inv_delta_y = spline_m->y_axis.inv_step;
  const T inv_delta_z = spline_m->z_axis.inv_step;
  const auto store = [=](int slot, T v) { out_value_deriv[output_start_index * slot] = v; };
  store(0, sum[0]);
  store(1, -sum[4] * invSpacingX * invSpacingX);
  store(2, -sum[7] * inv_delta_y * inv_delta_y);
  store(3, -sum[9] * inv_delta_z * inv_delta_z);
  store(4, -sum[5] * invSpacingX * inv_delta_y);
  store(5, -sum[6] * invSpacingX * inv_delta_z);
  store(6, -sum[8] * inv_delta_y * inv_delta_z);
  store(7, sum[1] * invSpacingX);
  store(8, sum[2] * inv_delta_y);
  store(9, sum[3] * inv_delta_z);
}

}

#endif
