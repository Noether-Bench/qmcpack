#ifndef SIMLIB_MULTI_USPLINE_OFFLOAD_EVAL_H
#define SIMLIB_MULTI_USPLINE_OFFLOAD_EVAL_H

#include "OmpDevice/DeviceIntrinsics.hpp"
#include "spline_kernels/UsplineBasis.hpp"
#include "spline_kernels/MultiUsplineEval_helper.hpp"

namespace spline_offload_kernels
{
template<typename ST, typename T>
inline void interpolate_value_impl(const typename simlib::spline_storage_traits<ST, 3>::SplineTable* restrict spline_m,
                            T x,
                            T y,
                            T z,
                            T* restrict out_values,
                            int first,
                            int last)
{
  int ix, iy, iz;
  T a[4], b[4], c[4];

  spline_kernels::locateCellFraction<ST, T>(spline_m, x, y, z, ix, iy, iz, a, b, c);

  const intptr_t xs = spline_m->x_pitch;
  const intptr_t ys = spline_m->y_coef_stride;
  const intptr_t zs = spline_m->z_step;

  const int aligned_spline_count = last - first;
  OffloadStd::fill_n(out_values, aligned_spline_count, T());

  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
    {
      const T weight00               = a[i] * b[j];
      const ST* restrict param_vec    = spline_m->param_vec + ((ix + i) * xs + (iy + j) * ys + iz * zs) + first;
      const ST* restrict coefs_z1  = param_vec + zs;
      const ST* restrict coefs_z2 = param_vec + 2 * zs;
      const ST* restrict coefs_z3 = param_vec + 3 * zs;
#pragma omp for
      for (int n = 0; n < aligned_spline_count; n++)
        out_values[n] += weight00 * (c[0] * param_vec[n] + c[1] * coefs_z1[n] + c[2] * coefs_z2[n] + c[3] * coefs_z3[n]);
    }
}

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

/// Sum of the four spline values zs apart along z, weighted by the z factors w, in the wider of the two precisions.
template<typename ST, typename T>
inline auto contract_z(const ST* restrict zline, intptr_t zs, const T w[4])
{
  return w[0] * zline[0] + w[1] * zline[zs] + w[2] * zline[zs * 2] + w[3] * zline[zs * 3];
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

  const ST* restrict spline_column = spline_coefs + stencil.iz * zs + index;

  T val = T();
  for (int i = 0; i < 4; i++)
  {
    const ST* restrict x_plane = spline_column + (stencil.ix + i) * xs;
    for (int j = 0; j < 4; j++)
      val += stencil.a[i] * stencil.b[j] * contract_z(x_plane + (stencil.iy + j) * ys, zs, stencil.c);
  }
  *out_values = val;
}

}

namespace spline_offload_kernels
{
template<typename ST, typename T>
inline void evaluate_vdl_impl(const typename simlib::spline_storage_traits<ST, 3>::SplineTable* restrict spline_m,
                              T x,
                              T y,
                              T z,
                              T* restrict out_values,
                              T* restrict particle_gradient,
                              T* restrict laplacian_values,
                              size_t output_start_index,
                              int first,
                              int last)
{
  int ix, iy, iz;
  T a[4], b[4], c[4], da[4], db[4], dc[4], d2a[4], d2b[4], d2c[4];

  spline_kernels::locateCellFraction<ST, T>(spline_m, x, y, z, ix, iy, iz, a, b, c, da, db, dc, d2a, d2b, d2c);

  const intptr_t xs = spline_m->x_pitch;
  const intptr_t ys = spline_m->y_coef_stride;
  const intptr_t zs = spline_m->z_step;

  const int aligned_spline_count = last - first;

  T* restrict gx = particle_gradient;
  T* restrict gy = particle_gradient + output_start_index;
  T* restrict gz = particle_gradient + 2 * output_start_index;
  T* restrict lx = laplacian_values;
  T* restrict ly = laplacian_values + output_start_index;
  T* restrict lz = laplacian_values + 2 * output_start_index;

  OffloadStd::fill_n(out_values, aligned_spline_count, T());
  OffloadStd::fill_n(gx, aligned_spline_count, T());
  OffloadStd::fill_n(gy, aligned_spline_count, T());
  OffloadStd::fill_n(gz, aligned_spline_count, T());
  OffloadStd::fill_n(lx, aligned_spline_count, T());
  OffloadStd::fill_n(ly, aligned_spline_count, T());
  OffloadStd::fill_n(lz, aligned_spline_count, T());

  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
    {
      const T weight20 = d2a[i] * b[j];
      const T weight10 = da[i] * b[j];
      const T weight00 = a[i] * b[j];
      const T weight11 = da[i] * db[j];
      const T weight01 = a[i] * db[j];
      const T weight02 = a[i] * d2b[j];

      const ST* restrict param_vec    = spline_m->param_vec + ((ix + i) * xs + (iy + j) * ys + iz * zs) + first;
      const ST* restrict coefs_z1  = param_vec + zs;
      const ST* restrict coefs_z2 = param_vec + 2 * zs;
      const ST* restrict coefs_z3 = param_vec + 3 * zs;

#pragma omp for
      for (int n = 0; n < aligned_spline_count; n++)
      {
        const T coef_z0    = param_vec[n];
        const T coef_z1  = coefs_z1[n];
        const T coef_z2 = coefs_z2[n];
        const T coef_z3 = coefs_z3[n];

        T zcontract0 = c[0] * coef_z0 + c[1] * coef_z1 + c[2] * coef_z2 + c[3] * coef_z3;
        T zcontract1 = dc[0] * coef_z0 + dc[1] * coef_z1 + dc[2] * coef_z2 + dc[3] * coef_z3;
        T zcontract2 = d2c[0] * coef_z0 + d2c[1] * coef_z1 + d2c[2] * coef_z2 + d2c[3] * coef_z3;
        gx[n] += weight10 * zcontract0;
        gy[n] += weight01 * zcontract0;
        gz[n] += weight00 * zcontract1;
        lx[n] += weight20 * zcontract0;
        ly[n] += weight02 * zcontract0;
        lz[n] += weight00 * zcontract2;
        out_values[n] += weight00 * zcontract0;
      }
    }

  const T invSpacingX = spline_m->x_axis.inv_step;
  const T inv_delta_y = spline_m->y_axis.inv_step;
  const T inv_delta_z = spline_m->z_axis.inv_step;

  const T inv_delta_x_sq = invSpacingX * invSpacingX;
  const T inv_delta_y_sq = inv_delta_y * inv_delta_y;
  const T inv_delta_z_sq = inv_delta_z * inv_delta_z;

#pragma omp for
  for (int n = 0; n < aligned_spline_count; n++)
  {
    gx[n] *= invSpacingX;
    gy[n] *= inv_delta_y;
    gz[n] *= inv_delta_z;
    lx[n] = lx[n] * inv_delta_x_sq + ly[n] * inv_delta_y_sq + lz[n] * inv_delta_z_sq;
  }
}

template<typename ST, typename T>
inline void evaluate_vdh_impl(const typename simlib::spline_storage_traits<ST, 3>::SplineTable* restrict spline_m,
                              T x,
                              T y,
                              T z,
                              T* restrict out_values,
                              T* restrict particle_gradient,
                              T* restrict pair_hessian,
                              size_t output_start_index,
                              int first,
                              int last)
{
  int ix, iy, iz;
  T a[4], b[4], c[4], da[4], db[4], dc[4], d2a[4], d2b[4], d2c[4];

  spline_kernels::locateCellFraction<ST, T>(spline_m, x, y, z, ix, iy, iz, a, b, c, da, db, dc, d2a, d2b, d2c);

  const intptr_t xs = spline_m->x_pitch;
  const intptr_t ys = spline_m->y_coef_stride;
  const intptr_t zs = spline_m->z_step;

  const int aligned_spline_count = last - first;

  T* restrict gx = particle_gradient;
  T* restrict gy = particle_gradient + output_start_index;
  T* restrict gz = particle_gradient + 2 * output_start_index;

  T* restrict hxx = pair_hessian;
  T* restrict hxy = pair_hessian + output_start_index;
  T* restrict hxz = pair_hessian + 2 * output_start_index;
  T* restrict hyy = pair_hessian + 3 * output_start_index;
  T* restrict hyz = pair_hessian + 4 * output_start_index;
  T* restrict hzz = pair_hessian + 5 * output_start_index;

  OffloadStd::fill_n(out_values, aligned_spline_count, T());
  OffloadStd::fill_n(gx, aligned_spline_count, T());
  OffloadStd::fill_n(gy, aligned_spline_count, T());
  OffloadStd::fill_n(gz, aligned_spline_count, T());
  OffloadStd::fill_n(hxx, aligned_spline_count, T());
  OffloadStd::fill_n(hxy, aligned_spline_count, T());
  OffloadStd::fill_n(hxz, aligned_spline_count, T());
  OffloadStd::fill_n(hyy, aligned_spline_count, T());
  OffloadStd::fill_n(hyz, aligned_spline_count, T());
  OffloadStd::fill_n(hzz, aligned_spline_count, T());

  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
    {
      const ST* restrict param_vec    = spline_m->param_vec + ((ix + i) * xs + (iy + j) * ys + iz * zs) + first;
      const ST* restrict coefs_z1  = param_vec + zs;
      const ST* restrict coefs_z2 = param_vec + 2 * zs;
      const ST* restrict coefs_z3 = param_vec + 3 * zs;

      const T weight20 = d2a[i] * b[j];
      const T weight10 = da[i] * b[j];
      const T weight00 = a[i] * b[j];
      const T weight11 = da[i] * db[j];
      const T weight01 = a[i] * db[j];
      const T weight02 = a[i] * d2b[j];

#pragma omp for
      for (int n = 0; n < aligned_spline_count; n++)
      {
        T coef_z0    = param_vec[n];
        T coef_z1  = coefs_z1[n];
        T coef_z2 = coefs_z2[n];
        T coef_z3 = coefs_z3[n];

        T zcontract0 = c[0] * coef_z0 + c[1] * coef_z1 + c[2] * coef_z2 + c[3] * coef_z3;
        T zcontract1 = dc[0] * coef_z0 + dc[1] * coef_z1 + dc[2] * coef_z2 + dc[3] * coef_z3;
        T zcontract2 = d2c[0] * coef_z0 + d2c[1] * coef_z1 + d2c[2] * coef_z2 + d2c[3] * coef_z3;

        hxx[n] += weight20 * zcontract0;
        hxy[n] += weight11 * zcontract0;
        hxz[n] += weight10 * zcontract1;
        hyy[n] += weight02 * zcontract0;
        hyz[n] += weight01 * zcontract1;
        hzz[n] += weight00 * zcontract2;
        gx[n] += weight10 * zcontract0;
        gy[n] += weight01 * zcontract0;
        gz[n] += weight00 * zcontract1;
        out_values[n] += weight00 * zcontract0;
      }
    }

  const T invSpacingX = spline_m->x_axis.inv_step;
  const T inv_delta_y = spline_m->y_axis.inv_step;
  const T inv_delta_z = spline_m->z_axis.inv_step;
  const T dxx   = invSpacingX * invSpacingX;
  const T dyy   = inv_delta_y * inv_delta_y;
  const T dzz   = inv_delta_z * inv_delta_z;
  const T dxy   = invSpacingX * inv_delta_y;
  const T dxz   = invSpacingX * inv_delta_z;
  const T dyz   = inv_delta_y * inv_delta_z;

#pragma omp for
  for (int n = 0; n < aligned_spline_count; n++)
  {
    gx[n] *= invSpacingX;
    gy[n] *= inv_delta_y;
    gz[n] *= inv_delta_z;
    hxx[n] *= dxx;
    hyy[n] *= dyy;
    hzz[n] *= dzz;
    hxy[n] *= dxy;
    hxz[n] *= dxz;
    hyz[n] *= dyz;
  }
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
      const ST* restrict param_vec = spline_coefs + ((stencil.ix + i) * xs + (stencil.iy + j) * ys + stencil.iz * zs);
      T zvals[4];
      for (int k = 0; k < 4; k++)
        zvals[k] = param_vec[index + k * zs];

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
  store(1, sum[4] * invSpacingX * invSpacingX);
  store(2, sum[7] * inv_delta_y * inv_delta_y);
  store(3, sum[9] * inv_delta_z * inv_delta_z);
  store(4, sum[5] * invSpacingX * inv_delta_y);
  store(5, sum[6] * invSpacingX * inv_delta_z);
  store(6, sum[8] * inv_delta_y * inv_delta_z);
  store(7, sum[1] * invSpacingX);
  store(8, sum[2] * inv_delta_y);
  store(9, sum[3] * inv_delta_z);
}

}

#endif
