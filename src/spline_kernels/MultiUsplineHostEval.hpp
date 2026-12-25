#ifndef SIMLIB_MULTI_USPLINE_HOST_EVAL_H
#define SIMLIB_MULTI_USPLINE_HOST_EVAL_H

namespace spline_kernels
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

  locateCellFraction<ST, T>(spline_m, x, y, z, ix, iy, iz, a, b, c);

  const intptr_t xs = spline_m->x_pitch;
  const intptr_t ys = spline_m->y_coef_stride;
  const intptr_t zs = spline_m->z_step;

  constexpr T zero(0);
  const int aligned_spline_count = last - first;
  std::fill(out_values, out_values + aligned_spline_count, zero);

  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
    {
      const T weight00               = a[i] * b[j];
      const ST* restrict param_vec    = spline_m->param_vec + ((ix + i) * xs + (iy + j) * ys + iz * zs) + first;
      const ST* restrict coefs_z1  = param_vec + zs;
      const ST* restrict coefs_z2 = param_vec + 2 * zs;
      const ST* restrict coefs_z3 = param_vec + 3 * zs;
#pragma omp simd aligned(param_vec, coefs_z1, coefs_z2, coefs_z3, out_values : MC_SIMD_ALIGNMENT)
      for (int n = 0; n < aligned_spline_count; n++)
        out_values[n] += weight00 * (c[0] * param_vec[n] + c[1] * coefs_z1[n] + c[2] * coefs_z2[n] + c[3] * coefs_z3[n]);
    }
}

}

namespace spline_kernels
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

  locateCellFraction<ST, T>(spline_m, x, y, z, ix, iy, iz, a, b, c, da, db, dc, d2a, d2b, d2c);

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

  std::fill(out_values, out_values + aligned_spline_count, T());
  std::fill(gx, gx + aligned_spline_count, T());
  std::fill(gy, gy + aligned_spline_count, T());
  std::fill(gz, gz + aligned_spline_count, T());
  std::fill(lx, lx + aligned_spline_count, T());
  std::fill(ly, ly + aligned_spline_count, T());
  std::fill(lz, lz + aligned_spline_count, T());

  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
    {
      const T weight20 = d2a[i] * b[j];
      const T weight10 = da[i] * b[j];
      const T weight00 = a[i] * b[j];
      const T weight01 = a[i] * db[j];
      const T weight02 = a[i] * d2b[j];

      const ST* restrict param_vec    = spline_m->param_vec + ((ix + i) * xs + (iy + j) * ys + iz * zs) + first;
      const ST* restrict coefs_z1  = param_vec + zs;
      const ST* restrict coefs_z2 = param_vec + 2 * zs;
      const ST* restrict coefs_z3 = param_vec + 3 * zs;

#pragma omp simd aligned(param_vec, coefs_z1, coefs_z2, coefs_z3, gx, gy, gz, lx, ly, lz, out_values : MC_SIMD_ALIGNMENT)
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

#pragma omp simd aligned(gx, gy, gz, lx : MC_SIMD_ALIGNMENT)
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

  locateCellFraction<ST, T>(spline_m, x, y, z, ix, iy, iz, a, b, c, da, db, dc, d2a, d2b, d2c);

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

  std::fill(out_values, out_values + aligned_spline_count, T());
  std::fill(gx, gx + aligned_spline_count, T());
  std::fill(gy, gy + aligned_spline_count, T());
  std::fill(gz, gz + aligned_spline_count, T());
  std::fill(hxx, hxx + aligned_spline_count, T());
  std::fill(hxy, hxy + aligned_spline_count, T());
  std::fill(hxz, hxz + aligned_spline_count, T());
  std::fill(hyy, hyy + aligned_spline_count, T());
  std::fill(hyz, hyz + aligned_spline_count, T());
  std::fill(hzz, hzz + aligned_spline_count, T());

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

#pragma omp simd aligned(param_vec, coefs_z1, coefs_z2, coefs_z3, gx, gy, gz, hxx, hxy, hxz, hyy, hyz, hzz, \
                             out_values : MC_SIMD_ALIGNMENT)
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

#pragma omp simd aligned(gx, gy, gz, hxx, hxy, hxz, hyy, hyz, hzz : MC_SIMD_ALIGNMENT)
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

}

namespace spline_kernels
{
template<typename ST, typename T>
inline void evaluate_vdhdh_impl(const typename simlib::spline_storage_traits<ST, 3>::SplineTable* restrict spline_m,
                                T x,
                                T y,
                                T z,
                                T* restrict out_values,
                                T* restrict particle_gradient,
                                T* restrict pair_hessian,
                                T* restrict hess_grad,
                                size_t output_start_index,
                                int first,
                                int last)
{
  int ix, iy, iz;
  T tx, ty, tz;
  T a[4], b[4], c[4];
  T da[4], db[4], dc[4];
  T d2a[4], d2b[4], d2c[4];
  T d3a[4], d3b[4], d3c[4];

  x -= spline_m->x_axis.start;
  y -= spline_m->y_axis.start;
  z -= spline_m->z_axis.start;
  simlib::splitSplinePosition(ix, tx, x * spline_m->x_axis.inv_step, spline_m->x_axis.num - 1);
  simlib::splitSplinePosition(iy, ty, y * spline_m->y_axis.inv_step, spline_m->y_axis.num - 1);
  simlib::splitSplinePosition(iz, tz, z * spline_m->z_axis.inv_step, spline_m->z_axis.num - 1);

  UsplineBasis<T>::compute_basis_weights(a, da, d2a, d3a, tx);
  UsplineBasis<T>::compute_basis_weights(b, db, d2b, d3b, ty);
  UsplineBasis<T>::compute_basis_weights(c, dc, d2c, d3c, tz);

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

  T* restrict third_xxx = hess_grad;
  T* restrict third_xxy = hess_grad + output_start_index;
  T* restrict third_xxz = hess_grad + 2 * output_start_index;
  T* restrict third_xyy = hess_grad + 3 * output_start_index;
  T* restrict third_xyz = hess_grad + 4 * output_start_index;
  T* restrict third_xzz = hess_grad + 5 * output_start_index;
  T* restrict third_yyy = hess_grad + 6 * output_start_index;
  T* restrict third_yyz = hess_grad + 7 * output_start_index;
  T* restrict third_yzz = hess_grad + 8 * output_start_index;
  T* restrict third_zzz = hess_grad + 9 * output_start_index;

  std::fill(out_values, out_values + aligned_spline_count, T());
  std::fill(gx, gx + aligned_spline_count, T());
  std::fill(gy, gy + aligned_spline_count, T());
  std::fill(gz, gz + aligned_spline_count, T());
  std::fill(hxx, hxx + aligned_spline_count, T());
  std::fill(hxy, hxy + aligned_spline_count, T());
  std::fill(hxz, hxz + aligned_spline_count, T());
  std::fill(hyy, hyy + aligned_spline_count, T());
  std::fill(hyz, hyz + aligned_spline_count, T());
  std::fill(hzz, hzz + aligned_spline_count, T());

  std::fill(third_xxx, third_xxx + aligned_spline_count, T());
  std::fill(third_xxy, third_xxy + aligned_spline_count, T());
  std::fill(third_xxz, third_xxz + aligned_spline_count, T());
  std::fill(third_xyy, third_xyy + aligned_spline_count, T());
  std::fill(third_xyz, third_xyz + aligned_spline_count, T());
  std::fill(third_xzz, third_xzz + aligned_spline_count, T());
  std::fill(third_yyy, third_yyy + aligned_spline_count, T());
  std::fill(third_yyz, third_yyz + aligned_spline_count, T());
  std::fill(third_yzz, third_yzz + aligned_spline_count, T());
  std::fill(third_zzz, third_zzz + aligned_spline_count, T());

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

      const T weight30 = d3a[i] * b[j];
      const T weight21 = d2a[i] * db[j];
      const T weight12 = da[i] * d2b[j];
      const T weight03 = a[i] * d3b[j];


#pragma omp simd aligned(param_vec, coefs_z1, coefs_z2, coefs_z3, gx, gy, gz, hxx, hxy, hxz, hyy, hyz, hzz, third_xxx, third_xxy, \
                             third_xxz, third_xyy, third_xyz, third_xzz, third_yyy, third_yyz, third_yzz, third_zzz,                           \
                             out_values : MC_SIMD_ALIGNMENT)
      for (int n = 0; n < aligned_spline_count; n++)
      {
        T coef_z0    = param_vec[n];
        T coef_z1  = coefs_z1[n];
        T coef_z2 = coefs_z2[n];
        T coef_z3 = coefs_z3[n];

        T zcontract0 = c[0] * coef_z0 + c[1] * coef_z1 + c[2] * coef_z2 + c[3] * coef_z3;
        T zcontract1 = dc[0] * coef_z0 + dc[1] * coef_z1 + dc[2] * coef_z2 + dc[3] * coef_z3;
        T zcontract2 = d2c[0] * coef_z0 + d2c[1] * coef_z1 + d2c[2] * coef_z2 + d2c[3] * coef_z3;
        T zcontract3 = d3c[0] * coef_z0 + d3c[1] * coef_z1 + d3c[2] * coef_z2 + d3c[3] * coef_z3;

        third_xxx[n] += weight30 * zcontract0;
        third_xxy[n] += weight21 * zcontract0;
        third_xxz[n] += weight20 * zcontract1;
        third_xyy[n] += weight12 * zcontract0;
        third_xyz[n] += weight11 * zcontract1;
        third_xzz[n] += weight10 * zcontract2;
        third_yyy[n] += weight03 * zcontract0;
        third_yyz[n] += weight02 * zcontract1;
        third_yzz[n] += weight01 * zcontract2;
        third_zzz[n] += weight00 * zcontract3;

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

  const T inv_delta_xxx = invSpacingX * invSpacingX * invSpacingX;
  const T inv_delta_xxy = invSpacingX * invSpacingX * inv_delta_y;
  const T inv_delta_xxz = invSpacingX * invSpacingX * inv_delta_z;
  const T inv_delta_xyy = invSpacingX * inv_delta_y * inv_delta_y;
  const T inv_delta_xyz = invSpacingX * inv_delta_y * inv_delta_z;
  const T inv_delta_xzz = invSpacingX * inv_delta_z * inv_delta_z;
  const T inv_delta_yyy = inv_delta_y * inv_delta_y * inv_delta_y;
  const T inv_delta_yyz = inv_delta_y * inv_delta_y * inv_delta_z;
  const T inv_delta_yzz = inv_delta_y * inv_delta_z * inv_delta_z;
  const T inv_delta_zzz = inv_delta_z * inv_delta_z * inv_delta_z;

#pragma omp simd aligned(gx, gy, gz, hxx, hxy, hxz, hyy, hyz, hzz, third_xxx, third_xxy, third_xxz, third_xyy, third_xyz, third_xzz, \
                             third_yyy, third_yyz, third_yzz, third_zzz : MC_SIMD_ALIGNMENT)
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

    third_xxx[n] *= inv_delta_xxx;
    third_xxy[n] *= inv_delta_xxy;
    third_xxz[n] *= inv_delta_xxz;
    third_xyy[n] *= inv_delta_xyy;
    third_xyz[n] *= inv_delta_xyz;
    third_xzz[n] *= inv_delta_xzz;
    third_yyy[n] *= inv_delta_yyy;
    third_yyz[n] *= inv_delta_yyz;
    third_yzz[n] *= inv_delta_yzz;
    third_zzz[n] *= inv_delta_zzz;
  }
}

}

#endif
