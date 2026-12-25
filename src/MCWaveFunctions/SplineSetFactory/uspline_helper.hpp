#ifndef SIMLIB_USPLINEBUILDER_HELPER_H
#define SIMLIB_USPLINEBUILDER_HELPER_H
#include <array>
#include <complex>
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/CoreArray.h"
#include "CPU/BLAS.hpp"
#include "CPU/math.hpp"

namespace simlib
{
template<typename T>
inline void scatter_to_fft_grid(const Vector<std::complex<T>>& cG,
                        const std::vector<FixedVector<int, 3>>& miller_list,
                        const FixedVector<int, 3>& grid_extent,
                        NdArray<std::complex<T>, 3>& fft_grid)
{
  fft_grid                   = std::complex<T>();
  const std::array<int, 3> upper_bound{(grid_extent[0] - 1) / 2, (grid_extent[1] - 1) / 2, (grid_extent[2] - 1) / 2};
  const std::array<int, 3> lower_bound{upper_bound[0] - grid_extent[0] + 1, upper_bound[1] - grid_extent[1] + 1, upper_bound[2] - grid_extent[2] + 1};
  for (int iG = 0; iG < cG.size(); iG++)
  {
    if (miller_list[iG][0] > upper_bound[0] || miller_list[iG][0] < lower_bound[0] || miller_list[iG][1] > upper_bound[1] ||
        miller_list[iG][1] < lower_bound[1] || miller_list[iG][2] > upper_bound[2] || miller_list[iG][2] < lower_bound[2])
    {
      continue;
    }
    fft_grid((miller_list[iG][0] + grid_extent[0]) % grid_extent[0], (miller_list[iG][1] + grid_extent[1]) % grid_extent[1], (miller_list[iG][2] + grid_extent[2]) % grid_extent[2]) =
        cG[iG];
  }
}

template<typename T, typename T1, typename T2>
inline void rephase_grid_to_real(NdArray<std::complex<T>, 3>& in,
                                 const FixedVector<T2, 3>& k_twist,
                                 NdArray<T1, 3>& out,
                                 T& cos_comp,
                                 T& sin_comp)
{
  const T neg_two_pi = -2.0 * M_PI;
  const int nx   = in.size(0);
  const int ny   = in.size(1);
  const int nz   = in.size(2);
  T inv_nx         = 1.0 / static_cast<T>(nx);
  T inv_ny         = 1.0 / static_cast<T>(ny);
  T inv_nz         = 1.0 / static_cast<T>(nz);

  T real_sq_total = 0.0, imag_sq_total = 0.0, cross_total = 0.0;
#pragma omp parallel for reduction(+ : real_sq_total, imag_sq_total, cross_total)
  for (int ix = 0; ix < nx; ix++)
  {
    T s, c;
    std::complex<T>* restrict src_ptr = in.data() + ix * ny * nz;
    T rux                            = static_cast<T>(ix) * inv_nx * k_twist[0];
    for (int iy = 0; iy < ny; iy++)
    {
      T ruy = static_cast<T>(iy) * inv_ny * k_twist[1];
      for (int iz = 0; iz < nz; iz++)
      {
        T ruz = static_cast<T>(iz) * inv_nz * k_twist[2];
        simlib::sincos(-neg_two_pi * (rux + ruy + ruz), &s, &c);
        std::complex<T> plane_wave_phase(c, s);
        *src_ptr *= plane_wave_phase;
        real_sq_total += src_ptr->real() * src_ptr->real();
        imag_sq_total += src_ptr->imag() * src_ptr->imag();
        cross_total += src_ptr->real() * src_ptr->imag();
        ++src_ptr;
      }
    }
  }

  const T x   = (real_sq_total - imag_sq_total) / cross_total;
  const T y   = 1.0 / std::sqrt(x * x + 4.0);
  const T phs = std::sqrt(0.5 - y);
  cos_comp     = phs;
  sin_comp     = (x < 0) ? std::sqrt(1.0 - phs * phs) : -std::sqrt(1.0 - phs * phs);

#pragma omp parallel for
  for (int ix = 0; ix < nx; ix++)
  {
    const std::complex<T>* restrict src_ptr = in.data() + ix * ny * nz;
    T1* restrict dst_ptr                   = out.data() + ix * ny * nz;
    for (int iy = 0; iy < ny; iy++)
      for (int iz = 0; iz < nz; iz++)
      {
        *dst_ptr = static_cast<T1>(cos_comp * src_ptr->real() - sin_comp * src_ptr->imag());
        ++src_ptr;
        ++dst_ptr;
      }
  }
}

template<typename T, typename T1, typename T2>
inline void rephase_grid_complex(const NdArray<std::complex<T>, 3>& in,
                                 const FixedVector<T2, 3>& k_twist,
                                 NdArray<std::complex<T1>, 3>& out)
{
  const int nx = in.size(0);
  const int ny = in.size(1);
  const int nz = in.size(2);
  T cos_comp, sin_comp;

  extract_twist_phase(in, k_twist, cos_comp, sin_comp);

#pragma omp parallel for
  for (int ix = 0; ix < nx; ++ix)
  {
    const std::complex<T>* restrict src_ptr = in.data() + ix * ny * nz;
    std::complex<T1>* restrict dst_ptr     = out.data() + ix * ny * nz;
    for (int iy = 0; iy < ny; ++iy)
      for (int iz = 0; iz < nz; ++iz)
      {
        *dst_ptr = std::complex<T1>(static_cast<T1>(cos_comp * src_ptr->real() - sin_comp * src_ptr->imag()),
                                    static_cast<T1>(sin_comp * src_ptr->real() + cos_comp * src_ptr->imag()));
        ++dst_ptr;
        ++src_ptr;
      }
  }
}

template<typename T, typename T1, typename T2>
inline void rephase_grid_complex(const NdArray<std::complex<T>, 3>& in,
                                 const FixedVector<T2, 3>& k_twist,
                                 NdArray<T1, 3>& out_real_part,
                                 NdArray<T1, 3>& imag_grid,
                                 T& cos_comp,
                                 T& sin_comp)
{
  const int nx = in.size(0);
  const int ny = in.size(1);
  const int nz = in.size(2);

  extract_twist_phase(in, k_twist, cos_comp, sin_comp);

#pragma omp parallel for
  for (size_t ix = 0; ix < nx; ++ix)
    for (size_t iy = 0; iy < ny; ++iy)
    {
      const size_t offset                    = ix * ny * nz + iy * nz;
      const std::complex<T>* restrict src_ptr = in.data() + offset;
      T1* restrict real_out_ptr                     = out_real_part.data() + offset;
      T1* restrict imag_out_ptr                     = imag_grid.data() + offset;
      for (size_t iz = 0; iz < nz; ++iz)
      {
        real_out_ptr[iz] = static_cast<T1>(cos_comp * src_ptr[iz].real() - sin_comp * src_ptr[iz].imag());
        imag_out_ptr[iz] = static_cast<T1>(sin_comp * src_ptr[iz].real() + cos_comp * src_ptr[iz].imag());
      }
    }
}

template<typename T, typename T1>
inline void split_complex_parts(const NdArray<std::complex<T>, 3>& in, NdArray<T1, 3>& out_real_part, NdArray<T1, 3>& imag_grid)
{
  const int nx = in.size(0);
  const int ny = in.size(1);
  const int nz = in.size(2);

#pragma omp parallel for
  for (size_t ix = 0; ix < nx; ++ix)
    for (size_t iy = 0; iy < ny; ++iy)
    {
      const size_t offset                    = ix * ny * nz + iy * nz;
      const std::complex<T>* restrict src_ptr = in.data() + offset;
      T1* restrict real_out_ptr                     = out_real_part.data() + offset;
      T1* restrict imag_out_ptr                     = imag_grid.data() + offset;
      for (size_t iz = 0; iz < nz; ++iz)
      {
        real_out_ptr[iz] = static_cast<T1>(src_ptr[iz].real());
        imag_out_ptr[iz] = static_cast<T1>(src_ptr[iz].imag());
      }
    }
}

template<typename T>
inline T complex_vector_norm(const Vector<std::complex<T>>& cG)
{
  T norm_sq_sum(0);
#pragma omp parallel for reduction(+ : norm_sq_sum)
  for (size_t ig = 0; ig < cG.size(); ++ig)
    norm_sq_sum += cG[ig].real() * cG[ig].real() + cG[ig].imag() * cG[ig].imag();
  return std::sqrt(norm_sq_sum);
}

template<typename T, typename T2>
inline void extract_twist_phase(const NdArray<std::complex<T>, 3>& in, const FixedVector<T2, 3>& k_twist, T& cos_comp, T& sin_comp)
{
  const T neg_two_pi  = -2.0 * M_PI;
  const size_t nx = in.size(0);
  const size_t ny = in.size(1);
  const size_t nz = in.size(2);

  const T inv_nx = 1.0 / static_cast<T>(nx);
  const T inv_ny = 1.0 / static_cast<T>(ny);
  const T inv_nz = 1.0 / static_cast<T>(nz);

  T real_sq_total = 0.0, imag_sq_total = 0.0, cross_total = 0.0;
#pragma omp parallel for reduction(+ : real_sq_total, imag_sq_total, cross_total)
  for (size_t ix = 0; ix < nx; ++ix)
  {
    for (size_t iy = 0; iy < ny; ++iy)
    {
      const T rux = static_cast<T>(ix) * inv_nx * k_twist[0];
      T s, c;
      T row_real_sq = 0, row_imag_sq = 0, row_cross = 0.0;
      const T ruy                            = static_cast<T>(iy) * inv_ny * k_twist[1];
      const std::complex<T>* restrict src_ptr = in.data() + ix * ny * nz + iy * nz;
      for (size_t iz = 0; iz < nz; ++iz)
      {
        const T ruz = static_cast<T>(iz) * inv_nz * k_twist[2];
        simlib::sincos(-neg_two_pi * (rux + ruy + ruz), &s, &c);
        const T re = c * src_ptr[iz].real() - s * src_ptr[iz].imag();
        const T im = s * src_ptr[iz].real() + c * src_ptr[iz].imag();
        row_real_sq += re * re;
        row_imag_sq += im * im;
        row_cross += re * im;
      }
      real_sq_total += row_real_sq;
      imag_sq_total += row_imag_sq;
      cross_total += row_cross;
    }
  }

  const T x   = (real_sq_total - imag_sq_total) / cross_total;
  const T y   = 1.0 / std::sqrt(x * x + 4.0);
  const T phs = std::sqrt(0.5 - y);
  cos_comp     = phs;
  sin_comp     = (x < 0) ? std::sqrt(1.0 - phs * phs) : -std::sqrt(1.0 - phs * phs);
}

template<typename T>
inline void rephase_grid(const NdArray<std::complex<T>, 3>& unit_phase_table, NdArray<std::complex<T>, 3>& in, NdArray<T, 3>& out)
{
  const int nx = unit_phase_table.size(0);
  const int ny = unit_phase_table.size(1);
  const int nz = unit_phase_table.size(2);
  T real_sq_total = 0.0, imag_sq_total = 0.0;
  for (int ix = 0; ix < nx; ix++)
  {
    T slab_real_part = 0.0, integer_part = 0.0;
    const std::complex<T>* restrict exp_row_ptr = unit_phase_table.data() + ix * ny * nz;
    std::complex<T>* restrict src_ptr      = in.data() + ix * ny * nz;
    for (int iyz = 0; iyz < ny * nz; ++iyz)
    {
      src_ptr[iyz] *= exp_row_ptr[iyz];
      slab_real_part += src_ptr[iyz].real() * src_ptr[iyz].real();
      integer_part += src_ptr[iyz].imag() * src_ptr[iyz].imag();
    }
    real_sq_total += slab_real_part;
    imag_sq_total += integer_part;
  }

  {
    T arg = std::atan2(imag_sq_total, real_sq_total);
    T sin_comp, cos_comp;
    simlib::sincos(0.125 * M_PI - 0.5 * arg, &sin_comp, &cos_comp);
    for (int ix = 0; ix < nx; ix++)
    {
      const std::complex<T>* restrict src_ptr = in.data() + ix * ny * nz;
      T* restrict dst_ptr                    = out.data() + ix * ny * nz;
      for (int iyz = 0; iyz < ny * nz; iyz++)
        dst_ptr[iyz] = cos_comp * src_ptr[iyz].real() - sin_comp * src_ptr[iyz].imag();
    }
  }
}

}

#endif
