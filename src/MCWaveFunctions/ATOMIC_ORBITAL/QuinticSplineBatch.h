


#ifndef SIMLIB_QUINTIC_SPLINE_BATCH_H
#define SIMLIB_QUINTIC_SPLINE_BATCH_H

#include <algorithm>

#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialQuinticSpline.h"
#include "CoreContainers/CoreMatrix.h"
#include "CoreContainers/CoreArray.h"
#include "CPU/VECTORIZED/simd_default_allocator.hpp"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include <cassert>

namespace simlib
{
template<typename T>
struct LogSpacingParams
{
  T lower_bound;
  T upper_bound;
  T InvLogStep;
  double LogStep;
  std::vector<T> radii_list;

  inline void set(T ri, T rf, int n)
  {
    lower_bound       = ri;
    upper_bound       = rf;
    double ratio      = rf / ri;
    double log_span  = std::log(ratio);
    double log_grid_spacing = log_span / static_cast<double>(n - 1);
    InvLogStep   = 1.0 / log_grid_spacing;
    LogStep          = log_grid_spacing;
    radii_list.resize(n);
    for (int i = 0; i < n; i++)
      radii_list[i] = ri * std::exp(i * log_grid_spacing);
  }

  struct DeviceGrid
  {
    T lower_bound;
    double inv_log_step;
    double log_spacing;
  };

  inline DeviceGrid deviceGrid() const { return {lower_bound, InvLogStep, static_cast<T>(LogStep)}; }

  #pragma omp declare target
  static inline T getResidual(T r, const DeviceGrid& log_grid, int& loc)
  {
    loc = static_cast<int>(std::log(r / log_grid.lower_bound) * log_grid.inv_log_step);
    return r - log_grid.lower_bound * std::exp(loc * log_grid.log_spacing);
  }
  #pragma omp end declare target

  inline int findCell(T r) const
  {
    int loc = static_cast<int>(std::log(r / lower_bound) * InvLogStep);
    if (loc >= radii_list.size())
      throw std::domain_error("r value " + std::to_string(r) + ">=" + std::to_string(upper_bound) + "\n");
    return loc;
  }

  inline T operator()(int i)
  {
    return radii_list[i];
  }

  inline T locateResidual(T r, int& loc) const
  {
    loc = findCell(r);
    return r - radii_list[loc];
  }

  inline int size() { return radii_list.size(); }
};

template<typename T>
class QuinticSplineBatch
{
public:
  using WorkFloatType       = T;
  using GridBaseAlias       = Grid1DBase<T>;
  using SplineCoefMatrix      = Table2D<T, PageLockedMappedAllocator<T>>;
  using DeviceArray2D = NdArray<T, 2, PageLockedMappedAllocator<T>>;
  using DeviceArray3D = NdArray<T, 3, PageLockedMappedAllocator<T>>;
  using DeviceArray4D = NdArray<T, 4, PageLockedMappedAllocator<T>>;

private:
  size_t spline_count_;
  size_t spline_order;
  T upper_edge;

  LogSpacingParams<T> linear_grid;

  const std::shared_ptr<SplineCoefMatrix> spline_table_ptr_;
  const std::shared_ptr<Vector<T, PageLockedMappedAllocator<T>>> slope_vec_ptr_;

  SplineCoefMatrix& spline_table_;
  Vector<T, PageLockedMappedAllocator<T>>& start_slope_;

public:
  QuinticSplineBatch()
      : spline_table_ptr_(std::make_shared<SplineCoefMatrix>()),
        slope_vec_ptr_(std::make_shared<Vector<T, PageLockedMappedAllocator<T>>>()),
        spline_table_(*spline_table_ptr_),
        start_slope_(*slope_vec_ptr_)
  {}

  QuinticSplineBatch(const QuinticSplineBatch& in) = default;

  template<typename GT>
  void initialize(GT& built_grid, int orbitals_in_set, int order = 5)
  {
    linear_grid.set(built_grid.sample_coord_min(), built_grid.outermost_radius(), built_grid.size());
    upper_edge = linear_grid.upper_bound;
    if (spline_table_.size())
      throw std::runtime_error("QuinticSplineBatch::initialize cannot reinitialize config_coeffs.");

    spline_order = order;
    spline_count_ = orbitals_in_set;
    spline_table_.resize((order + 1) * built_grid.size(), paddedElemCount<T>(orbitals_in_set));
    start_slope_.resize(spline_count_);
  }

  template<typename T1>
  void add_spline(int spline_slot, RadialQuinticSpline<T1>& in)
  {
    start_slope_[spline_slot] = in.left_end_derivative;
    {
      const T1* restrict A    = in.m_Y.data();
      const T1* restrict B    = in.B.data();
      const T1* restrict C    = in.m_curv.data();
      const T1* restrict D    = in.D.data();
      const T1* restrict E    = in.E.data();
      const T1* restrict F    = in.F.data();
      T* restrict out         = spline_table_.data();
      const size_t column_total      = spline_table_.cols();
      const size_t node_count = in.size();
      for (size_t i = 0; i < node_count; ++i)
      {
        out[(i * 6 + 0) * column_total + spline_slot] = static_cast<T>(A[i]);
        out[(i * 6 + 1) * column_total + spline_slot] = static_cast<T>(B[i]);
        out[(i * 6 + 2) * column_total + spline_slot] = static_cast<T>(C[i]);
        out[(i * 6 + 3) * column_total + spline_slot] = static_cast<T>(D[i]);
        out[(i * 6 + 4) * column_total + spline_slot] = static_cast<T>(E[i]);
        out[(i * 6 + 5) * column_total + spline_slot] = static_cast<T>(F[i]);
      }
    }
  }

  void setSplineCount(int aligned_spline_count) { spline_count_ = aligned_spline_count; }

  inline void tally_walker_energies(T r, T* restrict u) const
  {
    if (r < linear_grid.lower_bound)
    {
      const T dr          = r - linear_grid.lower_bound;
      const T* restrict a = spline_table_[0];
      for (size_t i = 0; i < spline_count_; ++i)
        u[i] = a[i] + start_slope_[i] * dr;
    }
    else
    {
      int loc;
      const auto cL       = linear_grid.locateResidual(r, loc);
      const size_t offset = loc * 6;
      const T* restrict a = spline_table_[offset + 0];
      const T* restrict b = spline_table_[offset + 1];
      const T* restrict c = spline_table_[offset + 2];
      const T* restrict d = spline_table_[offset + 3];
      const T* restrict e = spline_table_[offset + 4];
      const T* restrict f = spline_table_[offset + 5];
      for (size_t i = 0; i < spline_count_; ++i)
        u[i] = a[i] + cL * (b[i] + cL * (c[i] + cL * (d[i] + cL * (e[i] + cL * f[i]))));
    }
  }

  inline void tally_walker_energies(T r, T* restrict u, T* restrict du, T* restrict d2u) const
  {
    if (r < linear_grid.lower_bound)
    {
      const T dr          = r - linear_grid.lower_bound;
      const T* restrict a = spline_table_[0];
      for (size_t i = 0; i < spline_count_; ++i)
      {
        u[i]   = a[i] + start_slope_[i] * dr;
        du[i]  = start_slope_[i];
        d2u[i] = 0.0;
      }
    }
    else
    {
      int loc;
      const auto cL       = linear_grid.locateResidual(r, loc);
      const size_t offset = loc * 6;

      constexpr T const_two(2);
      constexpr T constThree(3);
      constexpr T constFour(4);
      constexpr T constFive(5);
      constexpr T constSix(6);
      constexpr T c12(12);
      constexpr T c20(20);

      const T* restrict a = spline_table_[offset + 0];
      const T* restrict b = spline_table_[offset + 1];
      const T* restrict c = spline_table_[offset + 2];
      const T* restrict d = spline_table_[offset + 3];
      const T* restrict e = spline_table_[offset + 4];
      const T* restrict f = spline_table_[offset + 5];

      for (size_t i = 0; i < spline_count_; ++i)
      {
        u[i]   = a[i] + cL * (b[i] + cL * (c[i] + cL * (d[i] + cL * (e[i] + cL * f[i]))));
        du[i]  = b[i] + cL * (const_two * c[i] + cL * (constThree * d[i] + cL * (constFour * e[i] + cL * f[i] * constFive)));
        d2u[i] = const_two * c[i] + cL * (constSix * d[i] + cL * (c12 * e[i] + cL * f[i] * c20));
      }
    }
  }

  inline void tally_walker_energies(T r, T* restrict u, T* restrict du, T* restrict d2u, T* restrict d3u) const
  {
    if (r < linear_grid.lower_bound)
    {
      const T dr          = r - linear_grid.lower_bound;
      const T* restrict a = spline_table_[0];
      for (size_t i = 0; i < spline_count_; ++i)
      {
        u[i]   = a[i] + start_slope_[i] * dr;
        du[i]  = start_slope_[i];
        d2u[i] = 0.0;
        d3u[i] = 0.0;
      }
    }
    else
    {
      int loc;
      const auto cL       = linear_grid.locateResidual(r, loc);
      const size_t offset = loc * 6;

      constexpr T const_two(2);
      constexpr T constThree(3);
      constexpr T constFour(4);
      constexpr T constFive(5);
      constexpr T constSix(6);
      constexpr T c12(12);
      constexpr T c20(20);
      constexpr T c24(24);
      constexpr T c60(60);

      const T* restrict a = spline_table_[offset + 0];
      const T* restrict b = spline_table_[offset + 1];
      const T* restrict c = spline_table_[offset + 2];
      const T* restrict d = spline_table_[offset + 3];
      const T* restrict e = spline_table_[offset + 4];
      const T* restrict f = spline_table_[offset + 5];

      for (size_t i = 0; i < spline_count_; ++i)
      {
        u[i]   = a[i] + cL * (b[i] + cL * (c[i] + cL * (d[i] + cL * (e[i] + cL * f[i]))));
        du[i]  = b[i] + cL * (const_two * c[i] + cL * (constThree * d[i] + cL * (constFour * e[i] + cL * f[i] * constFive)));
        d2u[i] = const_two * c[i] + cL * (constSix * d[i] + cL * (c12 * e[i] + cL * f[i] * c20));
        d3u[i] = constSix * d[i] + cL * (c24 * e[i] + cL * f[i] * c60);
      }
    }
  }

  int getSplineCount() const { return spline_count_; }

  inline void evaluate_in_batch(const DeviceArray2D& r, DeviceArray3D& u, T CutoffRadius) const
  {
    const size_t electronTotal = r.size(0);
    const size_t NImages  = r.size(1);
    assert(electronTotal == u.size(0));
    assert(NImages == u.size(1));
    const size_t numRadial = u.size(2);
    const size_t nR   = electronTotal * NImages;

    auto log_grid             = linear_grid.deviceGrid();
    const T lower_bound       = log_grid.lower_bound;

    auto* real_out_ptr = r.offload_pointer();
    auto* radial_value_ptr = u.offload_pointer();

    auto* coeff_ptr       = spline_table_.offload_pointer();
    auto* slope_ptr = start_slope_.offload_pointer();
    const size_t tableCols    = spline_table_.cols();
    const size_t table_size = spline_table_.size();
    const int spline_num    = spline_count_;

    #pragma omp target teams distribute parallel for firstprivate(log_grid) \
        is_device_ptr(coeff_ptr, slope_ptr, real_out_ptr, radial_value_ptr)
    for (int ir = 0; ir < nR; ir++)
    {
      T* restrict u_row = radial_value_ptr + ir * numRadial;

      auto extrapolate_row = [&](const T dr) {
        for (int i = 0; i < spline_num; ++i)
          u_row[i] = coeff_ptr[i] + slope_ptr[i] * dr;
      };

      auto interpolate_row = [&](const T* restrict cell_base, const T cL) {
        auto coef_at = [=](size_t degree, int i) { return cell_base[tableCols * degree + i]; };
        for (int i = 0; i < spline_num; ++i)
          u_row[i] = coef_at(0, i) + cL * (coef_at(1, i) + cL * (coef_at(2, i) + cL * (coef_at(3, i) + cL * (coef_at(4, i) + cL * coef_at(5, i)))));
      };

      if (real_out_ptr[ir] >= CutoffRadius)
      {
        for (int i = 0; i < spline_num; ++i)
          u_row[i] = 0.0;
      }
      else if (real_out_ptr[ir] < lower_bound)
        extrapolate_row(real_out_ptr[ir] - lower_bound);
      else
      {
        int loc;
        const auto cL       = LogSpacingParams<T>::getResidual(real_out_ptr[ir], log_grid, loc);
        const size_t offset = loc * 6;
        interpolate_row(coeff_ptr + tableCols * offset, cL);
      }
    }
  }

  inline T outermost_radius() const { return linear_grid.upper_bound; }

  inline void batched_evaluateVdl(const DeviceArray2D& r, DeviceArray4D& vgl, T CutoffRadius) const
  {
    const size_t electronTotal = r.size(0);
    const size_t NImages  = r.size(1);
    assert(3 == vgl.size(0));
    assert(electronTotal == vgl.size(1));
    assert(NImages == vgl.size(2));
    const size_t numRadial = vgl.size(3);
    const size_t nR   = electronTotal * NImages;

    auto log_grid       = linear_grid.deviceGrid();
    const T lower_bound = log_grid.lower_bound;

    auto* real_out_ptr   = r.offload_pointer();
    auto* radial_value_ptr   = vgl.device_ptr_at(0, 0, 0, 0);
    auto* gradient_ptr  = vgl.device_ptr_at(2, 0, 0, 0);
    auto* laplacian_ptr = vgl.device_ptr_at(1, 0, 0, 0);

    auto* coeff_ptr       = spline_table_.offload_pointer();
    auto* slope_ptr = start_slope_.offload_pointer();
    const size_t tableCols    = spline_table_.cols();
    const size_t table_size = spline_table_.size();
    const auto spline_num   = spline_count_;

    constexpr T const_two(2);
    constexpr T constThree(3);
    constexpr T constFour(4);
    constexpr T constFive(5);
    constexpr T constSix(6);
    constexpr T c12(12);
    constexpr T c20(20);

    #pragma omp target teams distribute parallel for firstprivate(log_grid) \
        is_device_ptr(slope_ptr, coeff_ptr, real_out_ptr, radial_value_ptr, gradient_ptr, laplacian_ptr)
    for (size_t ir = 0; ir < nR; ir++)
    {
      const T r_ir       = real_out_ptr[ir];
      const T inv_radius = T(1) / r_ir;
      const size_t row = ir * numRadial;
      if (r_ir >= CutoffRadius)
      {
        for (size_t i = 0; i < spline_num; ++i)
          radial_value_ptr[row + i] = 0.0;
        for (size_t i = 0; i < spline_num; ++i)
          gradient_ptr[row + i] = 0.0;
        for (size_t i = 0; i < spline_num; ++i)
          laplacian_ptr[row + i] = 0.0;
      }
      else if (r_ir < lower_bound)
      {
        const T dr          = r_ir - lower_bound;
        const T* restrict a = coeff_ptr;
        for (size_t i = 0; i < spline_num; ++i)
        {
          radial_value_ptr[row + i]   = a[i] + slope_ptr[i] * dr;
          gradient_ptr[row + i]  = inv_radius * slope_ptr[i];
          laplacian_ptr[row + i] = 0.0;
        }
      }
      else
      {
        int loc;
        const auto cL = LogSpacingParams<T>::getResidual(r_ir, log_grid, loc);
        const size_t offset = loc * 6;
        const T* poly[6];
        for (int k = 0; k < 6; ++k)
          poly[k] = coeff_ptr + tableCols * (offset + k);

        for (size_t i = 0; i < spline_num; ++i)
          radial_value_ptr[row + i] =
              poly[0][i] + cL * (poly[1][i] + cL * (poly[2][i] + cL * (poly[3][i] + cL * (poly[4][i] + cL * poly[5][i]))));

        for (size_t i = 0; i < spline_num; ++i)
          gradient_ptr[row + i] = inv_radius *
              (poly[1][i] +
               cL * (const_two * poly[2][i] + cL * (constThree * poly[3][i] + cL * (constFour * poly[4][i] + cL * poly[5][i] * constFive))));

        for (size_t i = 0; i < spline_num; ++i)
          laplacian_ptr[row + i] =
              const_two * poly[2][i] + cL * (constSix * poly[3][i] + cL * (c12 * poly[4][i] + cL * poly[5][i] * c20));
      }
    }
  }

  void closeOutBlock()
  {
    start_slope_.syncToDevice();
    spline_table_.syncToDevice();
  }
};

extern template class QuinticSplineBatch<float>;
extern template class QuinticSplineBatch<double>;
}
#endif
