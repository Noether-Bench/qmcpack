#ifndef SIMLIB_PARTICLE_BOUNDARY_3D_SOA_H
#define SIMLIB_PARTICLE_BOUNDARY_3D_SOA_H

#include <config.h>
#include <algorithm>
#include "BravaisCell.h"
#include "ParticleBoundaries.h"

namespace simlib
{
/// Euclidean length of a separation vector.
template<typename T>
inline T separation_length(T dx, T dy, T dz)
{
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

/// Bring one coordinate of a separation back into [-len/2, len/2] along an axis of period len.
template<typename T>
inline T fold_axis(T d, T inv_len, T len)
{
  const T s = d * inv_len;
  return len * (s - round(s));
}

/// Separation of entry iat of the coordinate rows R0 from pos; the rows are source_stride apart.
template<typename T>
inline void load_displacement(const T pos[3], const T* restrict R0, int source_stride, int iat, T delta[3])
{
  for (int k = 0; k < 3; ++k)
    delta[k] = R0[k * source_stride + iat] - pos[k];
}

/// Write the length and the separation of entry iat, one coordinate per row.
template<typename T>
inline void store_displacement(const T delta[3],
                               T length,
                               T* restrict out_dist,
                               T* restrict out_disp,
                               int component_stride,
                               int iat)
{
  out_dist[iat] = length;
  for (int k = 0; k < 3; ++k)
    out_disp[k * component_stride + iat] = delta[k];
}

template<class T>
struct DistanceTableBounds<T, 3, CELL_NONPERIODIC + LAYOUT_OFFSET>
{
  template<typename LT>
  inline DistanceTableBounds(const BravaisCell<LT, 3>& lat)
  {}

  template<typename PT, typename POS_SOA, typename OFFSET_SOA>
  void batchMinimumImage(const PT& pos,
                        const POS_SOA& R0,
                        T* restrict out_dist,
                        OFFSET_SOA& out_disp,
                        int first,
                        int last,
                        int flip_mode = 0) const
  {
    const T x0           = pos[0];
    const T y0           = pos[1];
    const T z0           = pos[2];
    const T* restrict px = R0.data(0);
    const T* restrict py = R0.data(1);
    const T* restrict pz = R0.data(2);
    T* restrict dx       = out_disp.data(0);
    T* restrict dy       = out_disp.data(1);
    T* restrict dz       = out_disp.data(2);
#pragma omp simd aligned(out_dist, px, py, pz, dx, dy, dz : MC_SIMD_ALIGNMENT)
    for (int iat = first; iat < last; ++iat)
    {
      dx[iat]     = px[iat] - x0;
      dy[iat]     = py[iat] - y0;
      dz[iat]     = pz[iat] - z0;
      out_dist[iat] = std::sqrt(dx[iat] * dx[iat] + dy[iat] * dy[iat] + dz[iat] * dz[iat]);
    }
  }

  void batchMinimumImageOffload(const T pos[3],
                               const T* restrict R0,
                               int source_stride,
                               T* restrict out_dist,
                               T* restrict out_disp,
                               int component_stride,
                               int iat,
                               int flip_mode = 0) const
  {
    T delta[3];
    load_displacement(pos, R0, source_stride, iat, delta);
    store_displacement(delta, separation_length(delta[0], delta[1], delta[2]), out_dist, out_disp, component_stride, iat);
  }

  T minimumImageDistance(T dx, T dy, T dz) const { return separation_length(dx, dy, dz); }
};

template<class T>
struct DistanceTableBounds<T, 3, BULK_ORTHO + LAYOUT_OFFSET>
{
  T inv_norm0, L0, inv_len1, L1, inv_len2, L2, max_sq_radius, unused_pad;

  template<typename LT>
  inline DistanceTableBounds(const BravaisCell<LT, 3>& lat)
      : inv_norm0(lat.inv_axis_length[0]),
        L0(lat.extents[0]),
        inv_len1(lat.inv_axis_length[1]),
        L1(lat.extents[1]),
        inv_len2(lat.inv_axis_length[2]),
        L2(lat.extents[2]),
        max_sq_radius(lat.image_safe_radius_sq),
        unused_pad(T())
  {}

  template<typename PT, typename POS_SOA, typename OFFSET_SOA>
  void batchMinimumImage(const PT& pos,
                        const POS_SOA& R0,
                        T* restrict out_dist,
                        OFFSET_SOA& out_disp,
                        int first,
                        int last,
                        int flip_mode = 0) const
  {
    const T x0           = pos[0];
    const T y0           = pos[1];
    const T z0           = pos[2];
    const T* restrict px = R0.data(0);
    const T* restrict py = R0.data(1);
    const T* restrict pz = R0.data(2);
    T* restrict dx       = out_disp.data(0);
    T* restrict dy       = out_disp.data(1);
    T* restrict dz       = out_disp.data(2);
#pragma omp simd aligned(out_dist, px, py, pz, dx, dy, dz : MC_SIMD_ALIGNMENT)
    for (int iat = first; iat < last; ++iat)
    {
      const T x   = (px[iat] - x0) * inv_norm0;
      const T y   = (py[iat] - y0) * inv_len1;
      const T z   = (pz[iat] - z0) * inv_len2;
      dx[iat]     = L0 * (x - round(x));
      dy[iat]     = L1 * (y - round(y));
      dz[iat]     = L2 * (z - round(z));
      out_dist[iat] = std::sqrt(dx[iat] * dx[iat] + dy[iat] * dy[iat] + dz[iat] * dz[iat]);
    }
  }

  void batchMinimumImageOffload(const T pos[3],
                               const T* restrict R0,
                               int source_stride,
                               T* restrict out_dist,
                               T* restrict out_disp,
                               int component_stride,
                               int iat,
                               int flip_mode = 0) const
  {
    T delta[3];
    load_displacement(pos, R0, source_stride, iat, delta);
    foldIntoCell(delta[0], delta[1], delta[2]);
    store_displacement(delta, separation_length(delta[0], delta[1], delta[2]), out_dist, out_disp, component_stride, iat);
  }

  T minimumImageDistance(T dx, T dy, T dz) const
  {
    foldIntoCell(dx, dy, dz);
    return separation_length(dx, dy, dz);
  }

private:
  void foldIntoCell(T& dx, T& dy, T& dz) const
  {
    dx = fold_axis(dx, inv_norm0, L0);
    dy = fold_axis(dy, inv_len1, L1);
    dz = fold_axis(dz, inv_len2, L2);
  }
};

template<class T>
struct DistanceTableBounds<T, 3, BULK_NOCORNER + LAYOUT_OFFSET>
{
  T r00, r10, r20, r01, r11, r21, r02, r12, r22;
  T g00, g10, g20, g01, g11, g21, g02, g12, g22;

  template<typename LT>
  DistanceTableBounds(const BravaisCell<LT, 3>& lat)
      : r00(lat.R(0)),
        r10(lat.R(3)),
        r20(lat.R(6)),
        r01(lat.R(1)),
        r11(lat.R(4)),
        r21(lat.R(7)),
        r02(lat.R(2)),
        r12(lat.R(5)),
        r22(lat.R(8)),
        g00(lat.G(0)),
        g10(lat.G(3)),
        g20(lat.G(6)),
        g01(lat.G(1)),
        g11(lat.G(4)),
        g21(lat.G(7)),
        g02(lat.G(2)),
        g12(lat.G(5)),
        g22(lat.G(8))
  {}

  template<typename PT, typename POS_SOA, typename OFFSET_SOA>
  void batchMinimumImage(const PT& pos,
                        const POS_SOA& R0,
                        T* restrict out_dist,
                        OFFSET_SOA& out_disp,
                        int first,
                        int last,
                        int flip_mode = 0) const
  {
    const T x0 = pos[0];
    const T y0 = pos[1];
    const T z0 = pos[2];

    const T* restrict px = R0.data(0);
    const T* restrict py = R0.data(1);
    const T* restrict pz = R0.data(2);

    T* restrict dx = out_disp.data(0);
    T* restrict dy = out_disp.data(1);
    T* restrict dz = out_disp.data(2);

#pragma omp simd aligned(out_dist, px, py, pz, dx, dy, dz : MC_SIMD_ALIGNMENT)
    for (int iat = first; iat < last; ++iat)
    {
      T offset_0 = px[iat] - x0;
      T offset_1 = py[iat] - y0;
      T offset_2 = pz[iat] - z0;

      T frac_0 = offset_0 * g00 + offset_1 * g10 + offset_2 * g20;
      T frac_1 = offset_0 * g01 + offset_1 * g11 + offset_2 * g21;
      T frac_2 = offset_0 * g02 + offset_1 * g12 + offset_2 * g22;

      frac_0 -= round(frac_0);
      frac_1 -= round(frac_1);
      frac_2 -= round(frac_2);

      dx[iat] = frac_0 * r00 + frac_1 * r10 + frac_2 * r20;
      dy[iat] = frac_0 * r01 + frac_1 * r11 + frac_2 * r21;
      dz[iat] = frac_0 * r02 + frac_1 * r12 + frac_2 * r22;

      out_dist[iat] = std::sqrt(dx[iat] * dx[iat] + dy[iat] * dy[iat] + dz[iat] * dz[iat]);
    }
  }

  void batchMinimumImageOffload(const T pos[3],
                               const T* restrict R0,
                               int source_stride,
                               T* restrict out_dist,
                               T* restrict out_disp,
                               int component_stride,
                               int iat,
                               int flip_mode = 0) const
  {
    T delta[3];
    load_displacement(pos, R0, source_stride, iat, delta);
    reduceToCell(delta[0], delta[1], delta[2]);
    store_displacement(delta, separation_length(delta[0], delta[1], delta[2]), out_dist, out_disp, component_stride, iat);
  }

  T minimumImageDistance(T dx, T dy, T dz) const
  {
    reduceToCell(dx, dy, dz);
    return separation_length(dx, dy, dz);
  }

private:
  /// Wrap a separation so each fractional coordinate lies in [-1/2, 1/2].
  void reduceToCell(T& dx, T& dy, T& dz) const
  {
    T frac_0 = dx * g00 + dy * g10 + dz * g20;
    T frac_1 = dx * g01 + dy * g11 + dz * g21;
    T frac_2 = dx * g02 + dy * g12 + dz * g22;

    frac_0 -= round(frac_0);
    frac_1 -= round(frac_1);
    frac_2 -= round(frac_2);

    dx = frac_0 * r00 + frac_1 * r10 + frac_2 * r20;
    dy = frac_0 * r01 + frac_1 * r11 + frac_2 * r21;
    dz = frac_0 * r02 + frac_1 * r12 + frac_2 * r22;
  }
};


template<class T>
struct DistanceTableBounds<T, 3, BULK_CORNER + LAYOUT_OFFSET>
{
  T g00, g10, g20, g01, g11, g21, g02, g12, g22;
  T r00, r10, r20, r01, r11, r21, r02, r12, r22;
  FixedVector<FixedVector<T, 8>, 3> corner_shifts;

  template<typename LT>
  DistanceTableBounds(const BravaisCell<LT, 3>& lat)
  {
    FixedVector<FixedVector<T, 3>, 3> rb;
    rb[0] = lat.a(0);
    rb[1] = lat.a(1);
    rb[2] = lat.a(2);
    reduce_basis_vectors(rb);

    r00 = rb[0][0];
    r10 = rb[1][0];
    r20 = rb[2][0];
    r01 = rb[0][1];
    r11 = rb[1][1];
    r21 = rb[2][1];
    r02 = rb[0][2];
    r12 = rb[1][2];
    r22 = rb[2][2];

    FullTensor<T, 3> rbt;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        rbt(i, j) = rb[i][j];
    FullTensor<T, 3> g = invert_tensor(rbt);

    g00 = g(0);
    g10 = g(3);
    g20 = g(6);
    g01 = g(1);
    g11 = g(4);
    g21 = g(7);
    g02 = g(2);
    g12 = g(5);
    g22 = g(8);

    constexpr T negative_one(-1);
    constexpr T zero(0);

    for (int cart_axis = 0; cart_axis < 3; cart_axis++)
    {
      auto& shift_dim = corner_shifts[cart_axis];

      shift_dim[0] = zero;
      shift_dim[1] = negative_one * (rb[0][cart_axis]);
      shift_dim[2] = negative_one * (rb[1][cart_axis]);
      shift_dim[3] = negative_one * (rb[2][cart_axis]);
      shift_dim[4] = negative_one * (rb[0][cart_axis] + rb[1][cart_axis]);
      shift_dim[5] = negative_one * (rb[0][cart_axis] + rb[2][cart_axis]);
      shift_dim[6] = negative_one * (rb[1][cart_axis] + rb[2][cart_axis]);
      shift_dim[7] = negative_one * (rb[0][cart_axis] + rb[1][cart_axis] + rb[2][cart_axis]);
    }
  }

  template<typename PT, typename POS_SOA, typename OFFSET_SOA>
  void batchMinimumImage(const PT& pos,
                        const POS_SOA& R0,
                        T* restrict out_dist,
                        OFFSET_SOA& out_disp,
                        int first,
                        int last,
                        int flip_mode = 0) const
  {
    const T x0 = pos[0];
    const T y0 = pos[1];
    const T z0 = pos[2];

    const T* restrict px = R0.data(0);
    const T* restrict py = R0.data(1);
    const T* restrict pz = R0.data(2);

    T* restrict dx = out_disp.data(0);
    T* restrict dy = out_disp.data(1);
    T* restrict dz = out_disp.data(2);

    const auto& shift_x = corner_shifts[0];
    const auto& shift_y = corner_shifts[1];
    const auto& shift_z = corner_shifts[2];

    constexpr T negative_one(-1);
    constexpr T one(1);
#pragma omp simd aligned(out_dist, px, py, pz, dx, dy, dz : MC_SIMD_ALIGNMENT)
    for (int iat = first; iat < last; ++iat)
    {
      const T flip    = iat < flip_mode ? one : negative_one;
      const T offset_0 = (px[iat] - x0) * flip;
      const T offset_1 = (py[iat] - y0) * flip;
      const T offset_2 = (pz[iat] - z0) * flip;

      const T frac_0 = -std::floor(offset_0 * g00 + offset_1 * g10 + offset_2 * g20);
      const T frac_1 = -std::floor(offset_0 * g01 + offset_1 * g11 + offset_2 * g21);
      const T frac_2 = -std::floor(offset_0 * g02 + offset_1 * g12 + offset_2 * g22);

      const T bracket_step = offset_0 + frac_0 * r00 + frac_1 * r10 + frac_2 * r20;
      const T mi_disp_y = offset_1 + frac_0 * r01 + frac_1 * r11 + frac_2 * r21;
      const T mi_disp_z = offset_2 + frac_0 * r02 + frac_1 * r12 + frac_2 * r22;

      T sample_coord_min = bracket_step * bracket_step + mi_disp_y * mi_disp_y + mi_disp_z * mi_disp_z;
      int ic = 0;
#pragma unroll(7)
      for (int c = 1; c < 8; ++c)
      {
        const T x  = bracket_step + shift_x[c];
        const T y  = mi_disp_y + shift_y[c];
        const T z  = mi_disp_z + shift_z[c];
        const T r2 = x * x + y * y + z * z;
        ic         = (r2 < sample_coord_min) ? c : ic;
        sample_coord_min       = (r2 < sample_coord_min) ? r2 : sample_coord_min;
      }

      out_dist[iat] = std::sqrt(sample_coord_min);
      dx[iat]     = flip * (bracket_step + shift_x[ic]);
      dy[iat]     = flip * (mi_disp_y + shift_y[ic]);
      dz[iat]     = flip * (mi_disp_z + shift_z[ic]);
    }
  }

  void batchMinimumImageOffload(const T pos[3],
                               const T* restrict R0,
                               int source_stride,
                               T* restrict out_dist,
                               T* restrict out_disp,
                               int component_stride,
                               int iat,
                               int flip_mode = 0) const
  {
    const auto& shift_x = corner_shifts[0];
    const auto& shift_y = corner_shifts[1];
    const auto& shift_z = corner_shifts[2];

    constexpr T negative_one(-1);
    constexpr T one(1);

    const T flip = iat < flip_mode ? one : negative_one;
    T delta[3];
    load_displacement(pos, R0, source_stride, iat, delta);
    delta[0] *= flip;
    delta[1] *= flip;
    delta[2] *= flip;

    shiftToReducedCell(delta[0], delta[1], delta[2]);
    T r2_min;
    const int ic = nearestCorner(delta[0], delta[1], delta[2], r2_min);

    const T wrapped[3] = {flip * (delta[0] + shift_x[ic]), flip * (delta[1] + shift_y[ic]),
                          flip * (delta[2] + shift_z[ic])};
    store_displacement(wrapped, std::sqrt(r2_min), out_dist, out_disp, component_stride, iat);
  }

  T minimumImageDistance(T dx, T dy, T dz) const
  {
    shiftToReducedCell(dx, dy, dz);
    T r2_min;
    nearestCorner(dx, dy, dz, r2_min);
    return std::sqrt(r2_min);
  }

private:
  /// Shift a separation into the parallelepiped spanned by the real-space vectors r00 ... r22.
  void shiftToReducedCell(T& dx, T& dy, T& dz) const
  {
    const T frac_0 = -std::floor(dx * g00 + dy * g10 + dz * g20);
    const T frac_1 = -std::floor(dx * g01 + dy * g11 + dz * g21);
    const T frac_2 = -std::floor(dx * g02 + dy * g12 + dz * g22);

    const T cx = dx + frac_0 * r00 + frac_1 * r10 + frac_2 * r20;
    const T cy = dy + frac_0 * r01 + frac_1 * r11 + frac_2 * r21;
    const T cz = dz + frac_0 * r02 + frac_1 * r12 + frac_2 * r22;

    dx = cx;
    dy = cy;
    dz = cz;
  }

  /// Corner whose shift gives the shortest vector; r2_min receives its squared length.
  int nearestCorner(T dx, T dy, T dz, T& r2_min) const
  {
    const auto& shift_x = corner_shifts[0];
    const auto& shift_y = corner_shifts[1];
    const auto& shift_z = corner_shifts[2];

    T corner_r2[8];
    corner_r2[0] = dx * dx + dy * dy + dz * dz;
#pragma unroll(7)
    for (int c = 1; c < 8; ++c)
    {
      const T x    = dx + shift_x[c];
      const T y    = dy + shift_y[c];
      const T z    = dz + shift_z[c];
      corner_r2[c] = x * x + y * y + z * z;
    }

    int ic = 0;
    r2_min = corner_r2[0];
#pragma unroll(7)
    for (int c = 1; c < 8; ++c)
      if (corner_r2[c] < r2_min)
      {
        ic     = c;
        r2_min = corner_r2[c];
      }
    return ic;
  }
};


template<class T>
struct DistanceTableBounds<T, 3, SLAB_CORNER + LAYOUT_OFFSET>
{
  T g00, g10, g01, g11;
  T r00, r10, r01, r11;
  FixedVector<FixedVector<T, 3>, 3> rb;
  FixedVector<FixedVector<T, 4>, 2> corner_shifts;

  template<typename LT>
  DistanceTableBounds(const BravaisCell<LT, 3>& lat)
  {
    rb[0] = lat.a(0);
    rb[1] = lat.a(1);
    rb[2] = lat.a(2);
    r00   = rb[0][0];
    r10   = rb[1][0];
    r01   = rb[0][1];
    r11   = rb[1][1];
    g00   = lat.G(0);
    g10   = lat.G(3);
    g01   = lat.G(1);
    g11   = lat.G(4);

    T negative_one = -1.0;
    for (int cart_axis = 0; cart_axis < 2; cart_axis++)
    {
      auto& shift_dim = corner_shifts[cart_axis];

      shift_dim[0] = T(0);
      shift_dim[1] = negative_one * (rb[0][cart_axis]);
      shift_dim[2] = negative_one * (rb[1][cart_axis]);
      shift_dim[3] = negative_one * (rb[0][cart_axis] + rb[1][cart_axis]);
    }
  }

  template<typename PT, typename POS_SOA, typename OFFSET_SOA>
  void batchMinimumImage(const PT& pos,
                        const POS_SOA& R0,
                        T* restrict out_dist,
                        OFFSET_SOA& out_disp,
                        int first,
                        int last,
                        int flip_mode = 0) const
  {
    const T x0 = pos[0];
    const T y0 = pos[1];
    const T z0 = pos[2];

    const T* restrict px = R0.data(0);
    const T* restrict py = R0.data(1);
    const T* restrict pz = R0.data(2);

    T* restrict dx = out_disp.data(0);
    T* restrict dy = out_disp.data(1);
    T* restrict dz = out_disp.data(2);

    const auto& shift_x = corner_shifts[0];
    const auto& shift_y = corner_shifts[1];

    constexpr T negative_one(-1);
    constexpr T one(1);
#pragma omp simd aligned(out_dist, px, py, pz, dx, dy, dz : MC_SIMD_ALIGNMENT)
    for (int iat = first; iat < last; ++iat)
    {
      const T flip    = iat < flip_mode ? one : negative_one;
      const T offset_0 = (px[iat] - x0) * flip;
      const T offset_1 = (py[iat] - y0) * flip;
      const T mi_disp_z    = pz[iat] - z0;

      const T frac_0 = -std::floor(offset_0 * g00 + offset_1 * g10);
      const T frac_1 = -std::floor(offset_0 * g01 + offset_1 * g11);

      const T bracket_step = offset_0 + frac_0 * r00 + frac_1 * r10;
      const T mi_disp_y = offset_1 + frac_0 * r01 + frac_1 * r11;

      T sample_coord_min = bracket_step * bracket_step + mi_disp_y * mi_disp_y;
      int ic = 0;
#pragma unroll(3)
      for (int c = 1; c < 4; ++c)
      {
        const T x  = bracket_step + shift_x[c];
        const T y  = mi_disp_y + shift_y[c];
        const T r2 = x * x + y * y;
        ic         = (r2 < sample_coord_min) ? c : ic;
        sample_coord_min       = (r2 < sample_coord_min) ? r2 : sample_coord_min;
      }

      out_dist[iat] = std::sqrt(sample_coord_min + mi_disp_z * mi_disp_z);
      dx[iat]     = flip * (bracket_step + shift_x[ic]);
      dy[iat]     = flip * (mi_disp_y + shift_y[ic]);
      dz[iat]     = mi_disp_z;
    }
  }

  void batchMinimumImageOffload(const T pos[3],
                               const T* restrict R0,
                               int source_stride,
                               T* restrict out_dist,
                               T* restrict out_disp,
                               int component_stride,
                               int iat,
                               int flip_mode = 0) const
  {
    constexpr T negative_one(-1);
    constexpr T one(1);

    const T flip = iat < flip_mode ? one : negative_one;
    T delta[3];
    load_displacement(pos, R0, source_stride, iat, delta);
    delta[0] *= flip;
    delta[1] *= flip;

    shiftToReducedPlane(delta[0], delta[1]);
    T r2_plane;
    const int ic = nearestPlaneCorner(delta[0], delta[1], r2_plane);

    const T wrapped[3] = {flip * (delta[0] + corner_shifts[0][ic]), flip * (delta[1] + corner_shifts[1][ic]),
                          delta[2]};
    store_displacement(wrapped, std::sqrt(r2_plane + delta[2] * delta[2]), out_dist, out_disp, component_stride, iat);
  }

  T minimumImageDistance(T dx, T dy, T dz) const
  {
    shiftToReducedPlane(dx, dy);
    T r2_plane;
    nearestPlaneCorner(dx, dy, r2_plane);
    return std::sqrt(r2_plane + dz * dz);
  }

private:
  /// Shift the in-plane part of a separation into the parallelogram spanned by r00 ... r11.
  void shiftToReducedPlane(T& dx, T& dy) const
  {
    const T frac_0 = -std::floor(dx * g00 + dy * g10);
    const T frac_1 = -std::floor(dx * g01 + dy * g11);

    const T cx = dx + frac_0 * r00 + frac_1 * r10;
    const T cy = dy + frac_0 * r01 + frac_1 * r11;

    dx = cx;
    dy = cy;
  }

  /// Which in-plane shift gives the shortest vector; r2_min receives its squared length.
  int nearestPlaneCorner(T dx, T dy, T& r2_min) const
  {
    const auto& shift_x = corner_shifts[0];
    const auto& shift_y = corner_shifts[1];

    T plane_r2[4];
    plane_r2[0] = dx * dx + dy * dy;
#pragma unroll(3)
    for (int c = 1; c < 4; ++c)
    {
      const T x   = dx + shift_x[c];
      const T y   = dy + shift_y[c];
      plane_r2[c] = x * x + y * y;
    }

    int ic = 0;
    for (int c = 1; c < 4; ++c)
      ic = (plane_r2[c] < plane_r2[ic]) ? c : ic;
    r2_min = plane_r2[ic];
    return ic;
  }
};

template<class T>
struct DistanceTableBounds<T, 3, SLAB_ORTHO + LAYOUT_OFFSET>
{
  T inv_norm0, L0, inv_len1, L1;

  template<typename LT>
  inline DistanceTableBounds(const BravaisCell<LT, 3>& lat)
      : inv_norm0(lat.inv_axis_length[0]), L0(lat.extents[0]), inv_len1(lat.inv_axis_length[1]), L1(lat.extents[1])
  {}

  template<typename PT, typename POS_SOA, typename OFFSET_SOA>
  void batchMinimumImage(const PT& pos,
                        const POS_SOA& R0,
                        T* restrict out_dist,
                        OFFSET_SOA& out_disp,
                        int first,
                        int last,
                        int flip_mode = 0) const
  {
    const T x0           = pos[0];
    const T y0           = pos[1];
    const T z0           = pos[2];
    const T* restrict px = R0.data(0);
    const T* restrict py = R0.data(1);
    const T* restrict pz = R0.data(2);
    T* restrict dx       = out_disp.data(0);
    T* restrict dy       = out_disp.data(1);
    T* restrict dz       = out_disp.data(2);

#pragma omp simd aligned(out_dist, px, py, pz, dx, dy, dz : MC_SIMD_ALIGNMENT)
    for (int iat = first; iat < last; ++iat)
    {
      T x         = (px[iat] - x0) * inv_norm0;
      dx[iat]     = L0 * (x - round(x));
      T y         = (py[iat] - y0) * inv_len1;
      dy[iat]     = L1 * (y - round(y));
      dz[iat]     = pz[iat] - z0;
      out_dist[iat] = std::sqrt(dx[iat] * dx[iat] + dy[iat] * dy[iat] + dz[iat] * dz[iat]);
    }
  }

  void batchMinimumImageOffload(const T pos[3],
                               const T* restrict R0,
                               int source_stride,
                               T* restrict out_dist,
                               T* restrict out_disp,
                               int component_stride,
                               int iat,
                               int flip_mode = 0) const
  {
    T delta[3];
    load_displacement(pos, R0, source_stride, iat, delta);
    wrapPeriodicAxes(delta);
    store_displacement(delta, separation_length(delta[0], delta[1], delta[2]), out_dist, out_disp, component_stride, iat);
  }

  T minimumImageDistance(T dx, T dy, T dz) const
  {
    T delta[3] = {dx, dy, dz};
    wrapPeriodicAxes(delta);
    return separation_length(delta[0], delta[1], delta[2]);
  }

private:
  /// Fold x and y of a separation back into range; z is left as it is.
  void wrapPeriodicAxes(T delta[3]) const
  {
    delta[0] = fold_axis(delta[0], inv_norm0, L0);
    delta[1] = fold_axis(delta[1], inv_len1, L1);
  }
};

template<class T>
struct DistanceTableBounds<T, 3, SLAB_NOCORNER + LAYOUT_OFFSET>
{
  T r00, r10, r01, r11;
  T g00, g10, g01, g11;

  template<typename LT>
  DistanceTableBounds(const BravaisCell<LT, 3>& lat)
      : r00(lat.R(0)),
        r10(lat.R(3)),
        r01(lat.R(1)),
        r11(lat.R(4)),
        g00(lat.G(0)),
        g10(lat.G(3)),
        g01(lat.G(1)),
        g11(lat.G(4))
  {}

  template<typename PT, typename POS_SOA, typename OFFSET_SOA>
  void batchMinimumImage(const PT& pos,
                        const POS_SOA& R0,
                        T* restrict out_dist,
                        OFFSET_SOA& out_disp,
                        int first,
                        int last,
                        int flip_mode = 0) const
  {
    const T x0 = pos[0];
    const T y0 = pos[1];
    const T z0 = pos[2];

    const T* restrict px = R0.data(0);
    const T* restrict py = R0.data(1);
    const T* restrict pz = R0.data(2);

    T* restrict dx = out_disp.data(0);
    T* restrict dy = out_disp.data(1);
    T* restrict dz = out_disp.data(2);

#pragma omp simd aligned(out_dist, px, py, pz, dx, dy, dz : MC_SIMD_ALIGNMENT)
    for (int iat = first; iat < last; ++iat)
    {
      T offset_0 = px[iat] - x0;
      T offset_1 = py[iat] - y0;

      T frac_0 = offset_0 * g00 + offset_1 * g10;
      T frac_1 = offset_0 * g01 + offset_1 * g11;

      frac_0 -= round(frac_0);
      frac_1 -= round(frac_1);

      dx[iat] = frac_0 * r00 + frac_1 * r10;
      dy[iat] = frac_0 * r01 + frac_1 * r11;
      dz[iat] = pz[iat] - z0;

      out_dist[iat] = std::sqrt(dx[iat] * dx[iat] + dy[iat] * dy[iat] + dz[iat] * dz[iat]);
    }
  }

  void batchMinimumImageOffload(const T pos[3],
                               const T* restrict R0,
                               int source_stride,
                               T* restrict out_dist,
                               T* restrict out_disp,
                               int component_stride,
                               int iat,
                               int flip_mode = 0) const
  {
    T delta[3];
    load_displacement(pos, R0, source_stride, iat, delta);
    reduceInPlane(delta[0], delta[1]);
    store_displacement(delta, separation_length(delta[0], delta[1], delta[2]), out_dist, out_disp, component_stride, iat);
  }

  T minimumImageDistance(T dx, T dy, T dz) const
  {
    reduceInPlane(dx, dy);
    return separation_length(dx, dy, dz);
  }

private:
  /// Wrap the in-plane part of a separation so both fractional coordinates lie in [-1/2, 1/2].
  void reduceInPlane(T& dx, T& dy) const
  {
    T fractional[2] = {dx * g00 + dy * g10, dx * g01 + dy * g11};
    for (T& f : fractional)
      f -= round(f);

    dx = fractional[0] * r00 + fractional[1] * r10;
    dy = fractional[0] * r01 + fractional[1] * r11;
  }
};


template<class T>
struct DistanceTableBounds<T, 3, CELL_WIRE + LAYOUT_OFFSET>
{
  T inv_norm0, L0;

  template<typename LT>
  inline DistanceTableBounds(const BravaisCell<LT, 3>& lat) : inv_norm0(lat.inv_axis_length[0]), L0(lat.extents[0])
  {}
  template<typename PT, typename POS_SOA, typename OFFSET_SOA>
  void batchMinimumImage(const PT& pos,
                        const POS_SOA& R0,
                        T* restrict out_dist,
                        OFFSET_SOA& out_disp,
                        int first,
                        int last,
                        int flip_mode = 0) const
  {
    const T x0 = pos[0];
    const T y0 = pos[1];
    const T z0 = pos[2];

    const T* restrict px = R0.data(0);
    const T* restrict py = R0.data(1);
    const T* restrict pz = R0.data(2);

    T* restrict dx = out_disp.data(0);
    T* restrict dy = out_disp.data(1);
    T* restrict dz = out_disp.data(2);

#pragma omp simd aligned(out_dist, px, py, pz, dx, dy, dz : MC_SIMD_ALIGNMENT)
    for (int iat = first; iat < last; ++iat)
    {
      T x         = (px[iat] - x0) * inv_norm0;
      dx[iat]     = L0 * (x - round(x));
      dy[iat]     = py[iat] - y0;
      dz[iat]     = pz[iat] - z0;
      out_dist[iat] = std::sqrt(dx[iat] * dx[iat] + dy[iat] * dy[iat] + dz[iat] * dz[iat]);
    }
  }

  void batchMinimumImageOffload(const T pos[3],
                               const T* restrict R0,
                               int source_stride,
                               T* restrict out_dist,
                               T* restrict out_disp,
                               int component_stride,
                               int iat,
                               int flip_mode = 0) const
  {
    T delta[3];
    load_displacement(pos, R0, source_stride, iat, delta);
    delta[0] = fold_axis(delta[0], inv_norm0, L0);
    store_displacement(delta, separation_length(delta[0], delta[1], delta[2]), out_dist, out_disp, component_stride, iat);
  }

  T minimumImageDistance(T dx, T dy, T dz) const
  {
    dx = fold_axis(dx, inv_norm0, L0);
    return separation_length(dx, dy, dz);
  }
};

}

#endif
