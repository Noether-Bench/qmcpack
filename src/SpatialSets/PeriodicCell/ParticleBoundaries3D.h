

#ifndef SIMLIB_PARTICLE_BOUNDARIES_3D_H
#define SIMLIB_PARTICLE_BOUNDARIES_3D_H

#include <config.h>
#include "PeriodicCell/BravaisCell.h"
#include "CellAnalyzer.h"

namespace simlib
{
template<class T>
struct DistanceTableBounds<T, 3, BULK_ORTHO>
{
  T inv_norm0, L0, inv_len1, L1, inv_len2, L2, max_sq_radius, unused_pad;

  template<typename TT>
  inline DistanceTableBounds(const BravaisCell<TT, 3>& lat)
      : inv_norm0(lat.inv_axis_length[0]),
        L0(lat.extents[0]),
        inv_len1(lat.inv_axis_length[1]),
        L1(lat.extents[1]),
        inv_len2(lat.inv_axis_length[2]),
        L2(lat.extents[2]),
        max_sq_radius(lat.image_safe_radius_sq),
        unused_pad(T())
  {}

  inline void evaluate_sq_norms(FixedVector<T, 3>* restrict dr, T* restrict rr, int n)
  {
    for (int i = 0; i < n; ++i)
      rr[i] = apply_boundary(dr[i]);
  }

  inline T apply_boundary(FixedVector<T, 3>& pair_displacements) const
  {
    T x      = pair_displacements[0] * inv_norm0;
    pair_displacements[0] = L0 * (x - round(x));
    T y      = pair_displacements[1] * inv_len1;
    pair_displacements[1] = L1 * (y - round(y));
    T z      = pair_displacements[2] * inv_len2;
    pair_displacements[2] = L2 * (z - round(z));
    return pair_displacements[0] * pair_displacements[0] + pair_displacements[1] * pair_displacements[1] + pair_displacements[2] * pair_displacements[2];
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r, std::vector<T>& inv_radius) const
  {
    const int n = r.size();
    for (int i = 0; i < n; ++i)
      inv_radius[i] = apply_boundary(dr[i]);
    simd::sqrt(&inv_radius[0], &r[0], n);
    simd::inv(&r[0], &inv_radius[0], n);
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r) const
  {
    for (int i = 0; i < dr.size(); ++i)
      r[i] = dot(dr[i], dr[i]);
  }
};

template<class T>
struct DistanceTableBounds<T, 3, BULK_NOCORNER>
{
  T r00, r10, r20, r01, r11, r21, r02, r12, r22;
  T g00, g10, g20, g01, g11, g21, g02, g12, g22;
  DistanceTableBounds(const BravaisCell<T, 3>& lat)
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

  inline void evaluate_sq_norms(FixedVector<T, 3>* restrict dr, T* restrict rr, int n)
  {
    for (int i = 0; i < n; ++i)
      rr[i] = apply_boundary(dr[i]);
  }

  inline T apply_boundary(FixedVector<T, 3>& pair_displacements) const
  {
    FixedVector<T, 3> ar(pair_displacements[0] * g00 + pair_displacements[1] * g10 + pair_displacements[2] * g20,
                        pair_displacements[0] * g01 + pair_displacements[1] * g11 + pair_displacements[2] * g21,
                        pair_displacements[0] * g02 + pair_displacements[1] * g12 + pair_displacements[2] * g22);
    ar[0] -= round(ar[0]);
    ar[1] -= round(ar[1]);
    ar[2] -= round(ar[2]);
    pair_displacements[0] = ar[0] * r00 + ar[1] * r10 + ar[2] * r20;
    pair_displacements[1] = ar[0] * r01 + ar[1] * r11 + ar[2] * r21;
    pair_displacements[2] = ar[0] * r02 + ar[1] * r12 + ar[2] * r22;
    return pair_displacements[0] * pair_displacements[0] + pair_displacements[1] * pair_displacements[1] + pair_displacements[2] * pair_displacements[2];
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r, std::vector<T>& inv_radius) const
  {
    const int n = dr.size();
    for (int i = 0; i < n; ++i)
      inv_radius[i] = apply_boundary(dr[i]);
    simd::sqrt(&inv_radius[0], &r[0], n);
    simd::inv(&r[0], &inv_radius[0], n);
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r) const
  {
    for (int i = 0; i < dr.size(); ++i)
      r[i] = apply_boundary(dr[i]);
  }
};

template<class T>
struct DistanceTableBounds<T, 3, BULK_CORNER>
{
  T g00, g10, g20, g01, g11, g21, g02, g12, g22;
  FixedVector<FixedVector<T, 3>, 3> rb;
  std::vector<FixedVector<T, 3>> corner_shifts;

  template<typename TT>
  DistanceTableBounds(const BravaisCell<TT, 3>& lat)
  {
    rb[0] = lat.a(0);
    rb[1] = lat.a(1);
    rb[2] = lat.a(2);
    reduce_basis_vectors(rb);
    FullTensor<T, 3> rbt;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        rbt(i, j) = rb[i][j];
    FullTensor<T, 3> g = invert_tensor(rbt);
    T negative_one     = -1.0;
    corner_shifts.resize(8);
    corner_shifts[0] = 0.0;
    corner_shifts[1] = negative_one * (rb[0]);
    corner_shifts[2] = negative_one * (rb[1]);
    corner_shifts[3] = negative_one * (rb[2]);
    corner_shifts[4] = negative_one * (rb[0] + rb[1]);
    corner_shifts[5] = negative_one * (rb[0] + rb[2]);
    corner_shifts[6] = negative_one * (rb[1] + rb[2]);
    corner_shifts[7] = negative_one * (rb[0] + rb[1] + rb[2]);

    g00 = g(0);
    g10 = g(3);
    g20 = g(6);
    g01 = g(1);
    g11 = g(4);
    g21 = g(7);
    g02 = g(2);
    g12 = g(5);
    g22 = g(8);
  }

  inline void evaluate_sq_norms(FixedVector<T, 3>* restrict dr, T* restrict rr, int n)
  {
    for (int i = 0; i < n; ++i)
      rr[i] = apply_boundary(dr[i]);
  }

  inline T apply_boundary(FixedVector<T, 3>& pair_displacements) const
  {
    FixedVector<T, 3> ar(pair_displacements[0] * g00 + pair_displacements[1] * g10 + pair_displacements[2] * g20,
                        pair_displacements[0] * g01 + pair_displacements[1] * g11 + pair_displacements[2] * g21,
                        pair_displacements[0] * g02 + pair_displacements[1] * g12 + pair_displacements[2] * g22);
    ar[0] = -std::floor(ar[0]);
    ar[1] = -std::floor(ar[1]);
    ar[2] = -std::floor(ar[2]);
    pair_displacements += ar[0] * rb[0] + ar[1] * rb[1] + ar[2] * rb[2];
    T best_sq_dist  = dot(pair_displacements, pair_displacements);
    int lo_idx = 0;
    for (int i = 1; i < corner_shifts.size(); ++i)
    {
      FixedVector<T, 3> tv = pair_displacements + corner_shifts[i];
      T r2                = dot(tv, tv);
      if (r2 < best_sq_dist)
      {
        best_sq_dist = r2;
        lo_idx  = i;
      }
    }
    if (lo_idx > 0)
      pair_displacements += corner_shifts[lo_idx];
    return best_sq_dist;
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r, std::vector<T>& inv_radius) const
  {
    const int n = dr.size();
    for (int i = 0; i < n; ++i)
      inv_radius[i] = apply_boundary(dr[i]);
    simd::sqrt(&inv_radius[0], &r[0], n);
    simd::inv(&r[0], &inv_radius[0], n);
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r) const
  {
    for (int i = 0; i < dr.size(); ++i)
      r[i] = apply_boundary(dr[i]);
  }
};


template<class T>
struct DistanceTableBounds<T, 3, SLAB_CORNER>
{
  T g00, g10, g01, g11;
  FixedVector<FixedVector<T, 3>, 3> rb;
  std::vector<FixedVector<T, 3>> corner_shifts;

  DistanceTableBounds(const BravaisCell<T, 3>& lat)
  {
    rb[0]      = lat.a(0);
    rb[1]      = lat.a(1);
    rb[2]      = lat.a(2);
    g00        = lat.G(0);
    g10        = lat.G(3);
    g01        = lat.G(1);
    g11        = lat.G(4);
    T negative_one = -1.0;
    corner_shifts.resize(4);
    corner_shifts[0] = 0.0;
    corner_shifts[1] = negative_one * (rb[0]);
    corner_shifts[2] = negative_one * (rb[1]);
    corner_shifts[3] = negative_one * (rb[0] + rb[1]);
  }

  inline void evaluate_sq_norms(FixedVector<T, 3>* restrict dr, T* restrict rr, int n)
  {
    for (int i = 0; i < n; ++i)
      rr[i] = apply_boundary(dr[i]);
  }

  inline T apply_boundary(FixedVector<T, 3>& pair_displacements) const
  {
    FixedVector<T, 2> ar(pair_displacements[0] * g00 + pair_displacements[1] * g10, pair_displacements[0] * g01 + pair_displacements[1] * g11);
    ar[0] -= std::floor(ar[0]);
    ar[1] -= std::floor(ar[1]);
    pair_displacements += ar[0] * rb[0] + ar[1] * rb[1];
    T best_sq_dist  = dot(pair_displacements, pair_displacements);
    int lo_idx = 0;
    for (int i = 1; i < corner_shifts.size(); ++i)
    {
      FixedVector<T, 3> tv = pair_displacements + corner_shifts[i];
      T r2                = dot(tv, tv);
      if (r2 < best_sq_dist)
      {
        best_sq_dist = r2;
        lo_idx  = i;
      }
    }
    if (lo_idx > 0)
      pair_displacements += corner_shifts[lo_idx];
    return best_sq_dist;
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r, std::vector<T>& inv_radius) const
  {
    const int n = dr.size();
    for (int i = 0; i < n; ++i)
      inv_radius[i] = apply_boundary(dr[i]);
    simd::sqrt(&inv_radius[0], &r[0], n);
    simd::inv(&r[0], &inv_radius[0], n);
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r) const
  {
    for (int i = 0; i < dr.size(); ++i)
      r[i] = apply_boundary(dr[i]);
  }
};

template<class T>
struct DistanceTableBounds<T, 3, SLAB_ORTHO>
{
  T inv_norm0, L0, inv_len1, L1;

  inline DistanceTableBounds(const BravaisCell<T, 3>& lat)
      : inv_norm0(lat.inv_axis_length[0]), L0(lat.extents[0]), inv_len1(lat.inv_axis_length[1]), L1(lat.extents[1])
  {}

  inline void evaluate_sq_norms(FixedVector<T, 3>* restrict dr, T* restrict rr, int n)
  {
    for (int i = 0; i < n; ++i)
      rr[i] = apply_boundary(dr[i]);
  }

  inline T apply_boundary(FixedVector<T, 3>& pair_displacements) const
  {
    T x      = pair_displacements[0] * inv_norm0;
    pair_displacements[0] = L0 * (x - round(x));
    T y      = pair_displacements[1] * inv_len1;
    pair_displacements[1] = L1 * (y - round(y));
    return pair_displacements[0] * pair_displacements[0] + pair_displacements[1] * pair_displacements[1] + pair_displacements[2] * pair_displacements[2];
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r, std::vector<T>& inv_radius) const
  {
    const int n = r.size();
    for (int i = 0; i < n; ++i)
      inv_radius[i] = apply_boundary(dr[i]);
    simd::sqrt(&inv_radius[0], &r[0], n);
    simd::inv(&r[0], &inv_radius[0], n);
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r) const
  {
    for (int i = 0; i < dr.size(); ++i)
      r[i] = dot(dr[i], dr[i]);
  }
};

template<class T>
struct DistanceTableBounds<T, 3, SLAB_NOCORNER>
{
  T r00, r10, r01, r11;
  T g00, g10, g01, g11;
  DistanceTableBounds(const BravaisCell<T, 3>& lat)
      : r00(lat.R(0)),
        r10(lat.R(3)),
        r01(lat.R(1)),
        r11(lat.R(4)),
        g00(lat.G(0)),
        g10(lat.G(3)),
        g01(lat.G(1)),
        g11(lat.G(4))
  {}

  inline void evaluate_sq_norms(FixedVector<T, 3>* restrict dr, T* restrict rr, int n)
  {
    for (int i = 0; i < n; ++i)
      rr[i] = apply_boundary(dr[i]);
  }

  inline T apply_boundary(FixedVector<T, 3>& pair_displacements) const
  {
    FixedVector<T, 2> ar(pair_displacements[0] * g00 + pair_displacements[1] * g10, pair_displacements[0] * g01 + pair_displacements[1] * g11);
    ar[0] -= round(ar[0]);
    ar[1] -= round(ar[1]);
    pair_displacements[0] = ar[0] * r00 + ar[1] * r10;
    pair_displacements[1] = ar[0] * r01 + ar[1] * r11;
    return pair_displacements[0] * pair_displacements[0] + pair_displacements[1] * pair_displacements[1] + pair_displacements[2] * pair_displacements[2];
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r, std::vector<T>& inv_radius) const
  {
    const int n = dr.size();
    for (int i = 0; i < n; ++i)
      inv_radius[i] = apply_boundary(dr[i]);
    simd::sqrt(&inv_radius[0], &r[0], n);
    simd::inv(&r[0], &inv_radius[0], n);
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r) const
  {
    for (int i = 0; i < dr.size(); ++i)
      r[i] = apply_boundary(dr[i]);
  }
};


template<class T>
struct DistanceTableBounds<T, 3, CELL_WIRE>
{
  T inv_norm0, L0;

  inline DistanceTableBounds(const BravaisCell<T, 3>& lat) : inv_norm0(lat.inv_axis_length[0]), L0(lat.extents[0]) {}

  inline void evaluate_sq_norms(FixedVector<T, 3>* restrict dr, T* restrict rr, int n)
  {
    for (int i = 0; i < n; ++i)
      rr[i] = apply_boundary(dr[i]);
  }

  inline T apply_boundary(FixedVector<T, 3>& pair_displacements) const
  {
    T x      = pair_displacements[0] * inv_norm0;
    pair_displacements[0] = L0 * (x - round(x));
    return pair_displacements[0] * pair_displacements[0] + pair_displacements[1] * pair_displacements[1] + pair_displacements[2] * pair_displacements[2];
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r, std::vector<T>& inv_radius) const
  {
    const int n = r.size();
    for (int i = 0; i < n; ++i)
      inv_radius[i] = apply_boundary(dr[i]);
    simd::sqrt(&inv_radius[0], &r[0], n);
    simd::inv(&r[0], &inv_radius[0], n);
  }

  inline void apply_boundary(std::vector<FixedVector<T, 3>>& dr, std::vector<T>& r) const
  {
    for (int i = 0; i < dr.size(); ++i)
      r[i] = dot(dr[i], dr[i]);
  }
};


}

#endif
