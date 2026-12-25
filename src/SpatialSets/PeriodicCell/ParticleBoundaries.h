

#ifndef SIMLIB_PARTICLE_BOUNDARIES_H
#define SIMLIB_PARTICLE_BOUNDARIES_H

#include <config.h>
#include "CPU/VECTORIZED/vector_math.hpp"
#include "PeriodicCell/BravaisCell.h"

namespace simlib
{
template<int N, unsigned D>
struct CompileTimePower
{
  enum
  {
    value = N * CompileTimePower<N, D - 1>::value
  };
};

template<int N>
struct CompileTimePower<N, 0>
{
  enum
  {
    value = 1
  };
};

template<class T, unsigned D, int SC>
struct DistanceTableBounds
{
  template<typename TT>
  inline DistanceTableBounds(const BravaisCell<TT, D>& lat) {}

  inline T apply_boundary(FixedVector<T, D>& pair_displacements) const { return dot(pair_displacements, pair_displacements); }

  inline void apply_boundary(std::vector<FixedVector<T, D>>& dr, std::vector<T>& r, std::vector<T>& inv_radius) const
  {
    const int n = dr.size();
    for (int i = 0; i < n; ++i)
      inv_radius[i] = dot(dr[i], dr[i]);
    simd::sqrt(&inv_radius[0], &r[0], n);
    simd::inv(&r[0], &inv_radius[0], n);
  }

  inline void apply_boundary(std::vector<FixedVector<T, D>>& dr, std::vector<T>& r) const
  {
    for (int i = 0; i < dr.size(); ++i)
      r[i] = std::sqrt(dot(dr[i], dr[i]));
  }

  inline void evaluate_sq_norms(FixedVector<T, D>* restrict dr, T* restrict rr, int n)
  {
    for (int i = 0; i < n; ++i)
      rr[i] = dot(dr[i], dr[i]);
  }
};

}

#include "PeriodicCell/ParticleBoundaries3D.h"

#endif
