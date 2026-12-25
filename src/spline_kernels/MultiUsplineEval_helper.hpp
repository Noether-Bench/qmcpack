#ifndef SPLINE_KERNELS_MULTI_USPLINE_EVAL_HELPER_HPP
#define SPLINE_KERNELS_MULTI_USPLINE_EVAL_HELPER_HPP

#include <cmath>
#include <algorithm>
#include "spline_storage_traits.hpp"
#include "spline_kernels/UsplineBasis.hpp"
#include "MathKernels/SplinePosition.hpp"

namespace spline_kernels
{

/// Knot index i of x on a uniform axis, and the offset t of x past this knot as a fraction of one knot gap.
template<typename T, typename AXIS>
inline void locateOnAxis(const AXIS& axis, T x, int& i, T& t)
{
  x -= axis.start;
  simlib::splitSplinePosition(i, t, x * axis.inv_step, axis.num - 1);
}

/// Knot index of x on one axis and the four B-spline factors at x.
template<typename T, typename AXIS>
inline void axisWeights(const AXIS& axis, T x, int& i, T w[4])
{
  T t;
  locateOnAxis(axis, x, i, t);
  UsplineBasis<T>::compute_basis_weights(w, t);
}

/// As above, with their first and second derivatives.
template<typename T, typename AXIS>
inline void axisWeights(const AXIS& axis, T x, int& i, T w[4], T dw[4], T d2w[4])
{
  T t;
  locateOnAxis(axis, x, i, t);
  UsplineBasis<T>::compute_basis_weights(w, dw, d2w, t);
}

template<typename ST, typename T>
inline void locateCellFraction(
    const typename simlib::spline_storage_traits<ST, 3>::SplineTable* restrict spline_m,
    T x,
    T y,
    T z,
    int& ix,
    int& iy,
    int& iz,
    T a[4],
    T b[4],
    T c[4])
{
  axisWeights(spline_m->x_axis, x, ix, a);
  axisWeights(spline_m->y_axis, y, iy, b);
  axisWeights(spline_m->z_axis, z, iz, c);
}

template<typename ST, typename T>
inline void locateCellFraction(
    const typename simlib::spline_storage_traits<ST, 3>::SplineTable* restrict spline_m,
    T x,
    T y,
    T z,
    int& ix,
    int& iy,
    int& iz,
    T a[4],
    T b[4],
    T c[4],
    T da[4],
    T db[4],
    T dc[4],
    T d2a[4],
    T d2b[4],
    T d2c[4])
{
  axisWeights(spline_m->x_axis, x, ix, a, da, d2a);
  axisWeights(spline_m->y_axis, y, iy, b, db, d2b);
  axisWeights(spline_m->z_axis, z, iz, c, dc, d2c);
}

}

#endif
