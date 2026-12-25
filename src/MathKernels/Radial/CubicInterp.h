

#ifndef SIMLIB_CUBIC_INTERP_H
#define SIMLIB_CUBIC_INTERP_H

#include "MathKernels/Radial/CubicInterpGrid.h"

template<class T, unsigned GRID_KIND, unsigned BC>
struct CubicInterp : public CubicInterpGrid<T, GRID_KIND, BC>
{
  using coord_type     = typename CubicInterpGrid<T, GRID_KIND, BC>::coord_type;
  using value_type     = typename CubicInterpGrid<T, GRID_KIND, BC>::value_type;
  using container_type = typename CubicInterpGrid<T, GRID_KIND, BC>::container_type;

  using CubicInterpGrid<T, GRID_KIND, BC>::tp;
  using CubicInterpGrid<T, GRID_KIND, BC>::GridSpacingInv;
  using CubicInterpGrid<T, GRID_KIND, BC>::GridSpacingInvSq;

  int i0, i1, i2, i3;
  value_type OutOfRangeValue;
  coord_type A[16], dA[12], d2A[8], d3A[4];
  container_type P;

  inline CubicInterp() : OutOfRangeValue(0.0)
  {
    A[0]   = -1.0 / 6.0;
    A[1]   = 3.0 / 6.0;
    A[2]   = -3.0 / 6.0;
    A[3]   = 1.0 / 6.0;
    A[4]   = 3.0 / 6.0;
    A[5]   = -6.0 / 6.0;
    A[6]   = 3.0 / 6.0;
    A[7]   = 0.0 / 6.0;
    A[8]   = -3.0 / 6.0;
    A[9]   = 0.0 / 6.0;
    A[10]  = 3.0 / 6.0;
    A[11]  = 0.0 / 6.0;
    A[12]  = 1.0 / 6.0;
    A[13]  = 4.0 / 6.0;
    A[14]  = 1.0 / 6.0;
    A[15]  = 0.0 / 6.0;
    dA[0]  = -0.5;
    dA[1]  = 1.5;
    dA[2]  = -1.5;
    dA[3]  = 0.5;
    dA[4]  = 1.0;
    dA[5]  = -2.0;
    dA[6]  = 1.0;
    dA[7]  = 0.0;
    dA[8]  = -0.5;
    dA[9]  = 0.0;
    dA[10] = 0.5;
    dA[11] = 0.0;
    d2A[0] = -1.0;
    d2A[1] = 3.0;
    d2A[2] = -3.0;
    d2A[3] = 1.0;
    d2A[4] = 1.0;
    d2A[5] = -2.0;
    d2A[6] = 1.0;
    d2A[7] = 0.0;
    d3A[0] = -1.0;
    d3A[1] = 3.0;
    d3A[2] = -3.0;
    d3A[3] = 1.0;
  }

  inline value_type getSlope(coord_type x)
  {
    if (this->locateCell(x, i0))
      return cubicSlope(P[i0], P[i0 + 1], P[i0 + 2], P[i0 + 3]);
    else
      return OutOfRangeValue;
  }

  inline value_type getCurvature(coord_type x)
  {
    if (this->locateCell(x, i0))
      return cubicCurvature(P[i0], P[i0 + 1], P[i0 + 2], P[i0 + 3]);
    else
      return OutOfRangeValue;
  }

  inline value_type getCurvatureRate(coord_type x)
  {
    if (this->locateCell(x, i0))
      return GridSpacingInv * GridSpacingInv * GridSpacingInv *
          (tp[3] * (d2A[0] * P[i0] + d2A[1] * P[i1] + d2A[2] * P[i2] + d2A[3] * P[i3]));
    else
      return OutOfRangeValue;
  }

  inline value_type valueAt(coord_type x)
  {
    if (this->locateCell(x, i0))
      return cubicValue(P[i0], P[i0 + 1], P[i0 + 2], P[i0 + 3]);
    else
      return OutOfRangeValue;
  }

  inline value_type evaluateSpline(T x)
  {
    if (this->locateCell(x, i0))
      return cubicValue(P[i0], P[i0 + 1], P[i0 + 2], P[i0 + 3]);
    else
      return OutOfRangeValue;
  }

  inline value_type evaluateSpline(coord_type x, value_type& dy, value_type& d2y)
  {
    if (this->locateCell(x, i0))
    {
      return cubicValueAndDerivs(P[i0], P[i0 + 1], P[i0 + 2], P[i0 + 3], dy, d2y);
    }
    else
    {
      dy  = 0.0;
      d2y = 0.0;
      return OutOfRangeValue;
    }
  }

  inline value_type cubicValue(value_type p0, value_type p1, value_type p2, value_type p3)
  {
    const coord_type invSix = 1.0 / 6.0;
    return invSix *
        (tp[0] * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) + tp[1] * (3.0 * p0 - 6.0 * p1 + 3.0 * p2) +
         tp[2] * (-3.0 * p0 + 3.0 * p2) + tp[3] * (p0 + 4.0 * p1 + p2));
  }

  inline value_type cubicValueAndDerivs(value_type p0,
                                value_type p1,
                                value_type p2,
                                value_type p3,
                                value_type& dy,
                                value_type& d2y)
  {
    dy = GridSpacingInv *
        (tp[1] * (-0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3) + tp[2] * (p0 - 2.0 * p1 + p2) +
         tp[3] * (-0.5 * p0 + 0.5 * p2));
    d2y = GridSpacingInvSq * (tp[2] * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) + tp[3] * (p0 - 2.0 * p1 + p2));
    const coord_type invSix = 1.0 / 6.0;
    return invSix *
        (tp[0] * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) + tp[1] * (3.0 * p0 - 6.0 * p1 + 3.0 * p2) +
         tp[2] * (-3.0 * p0 + 3.0 * p2) + tp[3] * (p0 + 4.0 * p1 + p2));
  }

  void Init(coord_type start, coord_type end, const container_type& gridValues, bool periodic_ends)
  {
    this->spline(start, end, gridValues, P, periodic_ends);
  }

  void Init(coord_type start, coord_type end, const container_type& gridValues, bool periodic_ends, T yp1, T ypn)
  {
    this->spline(start, end, yp1, ypn, gridValues, P);
  }

  inline value_type operator()(T x) { return valueAt(x); }

  inline value_type cubicSlope(value_type p0, value_type p1, value_type p2, value_type p3)
  {
    return GridSpacingInv *
        (tp[1] * (-0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3) + tp[2] * (p0 - 2.0 * p1 + p2) +
         tp[3] * (-0.5 * p0 + 0.5 * p2));
  }

  inline value_type cubicCurvature(value_type p0, value_type p1, value_type p2, value_type p3)
  {
    return GridSpacingInvSq * (tp[2] * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) + tp[3] * (p0 - 2.0 * p1 + p2));
  }
};


#endif
