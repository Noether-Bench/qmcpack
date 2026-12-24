

#ifndef SIMLIB_CUBIC_INTERP_GRID_H
#define SIMLIB_CUBIC_INTERP_GRID_H
#include "MathKernels/Radial/GridElemTraits.h"
#include "MathKernels/Radial/InterpOneDimSolvers.h"
#include <limits>

template<class T, unsigned GRID_KIND, unsigned BC>
struct CubicInterpGrid
{};

template<class T>
struct CubicInterpGrid<T, UNIFORM_1DGRID, PERIODIC_CONSTRAINTS>
{
  using coord_type     = typename GridElemTraits<T>::coord_type;
  using value_type     = typename GridElemTraits<T>::value_type;
  using container_type = std::vector<T>;
  int i0, i1, i2, i3;
  coord_type GridLower, GridUpper, GridStep, GridSpacingInv, GridSpacingInvSq, L, GridLengthInv;
  coord_type cachedPoint;
  coord_type tp[4];

  inline CubicInterpGrid() : cachedPoint(-10000) {}

  inline bool locateCell(coord_type x, int& i)
  {
    coord_type delta = x - GridLower;
    delta -= std::floor(delta * GridLengthInv) * L;
    i            = static_cast<int>(delta * GridSpacingInv);
    coord_type t = delta * GridSpacingInv - i;
    tp[0]        = t * t * t;
    tp[1]        = t * t;
    tp[2]        = t;
    tp[3]        = 1.0;
    return true;
  }

  void spline(coord_type start, coord_type end, const container_type& data, container_type& p, bool periodic_ends)
  {
    GridLower = start;
    GridUpper   = end;
    int N     = data.size();
    if (periodic_ends)
      N--;
    p.resize(N + 3);
    L             = end - start;
    GridLengthInv          = 1.0 / L;
    GridStep     = L / static_cast<T>(N);
    GridSpacingInv  = 1.0 / GridStep;
    GridSpacingInvSq = 1.0 / GridStep / GridStep;
    PeriodicSplineSolver1D<T>::apply(data, p, N);
    p[0]     = p[N];
    p[N + 1] = p[1];
    p[N + 2] = p[2];
  }
};

template<class T>
struct CubicInterpGrid<T, UNIFORM_1DGRID, SLOPE_CONSTRAINTS>
{
  using coord_type     = typename GridElemTraits<T>::coord_type;
  using value_type     = typename GridElemTraits<T>::value_type;
  using container_type = std::vector<T>;
  using size_t         = std::size_t;
  int GridPointCount;
  coord_type GridLower, GridUpper, GridStep, GridSpacingInv, GridSpacingInvSq, L, GridLengthInv;
  coord_type tp[4];

  inline CubicInterpGrid() {}

  inline bool locateCell(coord_type x, int& i)
  {
    if (x < GridLower || x > GridUpper)
      return false;
    coord_type delta = x - GridLower;
    delta -= std::floor(delta * GridLengthInv) * L;
    i            = static_cast<int>(delta * GridSpacingInv);
    coord_type t = delta * GridSpacingInv - i;
    tp[0]        = t * t * t;
    tp[1]        = t * t;
    tp[2]        = t;
    tp[3]        = 1.0;
    return true;
  }

  void defineGrid(coord_type start, coord_type end, size_t n)
  {
    GridPointCount          = n;
    L             = end - start;
    GridLengthInv          = 1.0 / L;
    GridStep     = L / static_cast<coord_type>(GridPointCount - 1);
    GridSpacingInv  = 1.0 / GridStep;
    GridSpacingInvSq = 1.0 / GridStep / GridStep;
    GridLower     = start;
    GridUpper       = end;
  }

  void spline(coord_type start, coord_type end, const container_type& data, container_type& p, bool periodic_ends)
  {
    defineGrid(start, end, data.size());
    p.resize(GridPointCount + 2);
    coord_type lowerBoundaryVals[] = {-3.0, 0.0, 3.0, 0.0};
    coord_type upperBoundaryVals[] = {-3.0, 0.0, 3.0, 0.0};
    lowerBoundaryVals[3]           = data[1] - data[0];
    upperBoundaryVals[3]           = data[GridPointCount - 1] - data[GridPointCount - 2];
    FirstDerivSplineSolver1D<coord_type>::apply(data, p, GridPointCount, lowerBoundaryVals, upperBoundaryVals);
  }

  void spline(coord_type start,
              coord_type end,
              value_type lowerSlope,
              value_type upperSlope,
              const container_type& data,
              container_type& p)
  {
    defineGrid(start, end, data.size());
    p.resize(GridPointCount + 2);
    coord_type lowerBoundaryVals[] = {-3.0, 0.0, 3.0, 0.0};
    coord_type upperBoundaryVals[] = {-3.0, 0.0, 3.0, 0.0};
    lowerBoundaryVals[3]           = lowerSlope * GridStep;
    upperBoundaryVals[3]           = upperSlope * GridStep;
    FirstDerivSplineSolver1D<coord_type>::apply(data, p, GridPointCount, lowerBoundaryVals, upperBoundaryVals);
  }
};
#endif
