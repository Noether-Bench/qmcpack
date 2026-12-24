
#ifndef SPLINE_BASE_H
#define SPLINE_BASE_H

#define COALESCE_WIDTH 16

#include "config.h"




enum boundary_kind
{
  CYCLIC,
  BC_FIRST_DERIV,
  BC_SECOND_DERIV,
  CLAMPED,
  ZERO_CURVATURE,
  SIGN_FLIP_PERIODIC
};
enum spline_code
{
  U1D,
  U3D,
  PACKED_1D,
  PACKED_3D
};
enum storage_type
{
  STORE_SINGLE,
  STORE_DOUBLE
};

struct BoundarySpec_s
{
  boundary_kind left_kind, rBoundCode;
  float left_value, rightVal;
};

struct BoundarySpec_d
{
  boundary_kind left_kind, rBoundCode;
  double left_value, rightVal;
};


struct UniformAxis
{
  double start, end;
  int num;

  double delta, inv_step;
};

struct CubicSpline
{
  spline_code layout_code;
  storage_type storage_code;
  void* restrict param_vec;
};

void release_spline_any(void* spline);

#endif
