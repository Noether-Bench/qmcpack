
#ifndef UNIFORM_SPLINE_STRUCTS_STD_H
#define UNIFORM_SPLINE_STRUCTS_STD_H
#include <cstddef>
#include "spline_base.h"

struct UniformSpline_1d_s
{
  spline_code spline_kind;
  storage_type scalar_type;
  float* restrict param_vec;
  UniformAxis x_axis;
  BoundarySpec_s xBC;
};


struct UniformSpline_3d_s
{
  spline_code spline_kind;
  storage_type scalar_type;
  float* restrict param_vec;
  int x_pitch, y_coef_stride;
  UniformAxis x_axis, y_axis, z_axis;
  BoundarySpec_s xBC, yBC, zBC;
  size_t coef_count;
};


struct UniformSpline_1d_d
{
  spline_code spline_kind;
  storage_type scalar_type;
  double* restrict param_vec;
  UniformAxis x_axis;
  BoundarySpec_d xBC;
};


struct UniformSpline_3d_d
{
  spline_code spline_kind;
  storage_type scalar_type;
  double* restrict param_vec;
  int x_pitch, y_coef_stride;
  UniformAxis x_axis, y_axis, z_axis;
  BoundarySpec_d xBC, yBC, zBC;
  size_t coef_count;
};

#endif
