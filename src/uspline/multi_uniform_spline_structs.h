
#ifndef MULTI_UNIFORM_SPLINE_STRUCTS_STD_H
#define MULTI_UNIFORM_SPLINE_STRUCTS_STD_H

#include <cstddef>
#include <cstdint>

struct multi_UniformSpline_1d_s
{
  spline_code spline_kind;
  storage_type scalar_type;
  float* restrict param_vec;
  intptr_t x_pitch;
  UniformAxis x_axis;
  BoundarySpec_s xBC;
  int aligned_spline_count;
  size_t coef_count;
};


struct multi_UniformSpline_3d_s
{
  spline_code spline_kind;
  storage_type scalar_type;
  float* restrict param_vec;
  intptr_t x_pitch, y_coef_stride, z_step;
  UniformAxis x_axis, y_axis, z_axis;
  BoundarySpec_s xBC, yBC, zBC;
  int aligned_spline_count;
  size_t coef_count;
};


struct multi_UniformSpline_1d_d
{
  spline_code spline_kind;
  storage_type scalar_type;
  double* restrict param_vec;
  intptr_t x_pitch;
  UniformAxis x_axis;
  BoundarySpec_d xBC;
  int aligned_spline_count;
  size_t coef_count;
};


struct multi_UniformSpline_3d_d
{
  spline_code spline_kind;
  storage_type scalar_type;
  double* restrict param_vec;
  intptr_t x_pitch, y_coef_stride, z_step;
  UniformAxis x_axis, y_axis, z_axis;
  BoundarySpec_d xBC, yBC, zBC;
  int aligned_spline_count;
  size_t coef_count;
};

#endif
