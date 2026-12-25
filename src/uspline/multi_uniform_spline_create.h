
#ifndef MULTI_UNIFORM_SPLINE_CREATE_H
#define MULTI_UNIFORM_SPLINE_CREATE_H

#include "spline_base.h"
#include "multi_uniform_spline_structs.h"



multi_UniformSpline_1d_s* create_multi_UniformSpline_1d_s(UniformAxis x_axis, BoundarySpec_s xBC, int aligned_spline_count);


multi_UniformSpline_1d_d* create_multi_UniformSpline_1d_d(UniformAxis x_axis, BoundarySpec_d xBC, int aligned_spline_count);

#endif
