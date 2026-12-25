
#ifndef MULTI_UNIFORM_SPLINE_COPY_H
#define MULTI_UNIFORM_SPLINE_COPY_H

#include "spline_base.h"
#include "uspline_structs.h"
#include "multi_uniform_spline_structs.h"



void copy_UniformSpline_1d_d(multi_UniformSpline_1d_d* dest_spline, int i, const UniformSpline_1d_d* source_spline, const int offset, const int N);

void copy_UniformSpline_1d_d_s(multi_UniformSpline_1d_s* dest_spline,
                          int i,
                          const UniformSpline_1d_d* source_spline,
                          const int offset,
                          const int N);

#endif
