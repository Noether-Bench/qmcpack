
#ifndef SPLINE_BUILD_H
#define SPLINE_BUILD_H

#include "spline_base.h"
#include "uspline_structs.h"



UniformSpline_1d_d* make_uniform_1d_d(UniformAxis x_axis, BoundarySpec_d xBC, double* data);

UniformSpline_3d_d* make_uniform_3d_d(UniformAxis x_axis,
                                    UniformAxis y_axis,
                                    UniformAxis z_axis,
                                    BoundarySpec_d xBC,
                                    BoundarySpec_d yBC,
                                    BoundarySpec_d zBC,
                                    double* data);

void refit_uniform_3d_d(UniformSpline_3d_d* spline, double* data);

#endif
