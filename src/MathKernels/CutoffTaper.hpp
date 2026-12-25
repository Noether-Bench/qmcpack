
#ifndef SIMLIB_CUTOFF_TAPER_H
#define SIMLIB_CUTOFF_TAPER_H

namespace simlib
{

enum class taper_shapes
{
  TANH_SHAPE = 0,
  NESTED_COS,
  LINEAR_RAMP
};

template<typename T>
T eval_taper(taper_shapes shape_id, T x, T& dx, T& d2x);

extern template float eval_taper(taper_shapes shape_id, float x, float& dx, float& d2x);
extern template double eval_taper(taper_shapes shape_id, double x, double& dx, double& d2x);
}

#endif
