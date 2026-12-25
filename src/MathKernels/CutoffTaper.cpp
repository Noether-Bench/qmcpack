
#include <stdexcept>

#include "CPU/math.hpp"
#include "CutoffTaper.hpp"

namespace simlib
{

template<typename T>
T eval_taper(taper_shapes shape_id, T x, T& dx, T& d2x)
{
  if (x < 0)
  {
    dx = d2x = T(0);
    return T(1);
  }
  else if (x >= 1)
  {
    dx = d2x = T(0);
    return T(0);
  }
  else if (shape_id == taper_shapes::TANH_SHAPE)
  {
    const T cunit(1), half_const(0.5), alpha(2);
    const T tanh_val    = std::tanh((x - half_const) * alpha);
    const T tanh_deriv = cunit - tanh_val * tanh_val;

    dx  = -half_const * alpha * tanh_deriv;
    d2x = alpha * alpha * tanh_val * tanh_deriv;
    return half_const * (cunit - tanh_val);
  }
  else if (shape_id == taper_shapes::NESTED_COS)
  {
    const T half_const(0.5), cunit(1), half_pi(M_PI * half_const), pi_squared_half(M_PI * M_PI * half_const);
    T s, c, sin_outer, ccos;
    simlib::sincos(T(M_PI) * x, &s, &c);
    simlib::sincos(half_pi * (cunit - c), &sin_outer, &ccos);

    dx  = -half_const * pi_squared_half * sin_outer * s;
    d2x = -half_pi * pi_squared_half * (ccos * half_pi * s * s + sin_outer * c);
    return half_const * (cunit + ccos);
  }
  else if (shape_id == taper_shapes::LINEAR_RAMP)
  {
    dx  = T(-1);
    d2x = T(0);
    return T(1) - x;
  }
  else
    throw std::runtime_error("Unknown smooth function!");
}

template float eval_taper(taper_shapes shape_id, float x, float& dx, float& d2x);
template double eval_taper(taper_shapes shape_id, double x, double& dx, double& d2x);

}


