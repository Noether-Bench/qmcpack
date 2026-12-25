
#ifndef SIMLIB_SPHERICAL_JL_H
#define SIMLIB_SPHERICAL_JL_H

#include <cmath>
namespace simlib
{
template<typename T>
void fill_spherical_jl_cpu(const int max_l, const T x, T* jl)
{
  if (max_l < 0)
    throw std::runtime_error("Negative max_l not permitted!");
  else if (x < 0)
    throw std::runtime_error("Negative x not permitted!");
  else if (x == 0.0)
  {
    std::fill(jl, jl + max_l + 1, T(0.0));
    jl[0] = T(1.0);
  }
  else if (x < 0.00024)
  {
    const double cunit(1);
    double inv_factor_prod = cunit;
    double x_l            = cunit;
    for (int l = 0; l <= max_l; l++)
    {
      jl[l]            = x_l * inv_factor_prod;
      const double inv = cunit / (2 * l + 3);
      jl[l]          *= cunit - 0.5 * x * x * inv;
      inv_factor_prod *= inv;
      x_l            *= x;
    }
  }
  else
  {
    const double cunit(1);
    const double const_two(2);
    double XI(cunit / x);
    double W(XI * const_two);
    double F(cunit);
    double FP((max_l + 1) * XI);
    double B(FP * const_two + XI);
    double D(cunit / B);
    double DEL(-D);
    FP += DEL;

    do
    {
      B += W;
      D = cunit / (B - D);
      DEL *= (B * D - cunit);
      FP += DEL;
      if (D < 0.0)
        F = -F;
    } while (std::fabs(DEL) >= std::fabs(FP) * 1.19209e-07);

    FP *= F;
    jl[0] = F;

    if (max_l > 0)
    {
      double PL = max_l * XI;
      jl[max_l]  = F;
      for (int L = max_l; L >= 1; L--)
      {
        jl[L - 1] = PL * jl[L] + FP;
        FP        = PL * jl[L - 1] - jl[L];
        PL -= XI;
      }
      F = jl[0];
    }

    W = XI / std::hypot(FP, F);
    for (int L = 0; L <= max_l; L++)
      jl[L] *= W;
  }
}

}

#endif
