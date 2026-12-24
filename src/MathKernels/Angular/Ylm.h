

#ifndef SIMLIB_SPH_HARM_H
#define SIMLIB_SPH_HARM_H

#include <cmath>
#include <complex>
#include "CoreContainers/FixedVector.h"
#include "config/stdlib/MathDefs.h"

namespace simlib
{
template<typename T>
inline T LegendrePolynomial(int l, T x)
{
  if (l == 0)
    return 1.0;
  else
  {
    T sqt     = std::sqrt(1.0 - x) * std::sqrt(1.0 + x);
    T val     = 1.0;
    T doubleFactorial = 1.0;
    for (int i = 1; i <= l; i++)
    {
      val *= -sqt;
      val *= doubleFactorial;
      doubleFactorial += 2.0;
    }
    return val;
  }
}

template<typename T>
inline T AssociatedLegendre(int l, int m, T x)
{
  if (m < 0)
  {
    m        = std::abs(m);
    T posOrderValue = AssociatedLegendre(l, m, x);
    T sign   = (m % 2 == 0) ? 1.0 : -1.0;
    T minusFactorial  = 1.0;
    for (int i = 2; i <= (l - m); i++)
      minusFactorial *= static_cast<T>(i);
    T plusFactorial = 1.0;
    for (int i = 2; i <= (l + m); i++)
      plusFactorial *= static_cast<T>(i);
    return posOrderValue * sign * minusFactorial / plusFactorial;
  }
  T pmm   = LegendrePolynomial(m, x);
  T diagPlusOne = x * (2 * m + 1) * pmm;
  if (m == l)
    return pmm;
  else if (l == (m + 1))
    return diagPlusOne;
  else
  {
    T RecurPrev2 = pmm;
    T RecurPrev1 = diagPlusOne;
    T Pl    = 0;
    for (int i = m + 2; i <= l; i++)
    {
      Pl    = (1.0 / static_cast<T>(i - m)) * (x * (2 * i - 1) * RecurPrev1 - (i + m - 1) * RecurPrev2);
      RecurPrev2 = RecurPrev1;
      RecurPrev1 = Pl;
    }
    return Pl;
  }
}

template<typename T>
inline std::complex<T> Ylm(int l, int m, const FixedVector<T, 3>& r)
{
  T cosPolar = r[0];
  T phi      = std::atan2(r[2], r[1]);
  int lmm    = l - m;
  int lpm    = l + m;
  T minusFactorial    = 1.0;
  T plusFactorial    = 1.0;
  for (int i = lmm; i > 0; i--)
    minusFactorial *= static_cast<T>(i);
  for (int i = lpm; i > 0; i--)
    plusFactorial *= static_cast<T>(i);
  T normCoeff = std::sqrt(static_cast<T>(2 * l + 1) * minusFactorial / (4.0 * M_PI * plusFactorial));
  normCoeff *= AssociatedLegendre(l, m, cosPolar);
  return std::complex<T>(normCoeff * std::cos(m * phi), normCoeff * std::sin(m * phi));
}

template<typename T>
inline void sphHarmAngleGrad(const int l,
                              const int m,
                              const FixedVector<T, 3>& r,
                              std::complex<T>& polar_slope,
                              std::complex<T>& azimuth_slope,
                              const bool conj)
{
  T theta                = std::acos(r[0]);
  T phi                  = std::atan2(r[2], r[1]);
  std::complex<T> negPhaseExp = std::complex<T>(std::cos(phi), -std::sin(phi));
  polar_slope            = static_cast<T>(m) / std::tan(theta) * Ylm(l, m, r);
  polar_slope += std::sqrt(static_cast<T>((l - m) * (l + m + 1))) * negPhaseExp * Ylm(l, m + 1, r);
  azimuth_slope = std::complex<T>(0.0, static_cast<T>(m)) * Ylm(l, m, r);
  if (conj)
  {
    polar_slope = std::conj(polar_slope);
    azimuth_slope   = std::conj(azimuth_slope);
  }
}

template<typename T>
inline std::complex<T> sphHarmValue(const int l, const int m, const FixedVector<T, 3>& r)
{
  FixedVector<T, 3> unit_direction;
  T norm  = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
  unit_direction[0] = r[2] / norm;
  unit_direction[1] = r[0] / norm;
  unit_direction[2] = r[1] / norm;
  return Ylm(l, m, unit_direction);
}

template<typename T>
inline void sphHarmGradient(const int l,
                                  const int m,
                                  const FixedVector<T, 3>& r,
                                  FixedVector<std::complex<T>, 3>& per_ion_gradient)
{
  FixedVector<T, 3> unit_direction;
  T norm  = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
  unit_direction[0] = r[2] / norm;
  unit_direction[1] = r[0] / norm;
  unit_direction[2] = r[1] / norm;
  std::complex<T> dth, dph;
  sphHarmAngleGrad(l, m, unit_direction, dth, dph, false);

  T polar_grad_x = r[0] * r[2] / (norm * norm * std::sqrt(r[0] * r[0] + r[1] * r[1]));
  T azimuth_grad_x = -r[1] / (r[0] * r[0] + r[1] * r[1]);
  T polar_grad_y = r[1] * r[2] / (norm * norm * std::sqrt(r[0] * r[0] + r[1] * r[1]));
  T azimuth_grad_y = r[0] / (r[0] * r[0] + r[1] * r[1]);
  T polar_grad_z = -std::sqrt(r[0] * r[0] + r[1] * r[1]) / (norm * norm);
  T azimuth_grad_z = 0;

  per_ion_gradient[0] = dth * polar_grad_x + dph * azimuth_grad_x;
  per_ion_gradient[1] = dth * polar_grad_y + dph * azimuth_grad_y;
  per_ion_gradient[2] = dth * polar_grad_z + dph * azimuth_grad_z;
}

}
#endif
