

#include "PiecewiseShortRangeCoulombBasis.h"
#include <cassert>
#include "CPU/math.hpp"

namespace simlib
{
using std::cos;
using std::sin;
PiecewiseShortRangeCoulombBasis::fullPrecisionReal PiecewiseShortRangeCoulombBasis::coef_deriv_k(int m, fullPrecisionReal k) const
{
  int i         = m / 3;
  int alpha     = m - 3 * i;
  fullPrecisionReal sum = 0.0;
  if (i == 0)
  {
    for (int n = 0; n <= 5; n++)
    {
      sum += S(alpha, n) * (plus_real_dk(i, k, n));
    }
  }
  else if (i == (KnotCount - 1))
  {
    for (int n = 0; n <= 5; n++)
    {
      fullPrecisionReal sign = ((alpha + n) & 1) ? -1.0 : 1.0;
      sum += S(alpha, n) * (minus_real_dk(i, k, n) * sign);
    }
  }
  else
  {
    for (int n = 0; n <= 5; n++)
    {
      fullPrecisionReal sign = ((alpha + n) & 1) ? -1.0 : 1.0;
      sum += S(alpha, n) * (plus_real_dk(i, k, n) + minus_real_dk(i, k, n) * sign);
    }
  }
  return std::pow(delta, alpha) * (sum);
}


void PiecewiseShortRangeCoulombBasis::set_KnotCount(int n)
{
  assert(n > 1);
  KnotCount = n;
  if (m_cutoff != 0.0)
  {
    delta    = m_cutoff / (KnotCount - 1);
    inv_spacing = 1.0 / delta;
  }
  ElemTotal = 3 * KnotCount;
}


void PiecewiseShortRangeCoulombBasis::set_cutoff(fullPrecisionReal rc)
{
  m_cutoff = rc;
  if (KnotCount != 0)
  {
    delta    = m_cutoff / (KnotCount - 1);
    inv_spacing = 1.0 / delta;
  }
}


PiecewiseShortRangeCoulombBasis::fullPrecisionReal PiecewiseShortRangeCoulombBasis::radialInt(int n) const
{
  int j             = n / 3;
  int alpha         = n - 3 * j;
  fullPrecisionReal delta_power = std::pow(delta, alpha + 2.0);
  int parity_sign        = 1 - 2 * (alpha % 2);
  fullPrecisionReal sum     = 0.0;

  for (int i = 0; i <= 5; i++)
  {
    if (j < KnotCount - 1)
      sum += S(alpha, i) * delta_power * (1.0 / fullPrecisionReal(i + 2) + fullPrecisionReal(j) / fullPrecisionReal(i + 1));
    if (j > 0)
      sum += parity_sign * S(alpha, i) * delta_power * (-1.0 / fullPrecisionReal(i + 2) + fullPrecisionReal(j) / fullPrecisionReal(i + 1));
  }

  return (sum);
}


PiecewiseShortRangeCoulombBasis::fullPrecisionReal PiecewiseShortRangeCoulombBasis::c(int m, fullPrecisionReal k) const
{
  int i         = m / 3;
  int alpha     = m - 3 * i;
  fullPrecisionReal sum = 0.0;
  if (i == 0)
  {
    for (int n = 0; n <= 5; n++)
    {
      sum += S(alpha, n) * (BranchPlus(i, k, n));
    }
  }
  else if (i == (KnotCount - 1))
  {
    for (int n = 0; n <= 5; n++)
    {
      fullPrecisionReal sign = ((alpha + n) & 1) ? -1.0 : 1.0;
      sum += S(alpha, n) * (BranchMinus(i, k, n) * sign);
    }
  }
  else
  {
    for (int n = 0; n <= 5; n++)
    {
      fullPrecisionReal sign = ((alpha + n) & 1) ? -1.0 : 1.0;
      sum += S(alpha, n) * (BranchPlus(i, k, n) + BranchMinus(i, k, n) * sign);
    }
  }
  return std::pow(delta, alpha) * (sum);
}


inline std::complex<PiecewiseShortRangeCoulombBasis::fullPrecisionReal> PiecewiseShortRangeCoulombBasis::ExpPlus(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> eye(0.0, 1.0);
  if (!(n == 0)) {
    std::complex<fullPrecisionReal> t1, t2;
    t1 = std::complex<fullPrecisionReal>(cos(k * delta * (i + 1)), sin(k * delta * (i + 1)));
    t2 = -(fullPrecisionReal)n / delta * ExpPlus(i, k, n - 1);
    ;
    return (-(eye / k) * (t1 + t2));
  } else {
    std::complex<fullPrecisionReal> e1(cos(k * delta) - 1.0, sin(k * delta));
    std::complex<fullPrecisionReal> e2(cos(k * delta * i), sin(k * delta * i));
    return (-(eye / k) * e1 * e2);
  }
}


inline std::complex<PiecewiseShortRangeCoulombBasis::fullPrecisionReal> PiecewiseShortRangeCoulombBasis::ExpMinus(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> eye(0.0, 1.0);
  if (!(n == 0)) {
    std::complex<fullPrecisionReal> t1, t2;
    fullPrecisionReal sign = (n & 1) ? -1.0 : 1.0;
    t1             = sign * std::complex<fullPrecisionReal>(cos(k * delta * (i - 1)), sin(k * delta * (i - 1)));
    t2             = -(fullPrecisionReal)n / delta * ExpMinus(i, k, n - 1);
    return (-(eye / k) * (t1 + t2));
  } else {
    std::complex<fullPrecisionReal> e1(cos(k * delta) - 1.0, -sin(k * delta));
    std::complex<fullPrecisionReal> e2(cos(k * delta * i), sin(k * delta * i));
    return (-(eye / k) * e1 * e2);
  }
}


inline PiecewiseShortRangeCoulombBasis::fullPrecisionReal PiecewiseShortRangeCoulombBasis::BranchPlus(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> Z1 = ExpPlus(i, k, n);
  return 4.0 * M_PI / (k * PeriodicCell.CellMeasure) * (Z1.imag());
}


inline PiecewiseShortRangeCoulombBasis::fullPrecisionReal PiecewiseShortRangeCoulombBasis::BranchMinus(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> Z1 = ExpMinus(i, k, n);
  return -4.0 * M_PI / (k * PeriodicCell.CellMeasure) * (Z1.imag());
}


inline std::complex<PiecewiseShortRangeCoulombBasis::fullPrecisionReal> PiecewiseShortRangeCoulombBasis::plus_complex_dk(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> eye(0.0, 1.0);
  fullPrecisionReal ri   = i * delta;
  fullPrecisionReal inv_k = 1 / fullPrecisionReal(k);
  std::complex<fullPrecisionReal> phase_delta(cos(k * delta), sin(k * delta));
  std::complex<fullPrecisionReal> phase_knot(cos(k * ri), sin(k * ri));

  if (n == 0)
    return ExpPlus(i, k, n) * (eye * ri - inv_k) + delta * inv_k * phase_knot * phase_delta;
  else
    return -inv_k * ExpPlus(i, k, n) -
        eye * inv_k * (eye * (ri + delta) * phase_delta * phase_knot - (n / fullPrecisionReal(delta)) * plus_complex_dk(i, k, n - 1));
}


inline std::complex<PiecewiseShortRangeCoulombBasis::fullPrecisionReal> PiecewiseShortRangeCoulombBasis::minus_complex_dk(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> eye(0.0, 1.0);
  fullPrecisionReal ri   = i * delta;
  fullPrecisionReal inv_k = 1.0 / fullPrecisionReal(k);
  std::complex<fullPrecisionReal> phase_delta(cos(k * delta), -sin(k * delta));
  std::complex<fullPrecisionReal> phase_knot(cos(k * ri), sin(k * ri));

  if (n == 0)
  {
    std::complex<fullPrecisionReal> phase_delta(cos(k * delta), -sin(k * delta));
    std::complex<fullPrecisionReal> phase_knot(cos(k * ri), sin(k * ri));
    return ExpMinus(i, k, n) * (eye * ri - inv_k) - delta * inv_k * phase_knot * phase_delta;
  }
  else
    return -inv_k * ExpMinus(i, k, n) -
        eye * inv_k *
        (fullPrecisionReal(pow(-1.0, n)) * eye * (ri - delta) * phase_delta * phase_knot - (n / fullPrecisionReal(delta)) * minus_complex_dk(i, k, n - 1));
}


inline PiecewiseShortRangeCoulombBasis::fullPrecisionReal PiecewiseShortRangeCoulombBasis::plus_real_dk(int i, fullPrecisionReal k, int n) const
{
  fullPrecisionReal inv_k             = 1.0 / fullPrecisionReal(k);
  std::complex<fullPrecisionReal> Z1 = plus_complex_dk(i, k, n);

  return 4.0 * M_PI / (k * PeriodicCell.CellMeasure) * Z1.imag() - inv_k * BranchPlus(i, k, n);
}


inline PiecewiseShortRangeCoulombBasis::fullPrecisionReal PiecewiseShortRangeCoulombBasis::minus_real_dk(int i, fullPrecisionReal k, int n) const
{
  fullPrecisionReal inv_k             = 1.0 / fullPrecisionReal(k);
  std::complex<fullPrecisionReal> Z1 = minus_complex_dk(i, k, n);
  return -4.0 * M_PI / (k * PeriodicCell.CellMeasure) * Z1.imag() - inv_k * BranchMinus(i, k, n);
}

}
