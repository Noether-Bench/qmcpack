

#include "OptimalKnotBasis.h"
#include <cassert>

namespace simlib
{
using std::cos;
using std::sin;
void OptimalKnotBasis::set_KnotCount(int n)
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


void OptimalKnotBasis::set_cutoff(fullPrecisionReal rc)
{
  m_cutoff = rc;
  if (KnotCount != 0)
  {
    delta    = m_cutoff / (KnotCount - 1);
    inv_spacing = 1.0 / delta;
  }
}




OptimalKnotBasis::fullPrecisionReal OptimalKnotBasis::radialInt(int n) const
{
  int j                 = n / 3;
  int alpha             = n - 3 * j;
  fullPrecisionReal spacing_cubed     = delta * delta * delta;
  fullPrecisionReal sign_alpha = 1.0;
  bool isEvenAlpha        = true;
  if (alpha == 1)
  {
    sign_alpha = -1.0;
    isEvenAlpha   = false;
  }
  fullPrecisionReal sum = 0.0;
  if (j == 0)
  {
    for (int i = 0; i <= 5; i++)
      sum += S(alpha, i) / (i + 3);
    sum *= spacing_cubed;
  }
  else if (j == (KnotCount - 1))
  {
    fullPrecisionReal run_prod = 1.0 / 3.0;
    fullPrecisionReal shift_term = -j;
    fullPrecisionReal sq_term = j * j;
    for (int i = 0; i <= 5; i++)
    {
      sum += S(alpha, i) * (run_prod + shift_term + sq_term);
      run_prod *= (i + 3.0) / (i + 4.0);
      shift_term *= (i + 2.0) / (i + 3.0);
      sq_term *= (i + 1.0) / (i + 2.0);
    }
    sum *= spacing_cubed * sign_alpha;
  }
  else
  {
    if (isEvenAlpha)
    {
      fullPrecisionReal run_prod = 1.0 / 3.0;
      fullPrecisionReal shift_term = j * j;
      for (int i = 0; i <= 5; i++)
      {
        sum += S(alpha, i) * (run_prod + shift_term);
        run_prod *= (i + 3.0) / (i + 4.0);
        shift_term *= (i + 1.0) / (i + 2.0);
      }
      sum *= 2. * spacing_cubed;
    }
    else
    {
      for (int i = 0; i <= 5; i++)
        sum += S(alpha, i) / (i + 2.0);
      sum *= spacing_cubed * 4. * j;
    }
  }
  return (sum);
}


OptimalKnotBasis::fullPrecisionReal OptimalKnotBasis::c(int m, fullPrecisionReal k) const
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
  return (sum);
}


inline std::complex<OptimalKnotBasis::fullPrecisionReal> OptimalKnotBasis::ExpPlus(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> eye(0.0, 1.0);
  if (n == 0) {
    std::complex<fullPrecisionReal> e1(cos(k * delta) - 1.0, sin(k * delta));
    std::complex<fullPrecisionReal> e2(cos(k * delta * i), sin(k * delta * i));
    return (-(eye / k) * e1 * e2);
  }
{
    std::complex<fullPrecisionReal> t1, t2;
    t1 = std::complex<fullPrecisionReal>(cos(k * delta * (i + 1)), sin(k * delta * (i + 1)));
    t2 = -(fullPrecisionReal)n / delta * ExpPlus(i, k, n - 1);
    ;
    return (-(eye / k) * (t1 + t2));
  }
}


inline std::complex<OptimalKnotBasis::fullPrecisionReal> OptimalKnotBasis::ExpMinus(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> eye(0.0, 1.0);
  if (n == 0)
  {
    std::complex<fullPrecisionReal> e1(cos(k * delta) - 1.0, -sin(k * delta));
    std::complex<fullPrecisionReal> e2(cos(k * delta * i), sin(k * delta * i));
    return (-(eye / k) * e1 * e2);
  }
  else
  {
    std::complex<fullPrecisionReal> t1, t2;
    fullPrecisionReal sign = (!((n & 1)) ? (1.0) : (-1.0));
    t1             = sign * std::complex<fullPrecisionReal>(cos(k * delta * (i - 1)), sin(k * delta * (i - 1)));
    t2             = -(fullPrecisionReal)n / delta * ExpMinus(i, k, n - 1);
    return (-(eye / k) * (t1 + t2));
  }
}


inline OptimalKnotBasis::fullPrecisionReal OptimalKnotBasis::BranchPlus(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> Z1 = ExpPlus(i, k, n + 1);
  std::complex<fullPrecisionReal> Z2 = ExpPlus(i, k, n);
  return 4.0 * M_PI / (k * PeriodicCell.CellMeasure) * (delta * Z1.imag() + i * delta * Z2.imag());
}


inline OptimalKnotBasis::fullPrecisionReal OptimalKnotBasis::BranchMinus(int i, fullPrecisionReal k, int n) const
{
  std::complex<fullPrecisionReal> Z1 = ExpMinus(i, k, n + 1);
  std::complex<fullPrecisionReal> Z2 = ExpMinus(i, k, n);
  return -4.0 * M_PI / (k * PeriodicCell.CellMeasure) * (delta * Z1.imag() + i * delta * Z2.imag());
}
}
