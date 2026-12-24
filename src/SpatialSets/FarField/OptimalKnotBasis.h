

#ifndef SIMLIB_OPTIMAL_KNOT_BASIS_H
#define SIMLIB_OPTIMAL_KNOT_BASIS_H

#include "FarField/PeriodicBasis.h"
#include <complex>

namespace simlib
{

class OptimalKnotBasis : public PeriodicBasis
{
private:
  int KnotCount;
  fullPrecisionReal delta, inv_spacing;
  Table2D<fullPrecisionReal> S;
  Table2D<fullPrecisionReal> S1;
  Table2D<fullPrecisionReal> S2;
  fullPrecisionReal SignFactors[3];
  std::vector<fullPrecisionReal> twist_vec;

  inline std::complex<fullPrecisionReal> ExpPlus(int i, fullPrecisionReal k, int n) const;
  inline std::complex<fullPrecisionReal> ExpMinus(int i, fullPrecisionReal k, int n) const;
  inline fullPrecisionReal BranchPlus(int i, fullPrecisionReal k, int n) const;
  inline fullPrecisionReal BranchMinus(int i, fullPrecisionReal k, int n) const;

public:
  OptimalKnotBasis(const OptimalKnotBasis& b, const LatticeType& ref)
      : PeriodicBasis(ref),
        KnotCount(b.KnotCount),
        delta(b.delta),
        inv_spacing(b.inv_spacing),
        S(b.S),
        S1(b.S1),
        S2(b.S2),
        twist_vec(b.twist_vec)
  {
    SignFactors[0] = 1.0;
    SignFactors[1] = -1.0;
    SignFactors[2] = 1.0;
    ElemTotal  = b.ElemTotal;
    m_cutoff       = b.m_cutoff;
  }

  inline fullPrecisionReal get_bin_width() const { return delta; }
  void set_KnotCount(int n);
  void set_cutoff(fullPrecisionReal rc) override;

  inline fullPrecisionReal h(int n, fullPrecisionReal r) const override
  {
    int i        = n / 3;
    int alpha    = n - 3 * i;
    fullPrecisionReal ra = delta * (i - 1);
    fullPrecisionReal rb = delta * i;
    fullPrecisionReal rc = delta * (i + 1);
    rc           = std::min(m_cutoff, rc);
    const fullPrecisionReal* restrict Sa(S[alpha]);
    if (r < ra || r > rc)
      return 0.0;
    if (r <= rb)
    {
      fullPrecisionReal x = (rb - r) * inv_spacing;
      return SignFactors[alpha] * (Sa[0] + x * (Sa[1] + x * (Sa[2] + x * (Sa[3] + x * (Sa[4] + x * Sa[5])))));
    }
    else
    {
      fullPrecisionReal x = (r - rb) * inv_spacing;
      return Sa[0] + x * (Sa[1] + x * (Sa[2] + x * (Sa[3] + x * (Sa[4] + x * Sa[5]))));
    }
  }

  inline fullPrecisionReal slope_dr(int n, fullPrecisionReal r) const override
  {
    int i        = n / 3;
    int alpha    = n - 3 * i;
    fullPrecisionReal ra = delta * (i - 1);
    fullPrecisionReal rb = delta * i;
    fullPrecisionReal rc = delta * (i + 1);
    rc           = std::min(m_cutoff, rc);
    const fullPrecisionReal* restrict Sa(S[alpha]);
    if (r < ra || r > rc)
      return 0.0;
    if (r <= rb)
    {
      fullPrecisionReal x = (rb - r) * inv_spacing;
      return -inv_spacing * SignFactors[alpha] * (Sa[1] + x * (2 * Sa[2] + x * (3 * Sa[3] + x * (4 * Sa[4] + x * 5 * Sa[5]))));
    }
    else
    {
      fullPrecisionReal x = (r - rb) * inv_spacing;
      return inv_spacing * (Sa[1] + x * (2 * Sa[2] + x * (3 * Sa[3] + x * (4 * Sa[4] + x * 5 * Sa[5]))));
    }
  }

  fullPrecisionReal radialInt(int n) const override;
  fullPrecisionReal c(int n, fullPrecisionReal k) const override;

  OptimalKnotBasis(const LatticeType& ref) : PeriodicBasis(ref), KnotCount(0), delta(0.0)
  {
    S.resize(3, 6);
    S(0, 0) = 1.0;
    S(0, 1) = 0.0;
    S(0, 2) = 0.0;
    S(0, 3) = -10.0;
    S(0, 4) = 15.0;
    S(0, 5) = -6.0;
    S(1, 0) = 0.0;
    S(1, 1) = 1.0;
    S(1, 2) = 0.0;
    S(1, 3) = -6.0;
    S(1, 4) = 8.0;
    S(1, 5) = -3.0;
    S(2, 0) = 0.0;
    S(2, 1) = 0.0;
    S(2, 2) = 0.5;
    S(2, 3) = -1.5;
    S(2, 4) = 1.5;
    S(2, 5) = -0.5;
    S1.resize(3, 5);
    for (int i = 0; i < 5; i++)
    {
      for (int j = 0; j < 3; j++)
      {
        S1(j, i) = static_cast<double>(i + 1.0) * S(j, i + 1);
      }
    }
    SignFactors[0] = 1.0;
    SignFactors[1] = -1.0;
    SignFactors[2] = 1.0;
  }
};

}

#endif
