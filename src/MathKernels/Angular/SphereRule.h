
#ifndef SIMLIB_SPHERE_RULE_H
#define SIMLIB_SPHERE_RULE_H

#include <assert.h>
#include "MathKernels/Angular/Ylm.h"
#include "type_traits/complex_support.hpp"
#include "MathKernels/Angular/SphHarmTensor.h"

namespace simlib
{
template<class T>
struct SphereRule3D
{
  using WorkFloatType  = T;
  using PointVec   = FixedVector<T, 3>;
  using fullPrecisionReal = CORE_PRECISION_FULL;

  int nk;
  typedef enum
  {
    TRIVIAL_SYM,
    LOW_SYMMETRY,
    MID_SYMMETRY,
    HIGH_SYMMETRY
  } SymmetryClass;
  SymmetryClass point_symmetry;
  int exact_degree;
  WorkFloatType A, B, C, D;
  std::vector<PointVec> quad_points_m;
  std::vector<WorkFloatType> quad_weights_m;
  bool rule_valid;
  const bool abort_on_fail;

  SphereRule3D(int rule_id, bool abort_requested = true) : rule_valid(true), abort_on_fail(abort_requested)
  {
    A = B = C = D = 0;
    switch (rule_id)
    {
    case 1:
      nk       = 1;
      point_symmetry = TRIVIAL_SYM;
      exact_degree   = 0;
      A        = 1.0;
      break;
    case 2:
      nk       = 4;
      point_symmetry = LOW_SYMMETRY;
      exact_degree   = 2;
      A        = 0.25;
      break;
    case 3:
      nk       = 6;
      point_symmetry = MID_SYMMETRY;
      exact_degree   = 3;
      A        = 1.0 / 6.0;
      break;
    case 4:
      nk       = 12;
      point_symmetry = HIGH_SYMMETRY;
      exact_degree   = 5;
      A        = 1.0 / 12.0;
      B        = 1.0 / 12.0;
      break;
    case 5:
      nk       = 18;
      point_symmetry = MID_SYMMETRY;
      exact_degree   = 5;
      A        = 1.0 / 30.0;
      B        = 1.0 / 15.0;
      break;
    case 6:
      nk       = 26;
      point_symmetry = MID_SYMMETRY;
      exact_degree   = 7;
      A        = 1.0 / 21.0;
      B        = 4.0 / 105.0;
      C        = 27.0 / 840.0;
      break;
    case 7:
      nk       = 32;
      point_symmetry = HIGH_SYMMETRY;
      exact_degree   = 9;
      A        = 5.0 / 168.0;
      B        = 5.0 / 168.0;
      C        = 27.0 / 840.0;
      break;
    case 8:
      nk       = 50;
      point_symmetry = MID_SYMMETRY;
      exact_degree   = 11;
      A        = 4.0 / 315.0;
      B        = 64.0 / 2835.0;
      C        = 27.0 / 1280.0;
      D        = 14641.0 / 725760.0;
      break;
    default:
      run_error_stream() << "Unrecognized spherical quadrature rule " << rule_id << "." << std::endl;
      abort();
    }
    std::vector<PointVec> a, b, c, d;
    WorkFloatType p = 1.0 / std::sqrt(2.0);
    WorkFloatType q = 1.0 / std::sqrt(3.0);
    WorkFloatType r = 1.0 / std::sqrt(11.0);
    WorkFloatType s = 3.0 / std::sqrt(11.0);
    if (point_symmetry == TRIVIAL_SYM)
    {
      a.push_back(PointVec(1.0, 0.0, 0.0));
    }
    else if (point_symmetry == LOW_SYMMETRY)
    {
      a.push_back(PointVec(q, q, q));
      a.push_back(PointVec(q, -q, -q));
      a.push_back(PointVec(-q, q, -q));
      a.push_back(PointVec(-q, -q, q));
    }
    else if (point_symmetry == MID_SYMMETRY)
    {
      a.push_back(PointVec(1.0, 0.0, 0.0));
      a.push_back(PointVec(-1.0, 0.0, 0.0));
      a.push_back(PointVec(0.0, 1.0, 0.0));
      a.push_back(PointVec(0.0, -1.0, 0.0));
      a.push_back(PointVec(0.0, 0.0, 1.0));
      a.push_back(PointVec(0.0, 0.0, -1.0));
      b.push_back(PointVec(p, p, 0.0));
      b.push_back(PointVec(p, -p, 0.0));
      b.push_back(PointVec(-p, p, 0.0));
      b.push_back(PointVec(-p, -p, 0.0));
      b.push_back(PointVec(p, 0.0, p));
      b.push_back(PointVec(p, 0.0, -p));
      b.push_back(PointVec(-p, 0.0, p));
      b.push_back(PointVec(-p, 0.0, -p));
      b.push_back(PointVec(0.0, p, p));
      b.push_back(PointVec(0.0, p, -p));
      b.push_back(PointVec(0.0, -p, p));
      b.push_back(PointVec(0.0, -p, -p));
      c.push_back(PointVec(q, q, q));
      c.push_back(PointVec(q, q, -q));
      c.push_back(PointVec(q, -q, q));
      c.push_back(PointVec(q, -q, -q));
      c.push_back(PointVec(-q, q, q));
      c.push_back(PointVec(-q, q, -q));
      c.push_back(PointVec(-q, -q, q));
      c.push_back(PointVec(-q, -q, -q));
      d.push_back(PointVec(r, r, s));
      d.push_back(PointVec(r, r, -s));
      d.push_back(PointVec(r, -r, s));
      d.push_back(PointVec(r, -r, -s));
      d.push_back(PointVec(-r, r, s));
      d.push_back(PointVec(-r, r, -s));
      d.push_back(PointVec(-r, -r, s));
      d.push_back(PointVec(-r, -r, -s));
      d.push_back(PointVec(r, s, r));
      d.push_back(PointVec(r, s, -r));
      d.push_back(PointVec(r, -s, r));
      d.push_back(PointVec(r, -s, -r));
      d.push_back(PointVec(-r, s, r));
      d.push_back(PointVec(-r, s, -r));
      d.push_back(PointVec(-r, -s, r));
      d.push_back(PointVec(-r, -s, -r));
      d.push_back(PointVec(s, r, r));
      d.push_back(PointVec(s, r, -r));
      d.push_back(PointVec(s, -r, r));
      d.push_back(PointVec(s, -r, -r));
      d.push_back(PointVec(-s, r, r));
      d.push_back(PointVec(-s, r, -r));
      d.push_back(PointVec(-s, -r, r));
      d.push_back(PointVec(-s, -r, -r));
    }
    else if (point_symmetry == HIGH_SYMMETRY)
    {
      fullPrecisionReal t, p;
      t = 0.0;
      p = 0.0;
      a.push_back(PointVec(std::cos(t), std::sin(t) * std::cos(p), std::sin(t) * std::sin(p)));
      t = M_PI;
      p = 0.0;
      a.push_back(PointVec(std::cos(t), std::sin(t) * std::cos(p), std::sin(t) * std::sin(p)));
      for (int k = 0; k < 5; k++)
      {
        t = std::atan(2.0);
        p = (fullPrecisionReal)(2 * k + 0) * M_PI / 5.0;
        b.push_back(PointVec(std::cos(t), std::sin(t) * std::cos(p), std::sin(t) * std::sin(p)));
        t = M_PI - std::atan(2.0);
        p = (fullPrecisionReal)(2 * k + 1) * M_PI / 5.0;
        b.push_back(PointVec(std::cos(t), std::sin(t) * std::cos(p), std::sin(t) * std::sin(p)));
      }
      fullPrecisionReal t1 = std::acos((2.0 + std::sqrt(5.0)) / std::sqrt(15.0 + 6.0 * std::sqrt(5.0)));
      fullPrecisionReal t2 = std::acos(1.0 / std::sqrt(15.0 + 6.0 * std::sqrt(5.0)));
      for (int k = 0; k < 5; k++)
      {
        t = t1;
        p = (fullPrecisionReal)(2 * k + 1) * M_PI / 5.0;
        c.push_back(PointVec(std::cos(t), std::sin(t) * std::cos(p), std::sin(t) * std::sin(p)));
        t = t2;
        p = (fullPrecisionReal)(2 * k + 1) * M_PI / 5.0;
        c.push_back(PointVec(std::cos(t), std::sin(t) * std::cos(p), std::sin(t) * std::sin(p)));
        t = M_PI - t1;
        p = (fullPrecisionReal)(2 * k + 0) * M_PI / 5.0;
        c.push_back(PointVec(std::cos(t), std::sin(t) * std::cos(p), std::sin(t) * std::sin(p)));
        t = M_PI - t2;
        p = (fullPrecisionReal)(2 * k + 0) * M_PI / 5.0;
        c.push_back(PointVec(std::cos(t), std::sin(t) * std::cos(p), std::sin(t) * std::sin(p)));
      }
    }
    if (std::abs(A) > 1.0e-10)
      for (int i = 0; i < a.size(); i++)
      {
        quad_points_m.push_back(a[i]);
        quad_weights_m.push_back(A);
      }
    if (std::abs(B) > 1.0e-10)
      for (int i = 0; i < b.size(); i++)
      {
        quad_points_m.push_back(b[i]);
        quad_weights_m.push_back(B);
      }
    if (std::abs(C) > 1.0e-10)
      for (int i = 0; i < c.size(); i++)
      {
        quad_points_m.push_back(c[i]);
        quad_weights_m.push_back(C);
      }
    if (std::abs(D) > 1.0e-10)
      for (int i = 0; i < d.size(); i++)
      {
        quad_points_m.push_back(d[i]);
        quad_weights_m.push_back(D);
      }
    assert(quad_points_m.size() == nk);
    assert(quad_weights_m.size() == nk);
    double weightTotal = 0.0;

    for (int k = 0; k < nk; k++)
    {
      PointVec r  = quad_points_m[k];
      double nrm = dot(r, r);
      assert(std::abs(nrm - 1.0) < 2 * std::numeric_limits<float>::epsilon());
      weightTotal += quad_weights_m[k];
    }
    assert(std::abs(weightTotal - 1.0) < 2 * std::numeric_limits<float>::epsilon());
    VerifyExactness(exact_degree);
    VerifyExactnessReal(exact_degree);
  }

  void VerifyExactness(int exact_degree)
  {
    std::vector<PointVec>& bin_counts = quad_points_m;
    std::vector<WorkFloatType>& w   = quad_weights_m;
    for (int l1 = 0; l1 <= exact_degree; l1++)
      for (int l2 = 0; l2 <= (exact_degree - l1); l2++)
        for (int m1 = -l1; m1 <= l1; m1++)
          for (int m2 = -l2; m2 <= l2; m2++)
          {
            std::complex<fullPrecisionReal> sum(0.0, 0.0);
            for (int k = 0; k < bin_counts.size(); k++)
            {
              std::complex<fullPrecisionReal> v1 = Ylm(l1, m1, bin_counts[k]);
              std::complex<fullPrecisionReal> v2 = Ylm(l2, m2, bin_counts[k]);
              sum += 4.0 * M_PI * w[k] * simlib::conj(v1) * v2;
            }
            fullPrecisionReal re = real(sum);
            fullPrecisionReal im = imag(sum);
            if ((l1 == l2) && (m1 == m2))
              re -= 1.0;
            if ((std::abs(im) > 7 * std::numeric_limits<float>::epsilon()) ||
                (std::abs(re) > 7 * std::numeric_limits<float>::epsilon()))
            {
              run_error_stream() << "Broken spherical quadrature for " << bin_counts.size() << "-point rule.\n" << std::endl;
              run_error_stream() << "  Should be zero:  Real part = " << re << " Imaginary part = " << im << std::endl;
              rule_valid = false;
              if (abort_on_fail)
                RUN_ABORT("Give up");
            }
          }
  }

  void VerifyExactnessReal(int exact_degree)
  {
    std::vector<PointVec>& bin_counts = quad_points_m;
    std::vector<WorkFloatType>& w   = quad_weights_m;
    SphHarmTensor<WorkFloatType> Ylm(exact_degree);
    for (int l1 = 0; l1 <= exact_degree; l1++)
      for (int l2 = 0; l2 <= (exact_degree - l1); l2++)
        for (int m1 = -l1; m1 <= l1; m1++)
          for (int m2 = -l2; m2 <= l2; m2++)
          {
            fullPrecisionReal sum(0.0);
            for (int k = 0; k < bin_counts.size(); k++)
            {
              Ylm.sumPairValues(bin_counts[k][0], bin_counts[k][1], bin_counts[k][2]);
              const WorkFloatType* harmonic_values = Ylm[0];
              WorkFloatType v1           = harmonic_values[Ylm.index(l1, m1)];
              WorkFloatType v2           = harmonic_values[Ylm.index(l2, m2)];
              sum += 4.0 * M_PI * w[k] * v1 * v2;
            }
            if ((l1 == l2) && (m1 == m2))
              sum -= 1.0;
            if (std::abs(sum) > 16 * std::numeric_limits<float>::epsilon())
            {
              run_error_stream() << "Broken real spherical quadrature for " << bin_counts.size() << "-point rule.\n" << std::endl;
              run_error_stream() << "  Should be zero:  " << sum << std::endl;
              rule_valid = false;
              if (abort_on_fail)
                RUN_ABORT("Give up");
            }
          }
  }
};

}

#endif
