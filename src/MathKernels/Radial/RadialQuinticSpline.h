

#ifndef SIMLIB_RADIAL_QUINTIC_SPLINE_H
#define SIMLIB_RADIAL_QUINTIC_SPLINE_H

#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/SplineFitting.h"

namespace simlib
{

template<class Td, class Tg = Td, class CTd = Vector<Td>, class CTg = Vector<Tg>>
class RadialQuinticSpline : public RadialGridFunctor<Td, Tg, CTd, CTg>
{
public:
  using parent_type  = RadialGridFunctor<Td, Tg, CTd, CTg>;
  using value_type = typename parent_type::value_type;
  using coord_type = typename parent_type::coord_type;
  using sample_array  = typename parent_type::sample_array;
  using axis_type  = typename parent_type::axis_type;

  using parent_type::d2Y;
  using parent_type::dY;
  using parent_type::m_abscissa;
  using parent_type::m_Y;
  using parent_type::Y;

  sample_array m_curv;
  sample_array B;
  sample_array D;
  sample_array E;
  sample_array F;

  using parent_type::NodeCount;

  coord_type lower_edge;
  coord_type upper_edge;
  value_type left_end_derivative;
  value_type end_slope;
  value_type TailValue;

  RadialQuinticSpline(std::unique_ptr<axis_type> gt = std::unique_ptr<axis_type>()) : parent_type(std::move(gt)) {}

  template<class VV>
  RadialQuinticSpline(std::unique_ptr<axis_type> gt, const VV& nv)
      : parent_type(std::move(gt)), left_end_derivative(0.0), end_slope(0.0)
  {
    int n = nv.size();
    m_Y.resize(nv.size());
    m_curv.resize(nv.size());
    std::copy(nv.begin(), nv.end(), m_Y.data());
    B.resize(n);
    D.resize(n);
    E.resize(n);
    F.resize(n);
  }

  void set(Vector<Td>& data)
  {
    int n = data.size();
    m_Y.resize(n);
    m_Y = data;
    m_curv.resize(n);
    B.resize(n);
    D.resize(n);
    E.resize(n);
    F.resize(n);
  }

  RadialQuinticSpline* makeReplica() const { return new RadialQuinticSpline<Td, Tg, CTd, CTg>(*this); }

  RadialQuinticSpline(const RadialQuinticSpline<Td, Tg, CTd, CTg>& a)
      : RadialGridFunctor<Td, Tg, CTd, CTg>(a)
  {
    m_curv.resize(a.m_curv.size());
    m_curv        = a.m_curv;
    TailValue  = a.TailValue;
    lower_edge       = a.lower_edge;
    upper_edge       = a.upper_edge;
    left_end_derivative = a.left_end_derivative;
    end_slope  = a.end_slope;
    B.resize(a.B.size());
    B = a.B;
    D.resize(a.D.size());
    D = a.D;
    E.resize(a.E.size());
    E = a.E;
    F.resize(a.F.size());
    F = a.F;
  }

private:
  inline Td evalDegree5Poly(Td cL, Td a, Td b, Td c, Td d, Td e, Td f) const
  {
    return a + cL * (b + cL * (c + cL * (d + cL * (e + cL * f))));
  }

  inline Td evalDegree5PolyDeriv2(Td cL, Td a, Td b, Td c, Td d, Td e, Td f, Td& du, Td& d2u) const
  {
    du  = b + cL * (2.0 * c + cL * (3.0 * d + cL * (4.0 * e + cL * f * 5.0)));
    d2u = 2.0 * c + cL * (6.0 * d + cL * (12.0 * e + cL * f * 20.0));
    return a + cL * (b + cL * (c + cL * (d + cL * (e + cL * f))));
  }

  inline Td evalDegree5PolyDeriv3(Td cL, Td a, Td b, Td c, Td d, Td e, Td f, Td& du, Td& d2u, Td& d3u) const
  {
    du  = b + cL * (2.0 * c + cL * (3.0 * d + cL * (4.0 * e + cL * f * 5.0)));
    d2u = 2.0 * c + cL * (6.0 * d + cL * (12.0 * e + cL * f * 20.0));
    d3u = 6.0 * d + cL * (24.0 * e + cL * f * 60.0);
    return a + cL * (b + cL * (c + cL * (d + cL * (e + cL * f))));
  }

public:
  inline value_type evaluateSpline(coord_type r) const override
  {
    if (r < lower_edge)
    {
      return m_Y[0] + left_end_derivative * (r - lower_edge);
    }
    else if (r >= upper_edge)
    {
      return TailValue;
    }
    Td cL;
    int Loc = m_abscissa->locateWithOffset(r, cL);
    return evalDegree5Poly(cL, m_Y[Loc], B[Loc], m_curv[Loc], D[Loc], E[Loc], F[Loc]);
  }


  inline value_type evaluateSpline(coord_type r, value_type& du, value_type& d2u) const override
  {
    if (r < lower_edge)
    {
      return m_Y[0] + left_end_derivative * (r - lower_edge);
    }
    else if (r >= upper_edge)
    {
      return TailValue;
    }
    Td cL;
    int Loc = m_abscissa->locateWithOffset(r, cL);
    return evalDegree5PolyDeriv2(cL, m_Y[Loc], B[Loc], m_curv[Loc], D[Loc], E[Loc], F[Loc], du, d2u);
  }

  inline value_type evaluateSpline(coord_type r, value_type& du, value_type& d2u, value_type& d3u) const
  {
    if (r < lower_edge)
    {
      return m_Y[0] + left_end_derivative * (r - lower_edge);
    }
    else if (r >= upper_edge)
    {
      return TailValue;
    }
    Td cL;
    int Loc = m_abscissa->locateWithOffset(r, cL);
    return evalDegree5PolyDeriv3(cL, m_Y[Loc], B[Loc], m_curv[Loc], D[Loc], E[Loc], F[Loc], du, d2u, d3u);
  }

  inline void spline(int lo_idx, value_type yp1, int hi_idx, value_type ypn) override
  {
    left_end_derivative = yp1;
    end_slope  = ypn;
    lower_edge       = m_abscissa->r(lo_idx);
    upper_edge       = m_abscissa->r(hi_idx);
    int grid_point_total(this->size());
    m_curv.resize(grid_point_total);
    B.resize(grid_point_total);
    D.resize(grid_point_total);
    E.resize(grid_point_total);
    F.resize(grid_point_total);
    m_curv = 0.0;
    B    = 0.0;
    D    = 0.0;
    E    = 0.0;
    F    = 0.0;
    QuinticCoeffSolve(grid_point_total - lo_idx, m_abscissa->data() + lo_idx, m_Y.data() + lo_idx, B.data() + lo_idx, m_curv.data() + lo_idx,
                       D.data() + lo_idx, E.data() + lo_idx, F.data() + lo_idx);
    TailValue = m_Y[hi_idx];
  }

  inline void spline() override { spline(0, 0.0, m_abscissa->size() - 1, 0.0); }
};


}
#endif
