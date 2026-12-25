

#ifndef SIMLIB_CUBIC_1D_FUNCTOR_H
#define SIMLIB_CUBIC_1D_FUNCTOR_H

#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/SplineFitting.h"

namespace simlib
{

template<class T>
class SplineWeights
{
private:
  T pair_separation;
  T dL;
  T invInterval;
  T cL;
  T cR;
  T h6;
  T q1;
  T q2;
  T dq1;
  T dq2;

public:
  SplineWeights(T pair_separation, T dL)
  {
    invInterval = 1.0 / dL;
    cL    = pair_separation * invInterval;
    cR    = (dL - pair_separation) * invInterval;
    h6    = dL / 6.0;
    q1    = cR * (cR * cR - 1.0) * h6 * dL;
    q2    = cL * (cL * cL - 1.0) * h6 * dL;
    dq1   = h6 * (1.0 - 3.0 * cR * cR);
    dq2   = h6 * (3.0 * cL * cL - 1.0);
  }

  template<typename T1>
  inline T1 hermiteValue(T1 y1, T1 y2, T1 d2_left, T1 d2_right) const
  {
    return cR * y1 + cL * y2 + q1 * d2_left + q2 * d2_right;
  }

  template<typename T1>
  inline T1 hermiteDerivs(T1 y1, T1 y2, T1 d2_left, T1 d2_right, T1& du, T1& d2u) const
  {
    du  = invInterval * (y2 - y1) + dq1 * d2_left + dq2 * d2_right;
    d2u = cR * d2_left + cL * d2_right;
    return cR * y1 + cL * y2 + q1 * d2_left + q2 * d2_right;
  }
};

template<class Td, class Tg = Td, class CTd = Vector<Td>, class CTg = Vector<Tg>>
class Cubic1DFunctor : public RadialGridFunctor<Td, Tg, CTd, CTg>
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

  using parent_type::NodeCount;

  coord_type lower_edge;
  coord_type upper_edge;
  value_type left_end_derivative;
  value_type end_slope;
  value_type TailValue;


  Cubic1DFunctor(std::unique_ptr<axis_type> gt = std::unique_ptr<axis_type>()) : parent_type(std::move(gt)) {}

  template<class VV>
  Cubic1DFunctor(std::unique_ptr<axis_type> gt, const VV& nv)
      : parent_type(std::move(gt)), left_end_derivative(0.0), end_slope(0.0)
  {
    m_Y.resize(nv.size());
    m_curv.resize(nv.size());
    copy(nv.begin(), nv.end(), m_Y.data());
  }

  Cubic1DFunctor* makeReplica() const { return new Cubic1DFunctor(*this); }

  Cubic1DFunctor(const Cubic1DFunctor& a) : parent_type(a)
  {
    m_curv.resize(a.m_curv.size());
    m_curv        = a.m_curv;
    TailValue  = a.TailValue;
    lower_edge       = a.lower_edge;
    upper_edge       = a.upper_edge;
    left_end_derivative = a.left_end_derivative;
    end_slope  = a.end_slope;
  }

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

    value_type pair_separation;
    int Loc       = m_abscissa->locateWithOffset(r, pair_separation);
    value_type dL = m_abscissa->dr(Loc);
    SplineWeights<value_type> eval(pair_separation, dL);
    return eval.hermiteValue(m_Y[Loc], m_Y[Loc + 1], m_curv[Loc], m_curv[Loc + 1]);
  }

  inline value_type evaluateSpline(coord_type r, value_type& du, value_type& d2u) const override
  {
    if (r < lower_edge)
    {
      du  = left_end_derivative;
      d2u = 0.0;
      return m_Y[0] + left_end_derivative * (r - lower_edge);
    }
    else if (r >= upper_edge)
    {
      du  = 0.0;
      d2u = 0.0;
      return TailValue;
    }
    value_type pair_separation;
    int Loc       = m_abscissa->locateWithOffset(r, pair_separation);
    value_type dL = m_abscissa->dr(Loc);
    SplineWeights<value_type> eval(pair_separation, dL);
    return eval.hermiteDerivs(m_Y[Loc], m_Y[Loc + 1], m_curv[Loc], m_curv[Loc + 1], du, d2u);
  }

  inline value_type evaluateSpline(coord_type r, value_type& du, value_type& d2u, value_type& d3u) const
  {
    if (r < lower_edge)
    {
      du  = left_end_derivative;
      d2u = 0.0;
      return m_Y[0] + left_end_derivative * (r - lower_edge);
    }
    else if (r >= upper_edge)
    {
      du  = 0.0;
      d2u = 0.0;
      return TailValue;
    }
    d3u = 0.0;

    value_type pair_separation;
    int Loc       = m_abscissa->locateWithOffset(r, pair_separation);
    value_type dL = m_abscissa->dr(Loc);
    SplineWeights<value_type> eval(pair_separation, dL);
    return eval.hermiteDerivs(m_Y[Loc], m_Y[Loc + 1], m_curv[Loc], m_curv[Loc + 1], du, d2u);
  }
  inline void spline(int lo_idx, value_type yp1, int hi_idx, value_type ypn) override
  {
    left_end_derivative = yp1;
    end_slope  = ypn;
    lower_edge       = m_abscissa->r(lo_idx);
    upper_edge       = m_abscissa->r(hi_idx);
    int grid_point_total(this->size());
    m_curv.resize(grid_point_total);
    m_curv = 0.0;
    CubicSecondDerivs(m_abscissa->data() + lo_idx, m_Y.data() + lo_idx, grid_point_total - lo_idx, yp1, ypn, m_curv.data() + lo_idx);
    TailValue = m_Y[hi_idx];
  }

  inline void spline() override { spline(0, 0.0, m_abscissa->size() - 1, 0.0); }
};


}
#endif
