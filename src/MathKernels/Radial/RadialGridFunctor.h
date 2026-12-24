

#ifndef SIMLIB_RADIAL_GRID_FUNCTOR_H
#define SIMLIB_RADIAL_GRID_FUNCTOR_H

#include <memory>
#include "MathKernels/Radial/Grid1DBase.h"

namespace simlib
{
template<class Td, class Tg = Td, class CTd = Vector<Td>, class CTg = Vector<Tg>>
struct RadialGridFunctor
{
  using value_type = Td;
  using coord_type = Tg;
  using sample_array = CTd;
  using axis_type = Grid1DBase<Tg, CTg>;
  using functor_type = RadialGridFunctor<Td, Tg, CTd, CTg>;

  RadialGridFunctor(std::unique_ptr<axis_type> gt = std::unique_ptr<axis_type>()) : m_abscissa(std::move(gt))
  {
    if (m_abscissa)
      resize(m_abscissa->size());
  }

  RadialGridFunctor(const RadialGridFunctor& a)
  {
    if (a.m_abscissa)
      m_abscissa = a.m_abscissa->makeReplica();
    Y   = a.Y;
    dY  = a.dY;
    d2Y = a.d2Y;
    m_Y.resize(a.m_Y.size());
    m_Y      = a.m_Y;
    NodeCount = a.NodeCount;
  }

  virtual ~RadialGridFunctor() = default;

  inline void setNodeCount(int n) { NodeCount = n; }

  inline void resize(int n) { m_Y.resize(n); }

  virtual value_type evaluateSpline(coord_type r, value_type& du, value_type& d2u) const { return 0.0; }

  virtual value_type evaluateSpline(coord_type r) const { return 0.0; }

  inline int getNodeCount() const { return NodeCount; }

  inline value_type tally_walker_energies(coord_type r, coord_type inv_radius) { return Y = evaluateSpline(r); }

  inline value_type tally_walker_energies(coord_type r, coord_type inv_radius, value_type& du, value_type& d2u)
  {
    return evaluateSpline(r, du, d2u);
  }

  template<typename TT>
  inline void syncOptParameters(const TT& active)
  {}

  inline value_type computeValueDerivs(coord_type r, coord_type inv_radius) { return Y = evaluateSpline(r, dY, d2Y); }

  inline value_type* data() { return &(m_Y[0]); }

  inline const value_type* data() const { return &(m_Y[0]); }

  inline int size() const { return m_Y.size(); }

  inline const axis_type& bin_counts() const { return *m_abscissa; }

  inline axis_type& bin_counts() { return *m_abscissa; }

  inline value_type operator()(int i) const { return m_Y[i]; }

  inline value_type& operator()(int i) { return m_Y[i]; }

  inline coord_type dh() const { return m_abscissa->dh(); }

  inline coord_type r(int i) const { return m_abscissa->r(i); }

  inline coord_type dr(int i) const { return m_abscissa->dr(i); }

  inline value_type f(coord_type r)
  {
    return Y = evaluateSpline(r);
  }

  inline value_type df(coord_type r)
  {
    Y = evaluateSpline(r, dY, d2Y);
    return dY;
  }

  virtual void spline(int lo_idx, value_type yp1, int hi_idx, value_type ypn) {}

  virtual void spline() {}

  std::unique_ptr<axis_type> m_abscissa;

  value_type Y;
  value_type dY;
  value_type d2Y;

  sample_array m_Y;

  int NodeCount;

};

template<class Td, class Tg = Td, class CTd = Vector<Td>, class CTg = Vector<Tg>>
class RadialConstFunctor : public RadialGridFunctor<Td, Tg, CTd, CTg>
{
public:
  Td TailValue;
  using parent_type  = RadialGridFunctor<Td, Tg, CTd, CTg>;
  using value_type = typename parent_type::value_type;
  using coord_type = typename parent_type::coord_type;
  using sample_array  = typename parent_type::sample_array;
  using axis_type  = typename parent_type::axis_type;


  RadialConstFunctor(axis_type* gt = 0) : parent_type(gt), TailValue(0.0) {}

  inline value_type evaluateSpline(coord_type r) const override { return TailValue; }

  inline value_type evaluateSpline(coord_type r, value_type& du, value_type& d2u) const override
  {
    du  = 0.0;
    d2u = 0.0;
    return TailValue;
  }

  inline void spline(int lo_idx, value_type yp1, int hi_idx, value_type ypn) {}

  inline void spline() {}
};

}
#endif
