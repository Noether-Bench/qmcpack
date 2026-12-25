

#ifndef SIMLIB_RADIAL_LINEAR_SPLINE_H
#define SIMLIB_RADIAL_LINEAR_SPLINE_H

#include "MathKernels/Radial/RadialGridFunctor.h"

namespace simlib
{
template<class Td, class Tg = Td, class CTd = Vector<Td>, class CTg = Vector<Tg>>
class RadialLinearSpline : public RadialGridFunctor<Td, Tg, CTd, CTg>
{
public:
  using parent_type  = RadialGridFunctor<Td, Tg, CTd, CTg>;
  using value_type = typename parent_type::value_type;
  using coord_type = typename parent_type::coord_type;
  using sample_array  = typename parent_type::sample_array;
  using axis_type  = typename parent_type::axis_type;

  using parent_type::d2Y;
  using parent_type::dY;
  using parent_type::GridHolder;
  using parent_type::m_abscissa;
  using parent_type::m_Y;
  using parent_type::Y;

  int RangeBegin;
  int RangeEnd;
  value_type TailValue;
  coord_type lower_edge;
  coord_type upper_edge;
  coord_type delta;
  coord_type inv_step;
  sample_array m_slope;

  RadialLinearSpline(const axis_type* gt = 0) : parent_type(gt), lower_edge(0), upper_edge(0)
  {
    if (gt)
    {
      lower_edge = gt->sample_coord_min();
      upper_edge = gt->outermost_radius();
    }
  }

  RadialLinearSpline(coord_type ri, coord_type rf) : parent_type(0), lower_edge(ri), upper_edge(rf) {}

  template<class VV>
  RadialLinearSpline(axis_type* gt, const VV& nv, bool pbc = false) : parent_type(gt)
  {
    if (gt)
    {
      lower_edge = gt->sample_coord_min();
      upper_edge = gt->outermost_radius();
    }
    assign(nv.begin(), nv.end());
  }

  RadialLinearSpline<Td, Tg, CTd, CTg>* makeReplica() const { return new RadialLinearSpline<Td, Tg, CTd, CTg>(*this); }

  inline void findCell(coord_type r, int& k, coord_type& interval_offset)
  {
    k     = static_cast<int>((r - lower_edge) * inv_step);
    interval_offset = r * inv_step - k;
  }

  inline value_type evaluateSpline(coord_type r) const override
  {
    if (r >= upper_edge)
      return TailValue;
    int k = static_cast<int>((r - lower_edge) * inv_step);
#if defined(USE_NEIGHBOR_SLOPES)
    return m_Y[k] + (m_Y[k + 1] - m_Y[k]) * (r * inv_step - k);
#else
    return m_Y[k] + m_slope[k] * (r - (*m_abscissa)[k]);
#endif
  }

  inline value_type evaluateSpline(coord_type r, value_type& du, value_type& d2u) const override
  {
    std::cerr << "  RadialLinearSpline cannot be used for derivates." << std::endl;
    return 0.0;
  }

  template<class IT>
  void assign(IT data_begin, IT data_end)
  {
    m_Y.resize(data_end - data_begin);
    copy(data_begin, data_end, m_Y.data());
    delta = (upper_edge - lower_edge) / static_cast<coord_type>(m_Y.size() - 1);
    inv_step = 1.0 / delta;
  }

  inline coord_type outermost_radius() const { return upper_edge; }

  inline value_type f(int k, coord_type interval_offset) { return m_Y[k] * (1.0 - interval_offset) + m_Y[k + 1] * interval_offset; }

  inline void spline(int lo_idx, value_type yp1, int hi_idx, value_type ypn)
  {
    int grid_point_total(hi_idx - lo_idx + 1);
    RangeBegin = lo_idx;
    RangeEnd  = hi_idx;
    m_slope.resize(grid_point_total);
    for (int i = lo_idx; i < hi_idx - 1; i++)
    {
      m_slope[i] = (m_Y[i + 1] - m_Y[i]) / ((*m_abscissa)[i + 1] - (*m_abscissa)[i]);
    }
    m_slope[hi_idx] = 0.0;
    TailValue = m_Y[hi_idx];
  }

  inline void spline() { spline(0, 0.0, this->size() - 1, 0.0); }
};

}
#endif
