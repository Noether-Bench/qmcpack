

#ifndef SIMLIB_CUBIC_1D_TABLE_H
#define SIMLIB_CUBIC_1D_TABLE_H

#include "Cubic1DFunctor.h"
#include "Cubic1DFunctor.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{
template<class T>
class Cubic1DLinearTable
{
public:
  Cubic1DLinearTable(const Cubic1DFunctor<T>& src_functor)
  {
    auto& bin_counts = dynamic_cast<const UniformGrid<T>&>(src_functor.bin_counts());
    lower_edge_     = bin_counts.sample_coord_min();
    upper_edge_     = bin_counts.outermost_radius();
    inv_bin_width_ = bin_counts.StepInv;

    const size_t node_count = bin_counts.size();
    X_.resize(node_count);
    for (size_t i = 0; i < node_count; i++)
      X_[i] = *(bin_counts.data() + i);

    start_slope_ = src_functor.left_end_derivative;
    tail_value_ = src_functor.TailValue;
    m_values_.resize(node_count);
    m_curv_.resize(node_count);
    for (size_t i = 0; i < node_count; i++)
    {
      m_values_[i]  = src_functor.m_Y[i];
      m_curv_[i] = src_functor.m_curv[i];
    }
    X_.syncToDevice();
    m_values_.syncToDevice();
    m_curv_.syncToDevice();
  }

  T evaluateSpline(T r) const
  {
    return evaluateSpline(lower_edge_, upper_edge_, X_.data(), inv_bin_width_, m_values_.data(), m_curv_.data(), start_slope_, tail_value_, r);
  }

  static T evaluateSpline(T lower_edge,
                  T upper_edge,
                  const T* X,
                  T inv_step,
                  const T* m_Y,
                  const T* m_curv,
                  T left_end_derivative,
                  T tail_value,
                  T r)
  {
    if (r < lower_edge)
    {
      return m_Y[0] + left_end_derivative * (r - lower_edge);
    }
    else if (r >= upper_edge)
    {
      return tail_value;
    }

    const size_t loc = std::floor((r - lower_edge) * inv_step);
    const T pair_separation     = r - X[loc];
    const T delta    = X[loc + 1] - X[loc];
    SplineWeights<T> eval(pair_separation, delta);
    return eval.hermiteValue(m_Y[loc], m_Y[loc + 1], m_curv[loc], m_curv[loc + 1]);
  }

  const auto& get_values() const { return m_values_; }
  const auto& get_curv() const { return m_curv_; }
  T get_start_slope() const { return start_slope_; }
  T get_tail_value() const { return tail_value_; }

  T get_lower_edge() const { return lower_edge_; }
  T get_upper_edge() const { return upper_edge_; }
  const auto& get_nodes() const { return X_; }
  double get_inv_step() const { return inv_bin_width_; }

private:
  Vector<T, AlignedMappedAllocator<T>> m_values_;
  Vector<T, AlignedMappedAllocator<T>> m_curv_;
  T start_slope_;
  T tail_value_;

  T lower_edge_;
  T upper_edge_;
  Vector<T, AlignedMappedAllocator<T>> X_;
  double inv_bin_width_;
};

}
#endif
