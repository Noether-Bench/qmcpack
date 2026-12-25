

#ifndef SIMLIB_ACCUMULATORS_H
#define SIMLIB_ACCUMULATORS_H

#include <iostream>
#include "CPU/math.hpp"

template<typename T, typename = typename std::enable_if<std::is_floating_point<T>::value>::type>
struct running_stat_set
{
  using value_type  = T;
  using output_type = T;

  enum
  {
    SCALAR    = 0,
    SQUARED_SUM  = 1,
    TOTAL_WEIGHT   = 2,
    PROPERTY_TOTAL = 4
  };
  T properties[PROPERTY_TOTAL];

  inline running_stat_set()
  {
    for (int i = 0; i < PROPERTY_TOTAL; ++i)
      properties[i] = value_type();
  }

  inline void reset(value_type v, value_type vv, value_type w)
  {
    properties[SCALAR]   = v;
    properties[SQUARED_SUM] = vv;
    properties[TOTAL_WEIGHT]  = w;
  }

  inline void reset(value_type v, value_type w)
  {
    properties[SCALAR]   = v;
    properties[SQUARED_SUM] = v * v;
    properties[TOTAL_WEIGHT]  = w;
  }

  inline void add(value_type x)
  {
    properties[SCALAR] += x;
    properties[SQUARED_SUM] += x * x;
    properties[TOTAL_WEIGHT] = 1;
  }

  inline void clear()
  {
    for (int i = 0; i < PROPERTY_TOTAL; ++i)
      properties[i] = value_type();
  }

  inline void operator()(value_type x)
  {
    properties[SCALAR] += x;
    properties[SQUARED_SUM] += x * x;
    properties[TOTAL_WEIGHT] += 1.0;
  }

  inline void operator()(value_type x, value_type w)
  {
    properties[SCALAR] += w * x;
    properties[SQUARED_SUM] += w * x * x;
    properties[TOTAL_WEIGHT] += w;
  }

  inline bool good() const { return properties[TOTAL_WEIGHT] > 0; }

  inline bool bad() const { return simlib::iszero(properties[TOTAL_WEIGHT]); }

  inline output_type result() const { return properties[SCALAR]; }

  inline output_type result_squared() const { return properties[SQUARED_SUM]; }

  inline output_type count() const { return properties[TOTAL_WEIGHT]; }

  inline std::pair<output_type, output_type> average_and_spread() const
  {
    value_type norm = 1.0 / properties[TOTAL_WEIGHT];
    value_type avg  = properties[SCALAR] * norm;
    return std::pair<output_type, output_type>(avg, norm * properties[SQUARED_SUM] - avg * avg);
  }

  inline output_type mean() const { return good() ? properties[SCALAR] / properties[TOTAL_WEIGHT] : 0.0; }

  inline output_type meanSquare() const { return good() ? properties[SQUARED_SUM] / properties[TOTAL_WEIGHT] : 0.0; }

  inline output_type sample_variance() const
  {
    if (simlib::iszero(properties[TOTAL_WEIGHT]))
      return std::numeric_limits<T>::max();
    value_type norm = 1.0 / properties[TOTAL_WEIGHT];
    return norm * (properties[SQUARED_SUM] - properties[SCALAR] * properties[SCALAR] * norm);
  }
};

template<typename ACC>
inline typename ACC::value_type mean(const ACC& ac)
{
  return ac.mean();
}

template<typename T>
std::ostream& operator<<(std::ostream& os, running_stat_set<T>& rhs)
{
  os << "running_stat_set: "
     << " value = " << rhs.properties[0] << " value_sq = " << rhs.properties[1] << " walker_weight = " << rhs.properties[2];
  return os;
}


#endif
