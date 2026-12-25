

#ifndef SIMLIB_PARSE_AXIS_INTERVALS_HPP
#define SIMLIB_PARSE_AXIS_INTERVALS_HPP
#include <vector>
#include <string>
#include <sstream>
#include <iostream>

namespace simlib
{

template<typename ELEM_TYPE>
struct AxisIntervals
{
  AxisIntervals() = default;

  AxisIntervals(std::vector<int>&& other_subdomain_counts,
           std::vector<int>&& other_fine_step_counts,
           std::vector<ELEM_TYPE>&& other_interval_steps,
           ELEM_TYPE other_coord_min,
           ELEM_TYPE other_coord_max,
           ELEM_TYPE other_inv_min_step,
           std::vector<int>&& other_fine_cell_map,
           std::vector<int>&& other_fine_steps_per_interval,
           int other_dim_count);

  AxisIntervals(const AxisIntervals& rhs);

  AxisIntervals& operator=(AxisIntervals rhs);

  bool operator==(const AxisIntervals& ag) const
  {
    return (ag.subdomain_counts == subdomain_counts && ag.fine_step_counts == fine_step_counts && ag.interval_steps == interval_steps && ag.coord_min == coord_min &&
            ag.coord_max == coord_max && ag.odu == odu && ag.fine_cell_map == fine_cell_map && ag.fine_steps_per_interval == fine_steps_per_interval &&
            ag.dim_count == dim_count);
  }

  std::vector<int> subdomain_counts;
  std::vector<int> fine_step_counts;
  std::vector<ELEM_TYPE> interval_steps;
  ELEM_TYPE coord_min;
  ELEM_TYPE coord_max;
  ELEM_TYPE odu;
  std::vector<int> fine_cell_map;
  std::vector<int> fine_steps_per_interval;
  int dim_count;
};

template<typename ELEM_TYPE>
AxisIntervals<ELEM_TYPE> parseAxisIntervals(std::istringstream& axis_text_stream);

extern template struct AxisIntervals<float>;
extern template struct AxisIntervals<double>;
extern template AxisIntervals<double> parseAxisIntervals<double>(std::istringstream& axis_text_stream);
extern template AxisIntervals<float> parseAxisIntervals<float>(std::istringstream& axis_text_stream);

}

#endif
