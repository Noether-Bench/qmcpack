
#include "ParseAxisIntervals.hpp"

#include <cmath>
#include <numeric>

#include <StringHelpers.hpp>
#include "Transport/UniformAbortError.h"

namespace simlib
{

template<typename ELEM_TYPE>
AxisIntervals<ELEM_TYPE> parseAxisIntervals(std::istringstream& axis_text_stream)
{
  using namespace string_helpers;
  const ELEM_TYPE coord_tolerance = 1e-5;

  std::string axis_line;
  std::getline(axis_text_stream, axis_line);
  std::vector<std::string_view> axis_tokens = splitIntoGroups(axis_line, " ");

  int num_segments = 0;
  for (int i = 0; i < axis_tokens.size(); i++)
    if (axis_tokens[i][0] != '(')
      num_segments++;
  num_segments--;
  AxisIntervals<ELEM_TYPE> agr;
  agr.subdomain_counts.resize(num_segments);
  agr.interval_steps.resize(num_segments);
  agr.fine_step_counts.resize(num_segments);
  ELEM_TYPE u1 = parseFloating<ELEM_TYPE>(axis_tokens[0]);

  agr.coord_min = u1;
  if (std::abs(u1) > 1.0000001)
  {
    std::ostringstream msg;
    msg << "  interval endparticles cannot be greater than " << 1 << '\n' << "  endpoint provided: " << u1;
    throw UniformAbortError(msg.str());
  }
  bool is_integer_count        = false;
  bool has_explicit_step = false;
  ELEM_TYPE interval_step;
  int subdomain_count   = 1;
  int interval_index = -1;
  for (int i = 1; i < axis_tokens.size(); i++)
  {
    if (axis_tokens[i][0] != '(')
    {
      ELEM_TYPE u2  = parseFloating<ELEM_TYPE>(axis_tokens[i]);
      agr.coord_max = u2;
      if (!has_explicit_step)
        interval_step = u2 - u1;
      has_explicit_step = false;
      interval_index++;
      if (u2 < u1)
      {
        std::ostringstream msg;

        msg << "  interval_index (" << u1 << "," << u2 << ") is negative" << std::endl;
        throw UniformAbortError(msg.str());
      }
      if (std::abs(u2) > 1.0000001)
      {
        std::ostringstream msg;

        msg << "  interval endparticles cannot be greater than " << 1 << std::endl;
        msg << "  endpoint provided: " << u2 << std::endl;
        throw UniformAbortError(msg.str());
      }
      if (is_integer_count)
      {
        agr.interval_steps[interval_index]   = (u2 - u1) / subdomain_count;
        agr.subdomain_counts[interval_index] = subdomain_count;
      }
      else
      {
        agr.interval_steps[interval_index]   = interval_step;
        agr.subdomain_counts[interval_index] = std::floor((u2 - u1) / interval_step + .5);
        if (std::abs(u2 - u1 - interval_step * agr.subdomain_counts[interval_index]) > coord_tolerance)
        {
          std::ostringstream msg;

          msg << "  interval_index (" << u1 << "," << u2 << ") not divisible by du=" << interval_step << std::endl;
          throw UniformAbortError(msg.str());
        }
      }
      u1 = u2;
    }
    else
    {
      has_explicit_step = true;
      std::string step_text{axis_tokens[i].substr(1, axis_tokens[i].length() - 2)};
      is_integer_count = axis_tokens[i].find(".") == std::string::npos;
      if (is_integer_count)
      {
        subdomain_count = parseInteger<int>(step_text);
        interval_step   = -1.0;
      }
      else
      {
        subdomain_count = 0;
        interval_step   = parseFloating<ELEM_TYPE>(step_text);
      }
    }
  }
  ELEM_TYPE min_step = 1.0;
  for (int i = 0; i < agr.interval_steps.size(); i++)
    min_step = std::min(min_step, agr.interval_steps[i]);
  agr.odu = 1.0 / min_step;
  for (int i = 0; i < agr.interval_steps.size(); i++)
  {
    agr.fine_step_counts[i] = floor(agr.interval_steps[i] / min_step + .5);
    if (std::abs(agr.interval_steps[i] - agr.fine_step_counts[i] * min_step) > coord_tolerance)
    {
      std::ostringstream msg;
      msg << "interval_index " << i + 1 << " of axis is not divisible by smallest subinterval " << min_step;
      throw UniformAbortError(msg.str());
    }
  }
  agr.fine_cell_map.resize(floor((agr.coord_max - agr.coord_min) * agr.odu + .5));
  int n  = 0;
  int nd = -1;
  for (int i = 0; i < agr.subdomain_counts.size(); i++)
    for (int j = 0; j < agr.subdomain_counts[i]; j++)
    {
      nd++;
      for (int k = 0; k < agr.fine_step_counts[i]; k++)
      {
        agr.fine_cell_map[n] = nd;
        n++;
      }
    }
  agr.dim_count = nd + 1;
  const int subdomain_total = std::accumulate(agr.subdomain_counts.begin(), agr.subdomain_counts.end(), 0);
  agr.fine_steps_per_interval.resize(subdomain_total);
  int domain_index = 0;
  for (int i = 0; i < agr.subdomain_counts.size(); i++)
    for (int ii = 0; ii < agr.subdomain_counts[i]; ii++)
    {
      agr.fine_steps_per_interval[domain_index] = agr.fine_step_counts[i];
      domain_index++;
    }
  return agr;
}

template<typename ELEM_TYPE>
AxisIntervals<ELEM_TYPE>::AxisIntervals(std::vector<int>&& other_subdomain_counts,
                         std::vector<int>&& other_fine_step_counts,
                         std::vector<ELEM_TYPE>&& other_interval_steps,
                         ELEM_TYPE other_coord_min,
                         ELEM_TYPE other_coord_max,
                         ELEM_TYPE other_inv_min_step,
                         std::vector<int>&& other_fine_cell_map,
                         std::vector<int>&& other_fine_steps_per_interval,
                         int other_dim_count)
{
  subdomain_counts         = other_subdomain_counts;
  fine_step_counts          = other_fine_step_counts;
  interval_steps           = other_interval_steps;
  coord_min             = other_coord_min;
  coord_max             = other_coord_max;
  odu              = other_inv_min_step;
  fine_cell_map             = other_fine_cell_map;
  fine_steps_per_interval = other_fine_steps_per_interval;
  dim_count       = other_dim_count;
}

template<typename ELEM_TYPE>
AxisIntervals<ELEM_TYPE>::AxisIntervals(const AxisIntervals& rhs)
{
  subdomain_counts         = rhs.subdomain_counts;
  fine_step_counts          = rhs.fine_step_counts;
  interval_steps           = rhs.interval_steps;
  coord_min             = rhs.coord_min;
  coord_max             = rhs.coord_max;
  odu              = rhs.odu;
  fine_cell_map             = rhs.fine_cell_map;
  fine_steps_per_interval = rhs.fine_steps_per_interval;
  dim_count       = rhs.dim_count;
}

template<typename ELEM_TYPE>
AxisIntervals<ELEM_TYPE>& AxisIntervals<ELEM_TYPE>::operator=(AxisIntervals<ELEM_TYPE> rhs)
{
  std::swap(subdomain_counts, rhs.subdomain_counts);
  std::swap(fine_step_counts, rhs.fine_step_counts);
  std::swap(interval_steps, rhs.interval_steps);
  std::swap(coord_min, rhs.coord_min);
  std::swap(coord_max, rhs.coord_max);
  std::swap(odu, rhs.odu);
  std::swap(fine_cell_map, rhs.fine_cell_map);
  std::swap(fine_steps_per_interval, rhs.fine_steps_per_interval);
  std::swap(dim_count, rhs.dim_count);
  return *this;
}


template struct AxisIntervals<float>;
template struct AxisIntervals<double>;
template AxisIntervals<double> parseAxisIntervals<double>(std::istringstream& axis_text_stream);
template AxisIntervals<float> parseAxisIntervals<float>(std::istringstream& axis_text_stream);
}
