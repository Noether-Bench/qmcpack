#ifndef SIMLIB_RECENTSAMPLEWINDOW_H
#define SIMLIB_RECENTSAMPLEWINDOW_H

#include <deque>
#include <array>
#include <cassert>

namespace simlib
{

template<typename T, size_t FIELD_COUNT>
class RecentSampleWindow
{
public:
  struct SampleRecord
  {
    T walker_weight;
    std::array<T, FIELD_COUNT> properties;
  };

  using value_type = SampleRecord;

  RecentSampleWindow(size_t max_entries) : max_entries_(max_entries) {}

  void push(const value_type& val)
  {
    if (data.size() == max_entries_)
      data.pop_front();
    assert(data.size() < max_entries_);
    data.push_back(val);
  }

  void push(value_type&& val)
  {
    if (data.size() == max_entries_)
      data.pop_front();
    assert(data.size() < max_entries_);
    data.push_back(val);
  }

  auto weighted_mean() const
  {
    std::array<T, FIELD_COUNT> avg;
    std::fill(avg.begin(), avg.end(), T(0));
    T queue_weight_norm = 0;
    for (auto& xml_element_node : data)
    {
      queue_weight_norm += xml_element_node.walker_weight;
      for (size_t i = 0; i < FIELD_COUNT; i++)
        avg[i] += xml_element_node.properties[i] * xml_element_node.walker_weight;
    }
    for (size_t i = 0; i < FIELD_COUNT; i++)
      avg[i] /= queue_weight_norm;
    return avg;
  }

  auto size() const { return data.size(); }

private:
  std::deque<value_type> data;
  const size_t max_entries_;
};

}
#endif
