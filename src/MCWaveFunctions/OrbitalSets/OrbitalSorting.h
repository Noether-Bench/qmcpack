
#ifndef SIMLIB_ORBITAL_SORTING_H
#define SIMLIB_ORBITAL_SORTING_H

#include <algorithm>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace simlib
{
template<class SortRecord>
void sortOrbitalRecords(double SortRecord::* energy_unit_set,
                      int SortRecord::* kpoint_index,
                      int SortRecord::* band_id,
                      int ordering_mode,
                      std::vector<SortRecord>& band_list)
{
  if (ordering_mode == 0)
    return;
  if (ordering_mode != 1 && ordering_mode != 2)
    throw std::runtime_error("Orbital sort must be 0, 1, or 2");

  std::sort(band_list.begin(), band_list.end(), [&](const SortRecord& left, const SortRecord& right) {
    if (ordering_mode == 2 && left.*band_id != right.*band_id)
      return left.*band_id < right.*band_id;
    return std::tie(left.*energy_unit_set, left.*kpoint_index, left.*band_id) <
        std::tie(right.*energy_unit_set, right.*kpoint_index, right.*band_id);
  });

  for (auto first = band_list.begin(); first != band_list.end();)
  {
    const double band_floor_energy = (*first).*energy_unit_set;
    const int group_orbital_number  = (*first).*band_id;
    auto last                   = first + 1;
    while (last != band_list.end() && (ordering_mode == 1 || (*last).*band_id == group_orbital_number) &&
           (*last).*energy_unit_set - band_floor_energy < 1e-6)
      ++last;
    std::sort(first, last, [&](const SortRecord& left, const SortRecord& right) {
      return std::tie(left.*kpoint_index, left.*band_id, left.*energy_unit_set) <
          std::tie(right.*kpoint_index, right.*band_id, right.*energy_unit_set);
    });
    first = last;
  }
}
}

#endif
