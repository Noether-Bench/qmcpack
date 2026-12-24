

#ifndef SIMLIB_ORBITALSET_INPUT_INFO_H
#define SIMLIB_ORBITALSET_INPUT_INFO_H

#include "MCWaveFunctions/OrbitalSets/OrbitalSetInfo.h"


namespace simlib
{
struct OrbitalSetInputInfo
{
  using WorkFloatType   = MCTraits::WorkFloatType;
  using index_list_t  = std::vector<int>;
  using energy_list_t = std::vector<WorkFloatType>;

  int group;
  int size;
  int orbital_range_lo;
  int orbital_range_hi;
  std::string occ;
  index_list_t multi_index;
  WorkFloatType energy_limit;
  WorkFloatType energy_lower;
  WorkFloatType energy_upper;
  energy_list_t energy_values;
  WorkFloatType match_tolerance;

  bool has_count;
  bool has_index_window;
  bool has_occupation;
  bool has_cutoff;
  bool has_energy_window;
  bool has_index_list;
  bool has_energy_values;

  bool has_index_data;
  bool has_energy_data;

  bool legacy_input;

  int min_state_index;
  int max_state_index;
  WorkFloatType min_state_energy;
  WorkFloatType max_state_energy;

  bool occupied_indices_ready;
  std::vector<bool> occupancy_flags;
  index_list_t occupied_indices;

  OrbitalSetInputInfo(xmlNodePtr cur) { put(cur); }

  OrbitalSetInputInfo() { reset(); }

  ~OrbitalSetInputInfo() {}

  void reset();

  void put(xmlNodePtr cur);

  void print_report(const std::string& pad = "");

  inline int first_index_of() { return min_state_index; }

  inline int top_index() { return max_state_index; }

  inline WorkFloatType energy_floor() { return min_state_energy; }

  inline WorkFloatType energy_ceiling() { return max_state_energy; }

  index_list_t& select_state_indices(const std::vector<std::unique_ptr<OrbitalSetInfo>>& orbital_info_vector);

  inline index_list_t& select_state_indices(xmlNodePtr cur, const std::vector<std::unique_ptr<OrbitalSetInfo>>& orbital_info_vector)
  {
    put(cur);
    return select_state_indices(orbital_info_vector);
  }


private:
  void compute_index_bounds();
  void compute_energy_bounds();

  void claim_count();
  void claim_index_window();
  void claim_occupation();
  void claim_index_list();
  void claim_cutoff(const OrbitalSetInfo& orbital_info_store);
  void claim_energy_window(const OrbitalSetInfo& orbital_info_store);
  void claim_energy_values(const OrbitalSetInfo& orbital_info_store);

  void claim(const std::string& loc, const index_list_t& ind);
};

}

#endif
