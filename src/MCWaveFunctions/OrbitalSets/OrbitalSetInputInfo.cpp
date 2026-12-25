

#include "OrbitalSetInputInfo.h"
#include "CoreData/AttributeCollection.h"
#include "MiscTools/unit_factors.h"
#include <limits>

namespace simlib
{
using WorkFloatType = MCTraits::WorkFloatType;

const int unset_int          = std::numeric_limits<int>::min();
const WorkFloatType unset_real     = std::numeric_limits<WorkFloatType>::max();
const std::string& unset_string = "none";


void OrbitalSetInputInfo::reset()
{
  group        = 0;
  size         = unset_int;
  orbital_range_lo    = unset_int;
  orbital_range_hi    = unset_int;
  occ          = unset_string;
  energy_limit         = unset_real;
  energy_lower   = unset_real;
  energy_upper   = unset_real;
  match_tolerance = unset_real;

  min_state_index   = unset_int;
  max_state_index  = unset_int;
  min_state_energy  = unset_real;
  max_state_energy = unset_real;

  has_count         = false;
  has_index_window  = false;
  has_occupation          = false;
  has_cutoff         = false;
  has_energy_window = false;
  has_index_list      = false;
  has_energy_values     = false;
  has_index_data   = false;
  has_energy_data  = false;

  legacy_input = false;

  occupied_indices_ready = false;
}


void OrbitalSetInputInfo::put(xmlNodePtr cur)
{
  using namespace UnitFactors;

  reset();

  multi_index.clear();
  energy_values.clear();

  std::string source_units = unset_string;

  CoreAttributeSet attrib;
  attrib.add(group, "group");
  attrib.add(size, "size");
  attrib.add(orbital_range_lo, "orbital_range_lo");
  attrib.add(orbital_range_hi, "orbital_range_hi");
  attrib.add(occ, "occ");
  attrib.add(energy_limit, "energy_limit");
  attrib.add(energy_lower, "energy_lower");
  attrib.add(energy_upper, "energy_upper");
  attrib.add(source_units, "unitid");
  attrib.put(cur);

  has_count         = size != unset_int;
  has_index_window  = orbital_range_lo != unset_int && orbital_range_hi != unset_int;
  has_occupation          = occ != unset_string;
  has_cutoff         = energy_limit != unset_real;
  has_energy_window = energy_lower != unset_real && energy_upper != unset_real;
  has_index_list      = false;
  has_energy_values     = false;

  if (group < 0)
    RUN_ABORT("OrbitalSetInputInfo::put  group must be positive");

  if (has_cutoff || has_energy_window)
  {
    print_report();
    if (source_units == unset_string)
      RUN_ABORT("OrbitalSetInputInfo::put  energy_limit or energy range present, but unitid have not been provided");
    unitid energy_unit_name = parse_energy_unit(source_units);
    if (has_cutoff)
      energy_limit = transformCoords(energy_limit, energy_unit_name, Ha);
    else if (has_energy_window)
    {
      energy_lower = transformCoords(energy_lower, energy_unit_name, Ha);
      energy_upper = transformCoords(energy_upper, energy_unit_name, Ha);
    }
  }

  xmlNodePtr xml_element_node = cur->xmlChildrenNode;
  while (xml_element_node != NULL)
  {
    std::string node_tag((const char*)xml_element_node->name);
    if (node_tag == "multi_index")
    {
      has_index_list = true;
      loadArrayContent(multi_index, xml_element_node);
    }
    else if (node_tag == "energy_values")
    {
      has_energy_values = true;
      source_units     = unset_string;
      CoreAttributeSet attrib;
      attrib.add(match_tolerance, "match_tolerance");
      attrib.add(source_units, "unitid");
      attrib.put(xml_element_node);
      loadArrayContent(energy_values, xml_element_node);
      if (source_units == unset_string)
        RUN_ABORT("OrbitalSetInputInfo::put  energies present, but unitid have not been provided");
      unitid energy_unit_name = parse_energy_unit(source_units);
      if (match_tolerance == unset_real)
        match_tolerance = 1e-6;
      else
        match_tolerance = transformCoords(match_tolerance, energy_unit_name, Ha);

      std::vector<double> converted_energies;
      rescale_array(converted_energies, energy_unit_name, Ha);

      sort(energy_values.begin(), energy_values.end());
    }
    xml_element_node = xml_element_node->next;
  }

  has_index_data  = has_count || has_index_window || has_occupation || has_index_list;
  has_energy_data = has_cutoff || has_energy_window || has_energy_values;

  legacy_input = !(has_index_data && !has_count) && !has_energy_data;

  compute_index_bounds();

  compute_energy_bounds();
}


void OrbitalSetInputInfo::compute_index_bounds()
{
  if (has_index_data)
  {
    min_state_index  = std::numeric_limits<int>::max();
    max_state_index = std::numeric_limits<int>::min();
    if (has_count)
    {
      min_state_index  = std::min(min_state_index, 0);
      max_state_index = std::max(max_state_index, size - 1);
    }
    if (has_index_window)
    {
      min_state_index  = std::min(min_state_index, orbital_range_lo);
      max_state_index = std::max(max_state_index, orbital_range_hi);
    }
    if (has_occupation)
    {
      int lo_idx = -1;
      int hi_idx = -1;
      for (int i = 0; i < occ.size(); ++i)
        if (occ[i] == '1')
        {
          if (lo_idx == -1)
            lo_idx = i;
          hi_idx = i;
        }
      if (lo_idx != -1)
        min_state_index = std::min(min_state_index, lo_idx);
      if (hi_idx != -1)
        max_state_index = std::max(max_state_index, hi_idx);
    }
    if (has_index_list)
      for (int i = 0; i < multi_index.size(); ++i)
      {
        int ind       = multi_index[i];
        min_state_index  = std::min(min_state_index, ind);
        max_state_index = std::max(max_state_index, ind);
      }
  }
}


void OrbitalSetInputInfo::compute_energy_bounds()
{
  if (has_energy_data)
  {
    min_state_energy  = unset_real;
    max_state_energy = -unset_real;
    if (has_cutoff)
    {
      min_state_energy  = std::min(min_state_energy, -unset_real);
      max_state_energy = std::max(max_state_energy, energy_limit);
    }
    if (has_energy_window)
    {
      min_state_energy  = std::min(min_state_energy, energy_lower);
      max_state_energy = std::max(max_state_energy, energy_upper);
    }
    if (has_energy_values)
      for (int i = 0; i < energy_values.size(); ++i)
      {
        WorkFloatType en    = energy_values[i];
        min_state_energy  = std::min(min_state_energy, en);
        max_state_energy = std::max(max_state_energy, en);
      }
  }
}


void OrbitalSetInputInfo::print_report(const std::string& pad)
{
  run_log() << pad << "SPOSetInput summary" << std::endl;
  run_log() << pad << "  has_count         = " << has_count << std::endl;
  run_log() << pad << "  has_index_window  = " << has_index_window << std::endl;
  run_log() << pad << "  has_occupation          = " << has_occupation << std::endl;
  run_log() << pad << "  has_cutoff         = " << has_cutoff << std::endl;
  run_log() << pad << "  has_energy_window = " << has_energy_window << std::endl;
  run_log() << pad << "  has_index_list      = " << has_index_list << std::endl;
  run_log() << pad << "  has_energy_values     = " << has_energy_values << std::endl;
  run_log() << pad << "  group            = " << group << std::endl;
  run_log() << pad << "  size             = " << size << std::endl;
  run_log() << pad << "  orbital_range_lo        = " << orbital_range_lo << std::endl;
  run_log() << pad << "  orbital_range_hi        = " << orbital_range_hi << std::endl;
  run_log() << pad << "  occ              = " << occ << std::endl;
  run_log() << pad << "  energy_limit             = " << energy_limit << std::endl;
  run_log() << pad << "  energy_lower       = " << energy_lower << std::endl;
  run_log() << pad << "  energy_upper       = " << energy_upper << std::endl;
  run_log() << pad << "  # of multi_index     = " << multi_index.size() << std::endl;
  run_log() << pad << "  multi_index          = \n    ";
  for (int i = 0; i < multi_index.size(); ++i)
    run_log() << multi_index[i] << " ";
  run_log() << std::endl;
  run_log() << pad << "  # of energy_values    = " << energy_values.size() << std::endl;
  run_log() << pad << "  energy_values         = \n    ";
  for (int i = 0; i < energy_values.size(); ++i)
    run_log() << energy_values[i] << " ";
  run_log() << std::endl;
  run_log() << pad << "  match_tolerance     = " << match_tolerance << std::endl;
  run_log() << pad << "  min_state_index     = " << min_state_index << std::endl;
  run_log() << pad << "  max_state_index    = " << max_state_index << std::endl;
  run_log() << pad << "  min_state_energy    = " << min_state_energy << std::endl;
  run_log() << pad << "  max_state_energy   = " << max_state_energy << std::endl;
  run_log() << pad << "end SPOSetInput summary" << std::endl;
  run_log().flush();
}


OrbitalSetInputInfo::index_list_t& OrbitalSetInputInfo::select_state_indices(const std::vector<std::unique_ptr<OrbitalSetInfo>>& orbital_info_vector)
{
  if (!occupied_indices_ready)
  {
    occupied_indices.clear();

    if (group >= orbital_info_vector.size())
      RUN_ABORT("OrbitalSetInputInfo::select_state_indices  orbital group index is out of range");

    const OrbitalSetInfo& orbital_info_store = *orbital_info_vector[group];

    bool energy_data_missing = orbital_info_store.partial() || !orbital_info_store.has_index_list() || !orbital_info_store.has_energy_values();
    if (has_energy_data && energy_data_missing)
      RUN_ABORT("OrbitalSetInputInfo::select_state_indices\n  energies requested for orbitalset\n  but state info is incomplete");

    occupancy_flags.clear();

    claim_count();
    claim_index_window();
    claim_occupation();
    claim_index_list();
    claim_cutoff(orbital_info_store);
    claim_energy_window(orbital_info_store);
    claim_energy_values(orbital_info_store);

    sort(occupied_indices.begin(), occupied_indices.end());

    if (occupied_indices[occupied_indices.size() - 1] >= orbital_info_store.size())
      RUN_ABORT("OrbitalSetInputInfo::select_state_indices  requested state indices outside the range of states");

    if (occupied_indices.size() == 0)
      RUN_ABORT("OrbitalSetInputInfo::select_state_indices  no states matched request");

    occupied_indices_ready = true;
  }

  return occupied_indices;
}


void OrbitalSetInputInfo::claim_count()
{
  if (has_count)
  {
    index_list_t ind;
    for (int i = 0; i < size; ++i)
      ind.push_back(i);
    claim("size", ind);
  }
}

void OrbitalSetInputInfo::claim_index_window()
{
  if (has_index_window)
  {
    index_list_t ind;
    for (int i = orbital_range_lo; i < orbital_range_hi; ++i)
      ind.push_back(i);
    claim("index_range", ind);
  }
}

void OrbitalSetInputInfo::claim_index_list()
{
  if (has_index_list)
    claim("multi_index", multi_index);
}

void OrbitalSetInputInfo::claim_occupation()
{
  if (has_occupation)
  {
    index_list_t ind;
    for (int i = 0; i < occ.size(); ++i)
      if (occ[i] == '1')
        ind.push_back(i);
    claim("occ", ind);
  }
}

void OrbitalSetInputInfo::claim_cutoff(const OrbitalSetInfo& orbital_info_store)
{
  if (has_cutoff)
  {
    index_list_t ind;
    for (int i = 0; i < orbital_info_store.size(); ++i)
    {
      const OrbitalInfo& state = *orbital_info_store[i];
      if (state.energy_unit_set < energy_limit)
        ind.push_back(state.index);
    }
    claim("energy_limit", ind);
  }
}

void OrbitalSetInputInfo::claim_energy_window(const OrbitalSetInfo& orbital_info_store)
{
  if (has_energy_window)
  {
    index_list_t ind;
    for (int i = 0; i < orbital_info_store.size(); ++i)
    {
      const OrbitalInfo& state = *orbital_info_store[i];
      if (state.energy_unit_set < energy_upper && state.energy_unit_set >= energy_lower)
        ind.push_back(state.index);
    }
    claim("energy_range", ind);
  }
}

void OrbitalSetInputInfo::claim_energy_values(const OrbitalSetInfo& orbital_info_store)
{
  if (has_energy_values)
  {
    if (!orbital_info_store.energy_sorted())
      RUN_ABORT(
          "OrbitalSetInputInfo::load_indices(energies)\n  states are not energy ordered\n  this is a developer error");
    index_list_t ind;
    int i = 0;
    for (int n = 0; n < energy_values.size(); ++n)
    {
      WorkFloatType e = energy_values[n];
      auto found = false;
      while (i < orbital_info_store.size())
      {
        const OrbitalInfo& state = *orbital_info_store[i];
        while (std::abs(e - state.energy_unit_set) < match_tolerance)
        {
          ind.push_back(state.index);
          i++;
          found = true;
        }
        if (found)
          break;
        else
          i++;
      }
      if (!found)
        RUN_ABORT("OrbitalSetInputInfo::load_indices(energies)\n  energy eigenvalue not found");
    }
    claim("energy_values", ind);
  }
}


void OrbitalSetInputInfo::claim(const std::string& loc, const index_list_t& ind)
{
  int lo_idx = std::numeric_limits<int>::max();
  int hi_idx = std::numeric_limits<int>::min();
  for (int i = 0; i < ind.size(); ++i)
  {
    int dim_number = ind[i];
    lo_idx     = std::min(lo_idx, dim_number);
    hi_idx     = std::max(hi_idx, dim_number);
  }
  if (lo_idx < 0)
    RUN_ABORT("OrbitalSetInputInfo::claim(" + loc + ")\n  indices are negative");
  for (int i = 0; i < ind.size(); ++i)
  {
    int orbital_slot = ind[i];
    if (orbital_slot >= occupancy_flags.size())
    {
      int prior_size = occupancy_flags.size();
      occupancy_flags.resize(orbital_slot + 1);
      for (int j = prior_size; j < occupancy_flags.size(); ++j)
        occupancy_flags[j] = false;
    }
    if (occupancy_flags[orbital_slot])
      RUN_ABORT("OrbitalSetInputInfo::claim(" + loc + ")\n  orbitalset request has overlapping index ranges");
    occupied_indices.push_back(orbital_slot);
    occupancy_flags[orbital_slot] = true;
  }
}

}
