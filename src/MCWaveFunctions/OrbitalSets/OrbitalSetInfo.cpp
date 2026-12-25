

#include "OrbitalSetInfo.h"
#include <limits>


namespace simlib
{
using WorkFloatType = MCTraits::WorkFloatType;
using namespace orbitalinfo;

constexpr WorkFloatType unset_energy_window = std::numeric_limits<WorkFloatType>::max();
constexpr int unset_index           = -1;


OrbitalSetInfo::OrbitalSetInfo() { reopen(); }

OrbitalSetInfo::~OrbitalSetInfo() { release_pointers(orbital_info_store.begin(), orbital_info_store.end()); }

void OrbitalSetInfo::endOptimization(sort_kinds ord, WorkFloatType tol)
{
  if (!all_covered())
  {
    orbital_range_lo            = std::numeric_limits<int>::max();
    orbital_range_hi            = std::numeric_limits<int>::min();
    all_indices_set      = true;
    all_energies_set     = true;
    state_ptrs_t::iterator i = orbital_info_store.begin(), end_it = orbital_info_store.end();
    for (; i != end_it; ++i)
    {
      OrbitalInfo& s = **i;
      orbital_range_lo  = std::min(s.index, orbital_range_lo);
      orbital_range_hi  = std::max(s.index, orbital_range_hi);
      all_indices_set &= s.index_known();
      all_energies_set &= s.energy_known();
    }
    if (!has_index_list())
      RUN_ABORT(
          "OrbitalSetInfo::endOptimization\n  indices have not been assigned to states as required\n  this is a developer error");
    if (ord == orbitalinfo::index_sorted)
      sort_by_index();
    else if (ord == orbitalinfo::energy_sorted)
      sort_by_energy(tol);
    else
      classify_order(tol);
    is_finalized = true;
  }
}

void OrbitalSetInfo::add(OrbitalInfo& state) { orbital_info_store.push_back(state.copy()); }

void OrbitalSetInfo::add(OrbitalInfo* state) { orbital_info_store.push_back(state->copy()); }

void OrbitalSetInfo::add(std::vector<OrbitalInfo*>& orbital_info_list)
{
  for (int i = 0; i < orbital_info_list.size(); ++i)
    add(orbital_info_list[i]);
}

void OrbitalSetInfo::add(OrbitalSetInfo& other)
{
  state_ptrs_t::iterator so = other.orbital_info_store.begin(), other_end = other.orbital_info_store.end();
  for (; so != other_end; ++so)
    add((*so));
}

void OrbitalSetInfo::clear()
{
  release_pointers(orbital_info_store.begin(), orbital_info_store.end());
  orbital_info_store.clear();
  reopen();
}

bool OrbitalSetInfo::has_index_list() const { return all_indices_set; }

bool OrbitalSetInfo::has_energy_values() const { return all_energies_set; }

bool OrbitalSetInfo::has_no_gaps() const { return orbital_range_hi - orbital_range_lo == size() - 1; }

void OrbitalSetInfo::print_report(const std::string& pad)
{
  run_log() << pad << "all_covered           = " << all_covered() << std::endl;
  if (all_covered())
  {
    run_log() << pad << "first_index_of  = " << first_index_of() << std::endl;
    run_log() << pad << "top_index  = " << top_index() << std::endl;
    run_log() << pad << "has_no_gaps         = " << has_no_gaps() << std::endl;
    run_log() << pad << "has_energy_values       = " << has_energy_values() << std::endl;
    run_log() << pad << "energy_sorted     = " << energy_sorted() << std::endl;
    if (energy_sorted())
      run_log() << pad << "energy_window_size   = " << energy_window_size() << std::endl;
    run_log() << pad << "# of orbital_info_store        = " << size() << std::endl;
    run_log() << pad << "state information:" << std::endl;
    state_ptrs_t::iterator s = orbital_info_store.begin(), last_state = orbital_info_store.end();
    std::string indent2 = pad + "    ";
    int ns           = 0;
    for (; s != last_state; ++s, ++ns)
    {
      run_log() << pad << "  state " << ns << std::endl;
      (*s)->print_report(indent2);
    }
  }
  run_log().flush();
}

void OrbitalSetInfo::tally_degeneracies()
{
  if (energy_sorted())
  {
    state_ptrs_t::iterator degen_it, s = orbital_info_store.begin(), last_state = orbital_info_store.end();
    while (s != last_state)
    {
      int g = 1;
      degen_it  = s;
      ++degen_it;
      while (degen_it != last_state && std::abs((*degen_it)->energy_unit_set - (*s)->energy_unit_set) < energy_window)
      {
        g++;
        ++degen_it;
      }
      (*s)->level_multiplicity = g;
      for (int n = 0; n < g; ++n)
      {
        (*s)->level_multiplicity = g;
        ++s;
      }
    }
  }
}

bool OrbitalSetInfo::all_covered() const { return is_finalized; }

bool OrbitalSetInfo::partial() const { return size() > 0 && !all_covered(); }

int OrbitalSetInfo::size() const { return orbital_info_store.size(); }

const OrbitalInfo* OrbitalSetInfo::operator[](int s) const { return orbital_info_store[s]; }

const OrbitalInfo* OrbitalSetInfo::operator[](int s) { return orbital_info_store[s]; }

int OrbitalSetInfo::first_index_of() const { return orbital_range_lo; }

int OrbitalSetInfo::top_index() const { return orbital_range_hi; }

WorkFloatType OrbitalSetInfo::energy_window_size() const { return energy_window; }

bool OrbitalSetInfo::unordered() const { return order == orbitalinfo::unordered; }

bool OrbitalSetInfo::index_sorted() const { return order == orbitalinfo::index_sorted || order == energy_and_index_sorted; }

bool OrbitalSetInfo::energy_sorted() const
{ return order == orbitalinfo::energy_sorted || order == energy_and_index_sorted; }

void OrbitalSetInfo::sort_by_index()
{
  sort(orbital_info_store.begin(), orbital_info_store.end(), index_less);
  order = orbitalinfo::index_sorted;
}

void OrbitalSetInfo::sort_by_energy(WorkFloatType tol)
{
  if (!has_energy_values())
    RUN_ABORT("SHOSetInfo::sort_by_energy  not all states have an energy assigned");
  energy_window = tol;
  EnergyComparator energy_ranking(energy_window);
  sort(orbital_info_store.begin(), orbital_info_store.end(), energy_ranking);
  order = orbitalinfo::energy_sorted;
  tally_degeneracies();
}

void OrbitalSetInfo::classify_order(WorkFloatType tol)
{
  auto by_index_ok  = false;
  auto by_energy_ok = false;
  state_ptrs_t::iterator prev_state, s;
  s = orbital_info_store.begin();
  for (int i = 1; i < size(); ++i)
  {
    prev_state = s;
    ++s;
    by_index_ok &= index_less(*prev_state, *s);
  }
  if (has_energy_values())
  {
    energy_window = tol;
    EnergyComparator energy_ranking(energy_window);
    s = orbital_info_store.begin();
    for (int i = 1; i < size(); ++i)
    {
      prev_state = s;
      ++s;
      by_energy_ok &= energy_ranking(*prev_state, *s);
    }
  }
  if (by_index_ok && by_energy_ok)
    order = energy_and_index_sorted;
  else if (by_index_ok)
    order = orbitalinfo::index_sorted;
  else if (by_energy_ok)
    order = orbitalinfo::energy_sorted;
  else
    order = orbitalinfo::unordered;
  tally_degeneracies();
}

void OrbitalSetInfo::reopen()
{
  is_finalized      = false;
  order            = no_order;
  all_indices_set  = false;
  all_energies_set = false;
  energy_window       = unset_energy_window;
  orbital_range_lo        = unset_index;
  orbital_range_hi        = unset_index;
}

}
