

#ifndef SIMLIB_ORBITALSET_INFO_H
#define SIMLIB_ORBITALSET_INFO_H

#include "MCWaveFunctions/OrbitalSets/OrbitalInfo.h"
#include "MiscTools/IterHelpers.h"


namespace simlib
{
class OrbitalSetInfo
{
public:
  using WorkFloatType  = MCTraits::WorkFloatType;
  using state_ptrs_t  = std::vector<OrbitalInfo*>;
  using sort_kinds = orbitalinfo::sort_kinds;

  OrbitalSetInfo();
  ~OrbitalSetInfo();

  void add(OrbitalInfo& state);
  void add(OrbitalInfo* state);
  void add(std::vector<OrbitalInfo*>& orbital_info_list);
  void add(OrbitalSetInfo& other);
  void endOptimization(sort_kinds ord = orbitalinfo::no_order, WorkFloatType tol = 1e-6);

  bool all_covered() const;
  bool partial() const;
  bool has_index_list() const;
  bool has_energy_values() const;

  int size() const;
  const OrbitalInfo* operator[](int s) const;
  const OrbitalInfo* operator[](int s);

  int first_index_of() const;
  int top_index() const;
  WorkFloatType energy_window_size() const;

  bool has_no_gaps() const;
  bool unordered() const;
  bool index_sorted() const;
  bool energy_sorted() const;

  void print_report(const std::string& pad = "");

  template<typename STATEINFO>
  inline void endOptimization(std::vector<STATEINFO*>& orbital_info_list, sort_kinds ord = orbitalinfo::no_order, WorkFloatType tol = 1e-6)
  {
    for (int i = 0; i < orbital_info_list.size(); ++i)
      add(orbital_info_list[i]);
    endOptimization(ord, tol);
  }

  template<typename STATEINFO>
  inline void endOptimization(std::vector<int>& subset,
                     std::vector<STATEINFO*>& orbital_info_list,
                     sort_kinds ord = orbitalinfo::no_order,
                     WorkFloatType tol  = 1e-6)
  {
    for (int i = 0; i < subset.size(); ++i)
      add(orbital_info_list[subset[i]]);
    endOptimization(ord, tol);
  }

private:
  bool is_finalized;

  bool all_indices_set;

  bool all_energies_set;

  sort_kinds order;

  WorkFloatType energy_window;

  int orbital_range_lo;

  int orbital_range_hi;

  std::vector<OrbitalInfo*> orbital_info_store;

  void sort_by_index();

  void sort_by_energy(WorkFloatType tol);

  void tally_degeneracies();

  void classify_order(WorkFloatType tol);

  void reopen();

  void clear();

  friend class OrbitalSetBuilder;
};


template<typename STATEINFO>
struct OrbitalSetInfoSimple
{
  using WorkFloatType = MCTraits::WorkFloatType;
  std::vector<STATEINFO*> orbital_info_store;

  OrbitalSetInfoSimple() {}

  ~OrbitalSetInfoSimple() { release_pointers(orbital_info_store.begin(), orbital_info_store.end()); }

  inline void add(STATEINFO* state)
  {
    orbital_info_store.push_back(state);
    state = 0;
  }

  inline void clear()
  {
    release_pointers(orbital_info_store.begin(), orbital_info_store.end());
    orbital_info_store.clear();
  }

  int size() const { return orbital_info_store.size(); }

  STATEINFO* operator[](int s) const { return orbital_info_store[s]; }

  STATEINFO*& operator[](int s) { return orbital_info_store[s]; }

  void sort_by_index() { sort(orbital_info_store.begin(), orbital_info_store.end(), orbitalinfo::index_less); }

  void sort_by_energy(WorkFloatType tol = 1e-6, bool stamp_indices = false)
  {
    orbitalinfo::EnergyComparator energy_ranking(tol);
    sort(orbital_info_store.begin(), orbital_info_store.end(), energy_ranking);
    if (stamp_indices)
      for (int i = 0; i < size(); ++i)
        orbital_info_store[i]->index = i;
  }
};

}

#endif
