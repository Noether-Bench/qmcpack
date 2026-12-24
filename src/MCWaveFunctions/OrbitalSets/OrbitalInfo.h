

#ifndef SIMLIB_ORBITAL_INFO_H
#define SIMLIB_ORBITAL_INFO_H

#include <ConfigDefs.h>

namespace simlib
{
struct OrbitalInfo
{
  using WorkFloatType = MCTraits::WorkFloatType;

  enum
  {
    DIM = CORE_DIM
  };

  static const int unset_index;
  static const int unset_degeneracy;
  static const WorkFloatType unset_energy;

  int index;

  int level_multiplicity;

  WorkFloatType energy_unit_set;

  OrbitalInfo();

  OrbitalInfo(int index_in_set, WorkFloatType en = unset_energy);

  virtual ~OrbitalInfo() {}


  inline bool index_known() const { return index != unset_index; }

  inline bool energy_known() const { return energy_unit_set != unset_energy; }

  inline bool degeneracy_known() const { return level_multiplicity != unset_degeneracy; }

  inline OrbitalInfo* copy() { return new OrbitalInfo(*this); }

  void print_report(const std::string& pad = "") const;
};


namespace orbitalinfo
{
enum sort_kinds
{
  index_sorted = 0,
  energy_sorted,
  energy_and_index_sorted,
  unordered,
  no_order
};

inline bool index_less(const OrbitalInfo* left, const OrbitalInfo* right) { return left->index < right->index; }

struct EnergyComparator
{
  using WorkFloatType = MCTraits::WorkFloatType;
  WorkFloatType energy_window;
  EnergyComparator(WorkFloatType tol = 1e-6) : energy_window(tol) {};
  ~EnergyComparator() {};
  inline bool operator()(const OrbitalInfo* left, const OrbitalInfo* right)
  {
    if (std::abs(left->energy_unit_set - right->energy_unit_set) < energy_window)
      return index_less(left, right);
    else
      return left->energy_unit_set < right->energy_unit_set;
  }
};
}


}

#endif
