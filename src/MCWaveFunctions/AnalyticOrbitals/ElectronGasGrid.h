

#ifndef SIMLIB_ELECTRON_GAS_GRID_H
#define SIMLIB_ELECTRON_GAS_GRID_H

#include "PeriodicCell/BravaisCell.h"
#include <array>

namespace simlib
{
template<class T>
struct ElectronGasGrid
{
  using GridLattice_t = BravaisCell<T, CORE_DIM>;

  const GridLattice_t& PeriodicCell;
  static constexpr std::array<int, 31> cumulative_shell_counts{1,   7,   19,  27,  33,  57,  81,  93,  123, 147, 171,
                                                      179, 203, 251, 257, 305, 341, 365, 389, 437, 461, 485,
                                                      515, 587, 619, 691, 739, 751, 799, 847, 895};

  ElectronGasGrid(const GridLattice_t& lat) : PeriodicCell(lat) {}
  ~ElectronGasGrid() = default;


  inline int getAxisCount(int nup) const { return static_cast<int>(std::pow(static_cast<T>(nup), 1.0 / 3.0)) / 2 + 1; }

  inline int countShellKpoints(int nsh) const
  {
    if (nsh < cumulative_shell_counts.size())
      return cumulative_shell_counts[nsh];
    else
      return -1;
  }

  inline int locateShell(int kpt_count) const
  {
    auto loc = std::upper_bound(cumulative_shell_counts.begin(), cumulative_shell_counts.end(), kpt_count);
    if (loc < cumulative_shell_counts.end())
      return loc - cumulative_shell_counts.begin() - 1;
    else
      return getAxisCount(kpt_count);
  }

  inline T cellEdgeFromRs(int particle_tally, T ws_rad_in) const { return std::pow(4.0 * M_PI * particle_tally / 3.0, 1.0 / 3.0) * ws_rad_in; }
};

}
#endif
