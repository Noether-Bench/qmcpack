

#ifndef SIMLIB_CELL_GEOMETRY_H
#define SIMLIB_CELL_GEOMETRY_H

#include "ConfigDefs.h"
#include "FarField/KSpaceGrid.h"

namespace simlib
{
class ParticleSystemPool;

class CellGeometry
{
public:
  using HighPrecNumber = MCTraits::FullReal;
  CellGeometry();
  explicit CellGeometry(const PeriodicCell& sim_cell);

  const PeriodicCell& getUnitLattice() const { return unit_cell_lattice_; }
  const PeriodicCell& getLongRangeBox() const { return lr_cell_; }
  const KSpaceGrid& getKVectors() const { return kvec_store_; }
  const PeriodicCell& cellLattice() const { return sim_cell_; }
  PeriodicCell& cellLattice() { return sim_cell_; }

  void rebuildLRBox();
private:
  PeriodicCell sim_cell_;
  PeriodicCell unit_cell_lattice_;
  PeriodicCell lr_cell_;

  KSpaceGrid kvec_store_;

  friend class ParticleSystemPool;
};

}
#endif
