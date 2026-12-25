

#include "CellGeometry.h"
#include "PeriodicCell/BravaisCell.h"
#include <type_traits>

namespace simlib
{

CellGeometry::CellGeometry() = default;

template<typename>
constexpr auto false_for_any_type = false;

CellGeometry::CellGeometry(const PeriodicCell& sim_cell) : sim_cell_(sim_cell) { rebuildLRBox(); }

void CellGeometry::rebuildLRBox()
{
  if (sim_cell_.getCellType() != CELL_NONPERIODIC)
  {
    sim_cell_.computeSplitCutoffs(sim_cell_.getRealCutoffs());
    lr_cell_  = sim_cell_;
    bool lr_box_scaled = false;
    if (sim_cell_.getCellType() == CELL_SLAB && sim_cell_.getVacuumFactor() != 1.0)
    {
      lr_cell_.getCellMatrix()(2, 0) *= sim_cell_.getVacuumFactor();
      lr_cell_.getCellMatrix()(2, 1) *= sim_cell_.getVacuumFactor();
      lr_cell_.getCellMatrix()(2, 2) *= sim_cell_.getVacuumFactor();
      lr_box_scaled = true;
    }
    else if (sim_cell_.getCellType() == CELL_WIRE && sim_cell_.getVacuumFactor() != 1.0)
    {
      lr_cell_.getCellMatrix()(1, 0) *= sim_cell_.getVacuumFactor();
      lr_cell_.getCellMatrix()(1, 1) *= sim_cell_.getVacuumFactor();
      lr_cell_.getCellMatrix()(1, 2) *= sim_cell_.getVacuumFactor();
      lr_cell_.getCellMatrix()(2, 0) *= sim_cell_.getVacuumFactor();
      lr_cell_.getCellMatrix()(2, 1) *= sim_cell_.getVacuumFactor();
      lr_cell_.getCellMatrix()(2, 2) *= sim_cell_.getVacuumFactor();
      lr_box_scaled = true;
    }
    lr_cell_.reset();
    lr_cell_.computeSplitCutoffs(lr_cell_.getRealCutoffs());
    lr_cell_.printSplitCutoffs(run_log());

    if (lr_box_scaled)
    {
      run_summary() << "  Simulation box changed by void_region supercell conditions" << std::endl;
      run_log() << "--------------------------------------- " << std::endl;
      lr_cell_.print(run_log());
      run_log() << "--------------------------------------- " << std::endl;
    }
    lr_cell_.reset();
    lr_cell_.computeSplitCutoffs(lr_cell_.getRealCutoffs());
    lr_cell_.printSplitCutoffs(run_log());

    kvec_store_.updateKGrid(lr_cell_, lr_cell_.LR_recip_cutoff, lr_cell_.ndim);
  }
}

}
