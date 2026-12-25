

#include "DensityHistogram.h"
#include "CoreData/AttributeCollection.h"
#include "FarField/PeriodicCoulombSingleton.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/Walkers/WalkerPopulation.h"

#include <stdexcept>

namespace simlib
{
using PeriodicHandlerType  = PeriodicCoulombSingleton::PeriodicHandlerType;
using GridBaseAlias       = PeriodicCoulombSingleton::GridBaseAlias;
using RadialSplineType = PeriodicCoulombSingleton::RadialSplineType;


DensityHistogram::DensityHistogram(ParticleSystem& electron_particle_ref)
{
  move_scheme_.set(ACCUMULATE_BIT, 1);
  pbc_enabled_ = (electron_particle_ref.cellLattice().periodicity_kind != CELL_NONPERIODIC);
  for (int dim = 0; dim < CORE_DIM; ++dim)
  {
    grid_upper_[dim]  = electron_particle_ref.cellLattice().extents[dim];
    inv_extent_[dim] = 1.0 / electron_particle_ref.cellLattice().extents[dim];
  }
}

std::unique_ptr<HamiltonianTerm> DensityHistogram::makeReplica(ParticleSystem& qp) const
{
  return std::make_unique<DensityHistogram>(*this);
}

void DensityHistogram::resize()
{
  for (int i = 0; i < CORE_DIM; ++i)
  {
    inv_bin_width_[i] = 1.0 / bin_width_[i];
    grid_shape_[i] = static_cast<int>(inv_bin_width_[i]);
    if (grid_shape_[i] < 2)
    {
      RUN_ABORT("DensityHistogram::resize invalid bin size");
    }
  }
  run_log() << " DensityHistogram bin_size= " << grid_shape_ << " delta = " << bin_width_ << std::endl;
  grid_shape_[CORE_DIM] = grid_shape_[0] * grid_shape_[1] * grid_shape_[2];
}

DensityHistogram::Result_t DensityHistogram::tally_walker_energies(ParticleSystem& P)
{
  if (bound_walker_ == nullptr)
  {
    throw std::invalid_argument("calling DensityHistogram::tally_walker_energies needs the weight of the walkers");
  }

  const WorkFloatType wgt = bound_walker_->BranchWeight;

  if (pbc_enabled_)
  {
    for (int iat = 0; iat < P.particleCount(); ++iat)
    {
      PointVec ru;
      ru    = P.cellLattice().toLattice(P.R[iat]);
      int i = static_cast<int>(inv_bin_width_[0] * (ru[0] - std::floor(ru[0])));
      int j = static_cast<int>(inv_bin_width_[1] * (ru[1] - std::floor(ru[1])));
      int k = static_cast<int>(inv_bin_width_[2] * (ru[2] - std::floor(ru[2])));
      P.CollectedValues[binBufferIndex(i, j, k)] += wgt;
    }
  }
  else
  {
    for (int iat = 0; iat < P.particleCount(); ++iat)
    {
      PointVec ru;
      for (int dim = 0; dim < CORE_DIM; dim++)
      {
        ru[dim] = (P.R[iat][dim] - grid_lower_[dim]) * inv_extent_[dim];
      }
      if (ru[0] > 0.0 && ru[1] > 0.0 && ru[2] > 0.0 && ru[0] < 1.0 && ru[1] < 1.0 && ru[2] < 1.0)
      {
        int i = static_cast<int>(inv_bin_width_[0] * (ru[0] - std::floor(ru[0])));
        int j = static_cast<int>(inv_bin_width_[1] * (ru[1] - std::floor(ru[1])));
        int k = static_cast<int>(inv_bin_width_[2] * (ru[2] - std::floor(ru[2])));
        P.CollectedValues[binBufferIndex(i, j, k)] += wgt;
      }
    }
  }
  return 0.0;
}

void DensityHistogram::declareObservableSlots(PropertyRecord& plist) {}

void DensityHistogram::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  property_slot_ = estimator_buffer.current();
  std::vector<WorkFloatType> tmp(grid_shape_[CORE_DIM]);
  estimator_buffer.add(tmp.begin(), tmp.end());
}

void DensityHistogram::declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  int loc = obs_schema.size();
  std::vector<int> ng(CORE_DIM);
  for (int i = 0; i < CORE_DIM; ++i)
    ng[i] = grid_shape_[i];
  obs_schema.emplace_back(h5io_group_path{tally_label_});
  auto& h5o = obs_schema.back();
  h5o.set_shape(ng, property_slot_);
}

void DensityHistogram::writeObservableValues(PropertyRecord& plist) {}

void DensityHistogram::writeParticleValues(PropertyRecord& plist, int offset) {}

bool DensityHistogram::put(xmlNodePtr cur)
{
  bin_width_ = 0.1;
  std::vector<double> delta;
  CoreAttributeSet attrib;
  attrib.add(grid_lower_[0], "x_min");
  attrib.add(grid_lower_[1], "y_min");
  attrib.add(grid_lower_[2], "z_min");
  attrib.add(grid_upper_[0], "x_max");
  attrib.add(grid_upper_[1], "y_max");
  attrib.add(grid_upper_[2], "z_max");
  attrib.add(bin_width_, "delta");
  attrib.put(cur);
  if (!pbc_enabled_)
  {
    for (int dim = 0; dim < CORE_DIM; ++dim)
      inv_extent_[dim] = 1.0 / (grid_upper_[dim] - grid_lower_[dim]);
  }
  resize();
  return true;
}

bool DensityHistogram::get(std::ostream& os) const
{
  os << tally_label_ << " bin =" << bin_width_ << " bohrs " << std::endl;
  return true;
}

std::string DensityHistogram::classIdentifier() const { return "DensityHistogram"; }

int DensityHistogram::binBufferIndex(int i, int j, int k) const noexcept
{
  return property_slot_ + k + grid_shape_[2] * (j + grid_shape_[1] * i);
}

}
