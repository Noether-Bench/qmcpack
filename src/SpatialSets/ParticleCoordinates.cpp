

#include "SpatialSets/ParticleSystem.h"
#include "SpatialSets/ParticlePosTransforms.h"
#include "Threading/OmpSupport.h"
#include "FarField/FourierDensity.h"

namespace simlib
{
void ParticleSystem::transformCoords(const ParticleCoordList& pin, ParticleCoordList& pos_out)
{
  if (pin.getCoordFrame() == pos_out.getCoordFrame())
  {
    pos_out = pin;
    return;
  }
  if (!(pin.getCoordFrame() == CoordFrame::PeriodicCell)) {
    ConvertPosFrame<ParticleCoordList, BaseTensor, DIM>::apply(pin, cellLattice().G, pos_out, 0, pin.size());
  } else {
    ConvertPosFrame<ParticleCoordList, BaseTensor, DIM>::apply(pin, cellLattice().R, pos_out, 0, pin.size());
  }
}

void ParticleSystem::toLatticeUnits(const ParticleCoordList& pin, ParticleCoordList& pos_out)
{
  pos_out.setInputUnit(CoordFrame::PeriodicCell);
  if (pin.getCoordFrame() == CoordFrame::PeriodicCell)
    pos_out = pin;
  else
    ConvertPosFrame<ParticleCoordList, BaseTensor, DIM>::apply(pin, cellLattice().G, pos_out, 0, pin.size());
}

void ParticleSystem::toCartesian(const ParticleCoordList& pin, ParticleCoordList& pos_out)
{
  pos_out.setInputUnit(CoordFrame::Euclidean);
  if (pin.getCoordFrame() == CoordFrame::Euclidean)
    pos_out = pin;
  else
    ConvertPosFrame<ParticleCoordList, BaseTensor, DIM>::apply(pin, cellLattice().R, pos_out, 0, pin.size());
}

void ParticleSystem::toLatticeUnits(ParticleCoordList& positions_inplace)
{
  if (positions_inplace.getCoordFrame() == CoordFrame::PeriodicCell)
    return;
  else
  {
    positions_inplace.setInputUnit(CoordFrame::PeriodicCell);
    ConvertPosFrame<ParticleCoordList, BaseTensor, DIM>::apply(positions_inplace, cellLattice().G, 0, positions_inplace.size());
  }
}

void ParticleSystem::toCartesian(ParticleCoordList& positions_inplace)
{
  if (positions_inplace.getCoordFrame() == CoordFrame::Euclidean)
    return;
  else
  {
    positions_inplace.setInputUnit(CoordFrame::Euclidean);
    ConvertPosFrame<ParticleCoordList, BaseTensor, DIM>::apply(positions_inplace, cellLattice().R, 0, positions_inplace.size());
  }
}

void ParticleSystem::enforceBoundary(const ParticleCoordList& pin, ParticleCoordList& pos_out) { enforceBoundary(pin, pos_out, 0, pin.size()); }

void ParticleSystem::enforceBoundary(const ParticleCoordList& pin, ParticleCoordList& pos_out, int first, int last)
{
  if (pin.getCoordFrame() == CoordFrame::Euclidean)
  {
    if (pos_out.getCoordFrame() == CoordFrame::Euclidean)
      ApplyBoundaryFold<ParticleCoordList, BaseTensor, DIM>::CartesianRewrap(pin, cellLattice().G, cellLattice().R, pos_out, first, last);
    else if (pos_out.getCoordFrame() == CoordFrame::PeriodicCell)
      ApplyBoundaryFold<ParticleCoordList, BaseTensor, DIM>::CartesianToFrac(pin, cellLattice().G, pos_out, first, last);
    else
      throw std::runtime_error("Unknown units conversion");
  }
  else if (pin.getCoordFrame() == CoordFrame::PeriodicCell)
  {
    if (pos_out.getCoordFrame() == CoordFrame::Euclidean)
      ApplyBoundaryFold<ParticleCoordList, BaseTensor, DIM>::FracToCartesian(pin, cellLattice().R, pos_out, first, last);
    else if (pos_out.getCoordFrame() == CoordFrame::PeriodicCell)
      ApplyBoundaryFold<ParticleCoordList, BaseTensor, DIM>::FracRewrap(pin, pos_out, first, last);
    else
      throw std::runtime_error("Unknown units conversion");
  }
  else
    throw std::runtime_error("Unknown units conversion");
}

void ParticleSystem::enforceBoundary(ParticleCoordList& pos)
{
  if (!(pos.getCoordFrame() == CoordFrame::PeriodicCell)) {
    ApplyBoundaryFold<ParticleCoordList, BaseTensor, DIM>::CartesianRewrap(pos, cellLattice().G, cellLattice().R, 0, TotalCount);
  } else {
    ApplyBoundaryFold<ParticleCoordList, BaseTensor, DIM>::FracRewrap(pos, 0, TotalCount);
  }
}

void ParticleSystem::minImageWrap(ParticleCoordList& positions_inplace) const
{
  if (cellLattice().periodicity_kind == CELL_NONPERIODIC)
    return;
  for (int i = 0; i < positions_inplace.size(); ++i)
    cellLattice().minImageWrap(positions_inplace[i]);
}

void ParticleSystem::toLatticeInBox(const ParticleCoordList& pin, ParticleCoordList& pos_out)
{
  pos_out.setInputUnit(CoordFrame::PeriodicCell);
  toLatticeUnits(pin, pos_out);
  fold_into_box(pos_out);
}


}
