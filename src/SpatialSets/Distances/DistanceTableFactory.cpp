#include "SpatialSets/Distances/DistanceTableFactory.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/Distances/SoaSelfDistances.h"
#include "SpatialSets/Distances/SoaCrossDistances.h"

namespace simlib
{
std::unique_ptr<SeparationTableAA> buildSelfDistanceTableAA(const ParticleSystem& s, std::ostream& table_info_stream)
{
  using WorkFloatType = CORE_PRECISION;
  enum
  {
    DIM = CORE_DIM
  };
  const int sc = s.cellLattice().periodicity_kind;
  std::unique_ptr<SeparationTableAA> dt;
  std::ostringstream o;
  o << "  Distance table for similar particles (A-A):" << std::endl;
  o << "    emitter/target: " << s.displayName() << std::endl;
  o << "    Using structure-of-arrays (SoA) data layout" << std::endl;

  if (sc == SUPERCELL_PERIODIC)
  {
    if (!(s.cellLattice().is_diagonal)) {
      if (s.cellLattice().equal_volume_radius > s.cellLattice().image_safe_radius)
      {
        o << "    Distance computations use general periodic cell in 3D with corner image checks." << std::endl;
        dt = std::make_unique<SoaSelfDistances<WorkFloatType, DIM, BULK_CORNER + LAYOUT_OFFSET>>(s);
      }
      else
      {
        o << "    Distance computations use general periodic cell in 3D without corner image checks." << std::endl;
        dt = std::make_unique<SoaSelfDistances<WorkFloatType, DIM, BULK_NOCORNER + LAYOUT_OFFSET>>(s);
      }
    } else {
      o << "    Distance computations use orthorhombic periodic cell in 3D." << std::endl;
      dt = std::make_unique<SoaSelfDistances<WorkFloatType, DIM, BULK_ORTHO + LAYOUT_OFFSET>>(s);
    }
  }
  else if (sc == CELL_SLAB)
  {
    if (s.cellLattice().is_diagonal)
    {
      o << "    Distance computations use orthorhombic code for periodic cell in 2D." << std::endl;
      dt = std::make_unique<SoaSelfDistances<WorkFloatType, DIM, SLAB_ORTHO + LAYOUT_OFFSET>>(s);
    }
    else if (!(s.cellLattice().equal_volume_radius > s.cellLattice().image_safe_radius))
    {
      o << "    Distance computations use general periodic cell in 2D without corner image checks." << std::endl;
      dt = std::make_unique<SoaSelfDistances<WorkFloatType, DIM, SLAB_NOCORNER + LAYOUT_OFFSET>>(s);
    }
    else
    {
      o << "    Distance computations use general periodic cell in 2D with corner image checks." << std::endl;
      dt = std::make_unique<SoaSelfDistances<WorkFloatType, DIM, SLAB_CORNER + LAYOUT_OFFSET>>(s);
    }
  }
  else if (sc == CELL_WIRE)
  {
    o << "    Distance computations use periodic cell in one dimension." << std::endl;
    dt = std::make_unique<SoaSelfDistances<WorkFloatType, DIM, CELL_WIRE + LAYOUT_OFFSET>>(s);
  }
  else
  {
    o << "    Distance computations use open boundary conditions in 3D." << std::endl;
    dt = std::make_unique<SoaSelfDistances<WorkFloatType, DIM, CELL_NONPERIODIC + LAYOUT_OFFSET>>(s);
  }

  table_info_stream << o.str() << std::endl;
  return dt;
}

}

namespace simlib
{
std::unique_ptr<SeparationTableAB> buildCrossDistanceTableAB(const ParticleSystem& s,
                                                       const std::string& target_set_name,
                                                       std::ostream& table_info_stream)
{
  using WorkFloatType = ParticleSystem::WorkFloatType;
  enum
  {
    DIM = CORE_DIM
  };
  const int sc = s.cellLattice().periodicity_kind;
  std::unique_ptr<SeparationTableAB> dt;
  std::ostringstream o;
  o << "  Distance table for dissimilar particles (A-B):" << std::endl;
  o << "    emitter: " << s.displayName() << "  target: " << target_set_name << std::endl;
  o << "    Using structure-of-arrays (SoA) data layout" << std::endl;

  if (sc == SUPERCELL_PERIODIC)
  {
    if (!(s.cellLattice().is_diagonal)) {
      if (s.cellLattice().equal_volume_radius > s.cellLattice().image_safe_radius)
      {
        o << "    Distance computations use general periodic cell in 3D with corner image checks." << std::endl;
        dt = std::make_unique<SoaCrossDistances<WorkFloatType, DIM, BULK_CORNER + LAYOUT_OFFSET>>(s, target_set_name);
      }
      else
      {
        o << "    Distance computations use general periodic cell in 3D without corner image checks." << std::endl;
        dt = std::make_unique<SoaCrossDistances<WorkFloatType, DIM, BULK_NOCORNER + LAYOUT_OFFSET>>(s, target_set_name);
      }
    } else {
      o << "    Distance computations use orthorhombic periodic cell in 3D." << std::endl;
      dt = std::make_unique<SoaCrossDistances<WorkFloatType, DIM, BULK_ORTHO + LAYOUT_OFFSET>>(s, target_set_name);
    }
  }
  else if (sc == CELL_SLAB)
  {
    if (!(s.cellLattice().is_diagonal)) {
      if (s.cellLattice().equal_volume_radius > s.cellLattice().image_safe_radius)
      {
        o << "    Distance computations use general periodic cell in 2D with corner image checks." << std::endl;
        dt = std::make_unique<SoaCrossDistances<WorkFloatType, DIM, SLAB_CORNER + LAYOUT_OFFSET>>(s, target_set_name);
      }
      else
      {
        o << "    Distance computations use general periodic cell in 2D without corner image checks." << std::endl;
        dt = std::make_unique<SoaCrossDistances<WorkFloatType, DIM, SLAB_NOCORNER + LAYOUT_OFFSET>>(s, target_set_name);
      }
    } else {
      o << "    Distance computations use orthorhombic code for periodic cell in 2D." << std::endl;
      dt = std::make_unique<SoaCrossDistances<WorkFloatType, DIM, SLAB_ORTHO + LAYOUT_OFFSET>>(s, target_set_name);
    }
  }
  else if (sc == CELL_WIRE)
  {
    o << "    Distance computations use periodic cell in one dimension." << std::endl;
    dt = std::make_unique<SoaCrossDistances<WorkFloatType, DIM, CELL_WIRE + LAYOUT_OFFSET>>(s, target_set_name);
  }
  else
  {
    o << "    Distance computations use open boundary conditions in 3D." << std::endl;
    dt = std::make_unique<SoaCrossDistances<WorkFloatType, DIM, CELL_NONPERIODIC + LAYOUT_OFFSET>>(s, target_set_name);
  }

  table_info_stream << o.str() << std::endl;
  return dt;
}


}

