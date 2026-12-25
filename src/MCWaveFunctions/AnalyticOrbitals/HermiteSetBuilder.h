

#ifndef SIMLIB_HERMITE_BASIS_BUILDER_H
#define SIMLIB_HERMITE_BASIS_BUILDER_H

#include "MCWaveFunctions/AnalyticOrbitals/HermiteSet.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilder.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetInfo.h"

namespace simlib
{
struct HermiteSetBuilder : public OrbitalSetBuilder
{

  ParticleSystem& Ps;

  WorkFloatType length;
  WorkFloatType mass_unit_set;
  WorkFloatType energy_unit_set;
  PointVec trap_center;

  int determinant_state_total;
  int upper_index;
  FixedVector<int, DIM> index_strides;

  OrbitalSetInfoSimple<HermiteState> basis_table;

  HermiteSetBuilder(ParticleSystem& P, MpiContext& comm);

  ~HermiteSetBuilder() override;

  void reset();

  std::unique_ptr<ORBITALSet> createOrbitalSetFromXML(xmlNodePtr cur) override;

  std::unique_ptr<ORBITALSet> createOrbitalSet(xmlNodePtr cur, OrbitalSetInputInfo& input) override;

  void grow_basis(int index_upper_bound);
  void print_report(const std::string& pad = "");
};

}


#endif
