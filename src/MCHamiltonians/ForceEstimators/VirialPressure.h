

#ifndef SIMLIB_VIRIAL_PRESSURE_H
#define SIMLIB_VIRIAL_PRESSURE_H
#include "SpatialSets/ParticleSystem.h"
#include "MCDrivers/Population/WalkerSlots.h"
#include "MCHamiltonians/HamiltonianTerm.h"


namespace simlib
{
class VirialPressure : public TermDependsOnlyOnParticleSet
{
  using WP = WalkerSlots::SlotIndex;

public:
  VirialPressure() { move_scheme_.set(PARAMETER_DEPENDENT, 1); }
  ~VirialPressure() override {}

  std::string classIdentifier() const override { return "VirialPressure"; }

  inline Result_t tally_walker_energies(ParticleSystem& P) override
  {
    const double invDimVol = 1.0 / (P.cellLattice().DIM * P.cellLattice().CellMeasure);
    stored_value_             = 2.0 * P.PropertyTable[WP::LOCAL_ENERGY_PROP] - P.PropertyTable[WP::LOCAL_POTENTIAL_PROP];
    stored_value_ *= 1.0 / (P.cellLattice().DIM * P.cellLattice().CellMeasure);
    return 0.0;
  }


  bool put(xmlNodePtr cur) override { return true; }

  bool get(std::ostream& os) const override
  {
    os << "VirialPressure";
    return true;
  }

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const final { return std::make_unique<VirialPressure>(); }
};
}
#endif
