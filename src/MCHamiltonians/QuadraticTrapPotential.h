

#ifndef SIMLIB_QUADRATIC_TRAP_POTENTIAL_H
#define SIMLIB_QUADRATIC_TRAP_POTENTIAL_H

#include "MCHamiltonians/HamiltonianTerm.h"


namespace simlib
{
struct QuadraticTrapPotential : public TermDependsOnlyOnParticleSet
{
  WorkFloatType mass_unit_set;
  WorkFloatType energy_unit_set;
  WorkFloatType length;
  PointVec trap_center;
  const ParticleSystem& Ps;


  QuadraticTrapPotential(ParticleSystem& P) : Ps(P)
  {
    setEnergyTerm(POT_ENERGY_DOMAIN);
    oneBodyParticleClass(P);
  }

  ~QuadraticTrapPotential() override {}

  std::string classIdentifier() const override { return "QuadraticTrapPotential"; }
  bool put(xmlNodePtr cur) override;
  bool get(std::ostream& os) const override;
  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& P) const final;

  Result_t tally_walker_energies(ParticleSystem& P) override;

};
}
#endif
