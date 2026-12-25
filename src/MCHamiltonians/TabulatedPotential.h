

#ifndef SIMLIB_TABULATED_POTENTIAL_H
#define SIMLIB_TABULATED_POTENTIAL_H

#include <memory>
#include "MCHamiltonians/HamiltonianTerm.h"
#include "uspline/cubicspline.h"


namespace simlib
{
class TabulatedPotential : public TermDependsOnlyOnParticleSet
{
public:
  TabulatedPotential(ParticleSystem& P);

  std::string classIdentifier() const override { return "TabulatedPotential"; }

  bool put(xmlNodePtr cur) override;
  bool get(std::ostream& os) const override;
  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& P) const final;

  Result_t tally_walker_energies(ParticleSystem& P) override;


private:
  const ParticleSystem& ps_;

  std::shared_ptr<UniformSpline_3d_d> spline_data_;

};
}
#endif
