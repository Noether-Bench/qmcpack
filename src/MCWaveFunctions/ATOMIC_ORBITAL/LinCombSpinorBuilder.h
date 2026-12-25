

#ifndef SIMLIB_SOA_LCAO_SPINOR_BUILDER_H
#define SIMLIB_SOA_LCAO_SPINOR_BUILDER_H

#include "MCWaveFunctions/ATOMIC_ORBITAL/LinearComboOrbitalBuilder.h"

namespace simlib
{
class LinCombSpinorBuilder : public LinearComboOrbitalBuilder
{
public:
  LinCombSpinorBuilder(ParticleSystem& els, ParticleSystem& ion_pset_ptr, MpiContext& comm, xmlNodePtr cur);

  std::unique_ptr<ORBITALSet> createOrbitalSetFromXML(xmlNodePtr cur) override;

private:
  bool loadOrbitalCoeffs(LinearComboOrbitalSet& up, LinearComboOrbitalSet& dn, xmlNodePtr cur);

  bool putSpinorFromHdf(LinearComboOrbitalSet& up, LinearComboOrbitalSet& dn, xmlNodePtr);
};
}
#endif
