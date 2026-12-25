

#ifndef SIMLIB_RECIPCORRELATOR_BUILDER_H
#define SIMLIB_RECIPCORRELATOR_BUILDER_H
#include "MCWaveFunctions/PsiPartBuilder.h"
#include "MCWaveFunctions/Correlator/recipCorrelator.h"

namespace simlib
{
class ParticleSystem;

class recipCorrelatorBuilder : public PsiPartBuilder
{
public:
  const ParticleSystem& sourceParticle;
  std::map<std::string, recipCorrelator::SymmetryMode> SymmetryLookup;
  recipCorrelatorBuilder(MpiContext& comm, ParticleSystem& target, const ParticleSystem& emitter)
      : PsiPartBuilder(comm, target), sourceParticle(emitter)
  {
    SymmetryLookup["lattice_sym"]   = recipCorrelator::LATTICE_SYMMETRY;
    SymmetryLookup["isotropic"] = recipCorrelator::SPHERICAL_SYMM;
    SymmetryLookup["none"]      = recipCorrelator::UNSYMMETRIZED;
  }

  std::unique_ptr<PsiPart> assembleComponent(xmlNodePtr cur) override;
  void writeCorrelatorTables(recipCorrelator* recip_correlator);
};

}
#endif
