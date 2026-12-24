

#ifndef SIMLIB_GENERALIZED_CORRELATIONFACTORBUILDER_H
#define SIMLIB_GENERALIZED_CORRELATIONFACTORBUILDER_H

#include "MCWaveFunctions/PsiPartBuilder.h"

namespace simlib
{
class OrbitalRestrictionBase;

class CorrelationFactorBuilder : public PsiPartBuilder
{
public:
  CorrelationFactorBuilder(MpiContext& comm, ParticleSystem& p, const ParticleSetDict& walker_particle_sets);

  std::unique_ptr<PsiPart> assembleComponent(xmlNodePtr cur) override;

private:
  const ParticleSetDict& particlePool;
  int CorrelationKind;
  std::string labelOpt;
  std::string bodyOrderOpt;
  std::string functionalFormOpt;
  std::string spinResolvedOpt;
  std::string partnerSetOpt;
  void restoreDefaults();
  std::unique_ptr<PsiPart> buildElecIon(xmlNodePtr cur);
  std::unique_ptr<PsiPart> buildPairTerm(xmlNodePtr cur);
  std::unique_ptr<PsiPart> build_threeBody(xmlNodePtr cur);
  std::unique_ptr<PsiPart> buildReciprocal(xmlNodePtr cur);
};

}
#endif
