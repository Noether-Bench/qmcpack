

#ifndef SIMLIB_PSIFACTORY_H
#define SIMLIB_PSIFACTORY_H

#include "MCWaveFunctions/TrialWF.h"
#include "MCWaveFunctions/PsiPartBuilder.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilderFactory.h"
#include "Transport/MpiContextHolder.h"
#include "MiscTools/ComputeConfig.h"
namespace simlib
{
class PsiFactory : public MpiContextHolder
{
public:
  using ParticleSetDict = std::map<std::string, const std::unique_ptr<ParticleSystem>>;

  PsiFactory(ParticleSystem& qp, const ParticleSetDict& particle_set, MpiContext& c);

  ~PsiFactory();

  std::unique_ptr<TrialWF> buildTrialWF(xmlNodePtr cur,
                                              const ComputeConfig& runtime_settings,
                                              const std::string psi_label = "");

private:
  bool attachDetPart(TrialWF& psi, OrbitalSetBuilderFactory& orbital_factory, xmlNodePtr cur);

  ParticleSystem& targetParticle;
  const ParticleSetDict& particlePool;
  const std::string impl_type_name_;
};

}
#endif
