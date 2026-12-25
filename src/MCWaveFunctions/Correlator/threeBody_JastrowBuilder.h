

#ifndef SIMLIB_THREEBODY_JASTROW_BUILDER_H
#define SIMLIB_THREEBODY_JASTROW_BUILDER_H

#include "MCWaveFunctions/PsiPartBuilder.h"

namespace simlib
{
class ParticleSystem;

class threeBody_JastrowBuilder : public PsiPartBuilder
{
public:
  ParticleSystem* sourceParticle;
  threeBody_JastrowBuilder(MpiContext& comm, ParticleSystem& target, ParticleSystem& emitter);

  std::unique_ptr<PsiPart> assembleComponent(xmlNodePtr cur) override;

private:
  template<typename ThreeBodyKind>
  bool readChildren(xmlNodePtr child_iter, ThreeBodyKind& J3);
};

}
#endif
