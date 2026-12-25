
#ifndef SIMLIB_FUNCTOR_JASTROW_BUILDER_H
#define SIMLIB_FUNCTOR_JASTROW_BUILDER_H

#include "MCWaveFunctions/PsiPartBuilder.h"

#include "MiscTools/IterHelpers.h"
#include "MiscTools/TraceScopeLog.h"
#include "CoreData/AttributeCollection.h"
#include "CoreData/XmlParamTable.h"

#include <string>


namespace simlib
{


class FunctorJastrowBuilder : public PsiPartBuilder
{
public:
  FunctorJastrowBuilder(MpiContext& comm, ParticleSystem& target, ParticleSystem& emitter);
  FunctorJastrowBuilder(MpiContext& comm, ParticleSystem& target);

  std::unique_ptr<PsiPart> assembleComponent(xmlNodePtr cur) override;

private:
  std::string NameSetting;
  std::string TypeSetting;
  std::string DefaultComponentName;
  std::string SpinSetting;
  ParticleSystem* SourceParticle;

  template<class FunctorKind, bool SPINDEP = false>
  std::unique_ptr<PsiPart> createOneBodyJastrow(xmlNodePtr cur);

  template<class FunctorKind>
  std::unique_ptr<PsiPart> createPairJastrow(xmlNodePtr cur, bool offload_enabled = false);

  template<class FunctorKind>
  void initPairFunctor(FunctorKind& radial_fn, double fac);

  template<class FunctorKind>
  void computePairKspace(const std::vector<FunctorKind*>& radial_function_ptrs);

  void rejectOpenBoundary();
  void rejectPeriodicBoundary();
};

}

#endif
