

#ifndef SIMLIB_PSIPOOL_H
#define SIMLIB_PSIPOOL_H

#include "CoreData/CoreElementBase.h"
#include "Transport/MpiContextHolder.h"
#include "MCWaveFunctions/PsiFactory.h"
#include "MiscTools/ComputeConfig.h"
#include "MiscTools/NamedObjectStore.h"
#include <map>
#include <string>

namespace simlib
{
class ParticleSystemPool;
class ParticleSystem;

extern template class NamedObjectStore<TrialWF>;

class PsiPool : public MpiContextHolder, public NamedObjectStore<TrialWF>
{
public:
  using SystemMap = typename NamedObjectStore<TrialWF>::NamedObjectMap;

  PsiPool(const ComputeConfig& runtime_settings, ParticleSystemPool& particle_set_pool, MpiContext& c);
  PsiPool(const PsiPool&)            = delete;
  PsiPool& operator=(const PsiPool&) = delete;
  PsiPool(PsiPool&&)                 = default;
  PsiPool& operator=(PsiPool&&)      = delete;

  ~PsiPool();

  bool put(xmlNodePtr cur);

  NullableRef<TrialWF> lookupTrialState(const std::string& entry_name = "");

  xmlNodePtr getPsiNode(const std::string& id);

  inline const SystemMap& getSystemMap() const { return mySystems; }

private:
  const ComputeConfig& runtime_settings_;

  ParticleSystemPool& particle_pool_;
};
}
#endif
