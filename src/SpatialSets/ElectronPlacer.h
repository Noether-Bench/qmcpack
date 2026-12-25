

#ifndef SIMLIB_ELECTRON_PLACER_H
#define SIMLIB_ELECTRON_PLACER_H

#include "CoreData/CoreElementBase.h"
#include <map>

namespace simlib
{
class ParticleSystem;
class ParticleSystemPool;

class ElectronPlacer : public CoreElementBase
{
public:
  ElectronPlacer(ParticleSystemPool& particle_set, const char* attribute_name = "mosystem");

  bool get(std::ostream& os) const override;
  bool put(std::istream& is) override;
  bool put(xmlNodePtr cur) override;
  void reset() override;

  void initSingleIon(const ParticleSystem& ion_set, ParticleSystem& els);
  void initMultiIon(ParticleSystem* ion_pset_ptr, ParticleSystem* els);
  void initInSubCell(ParticleSystem* ion_pset_ptr, ParticleSystem* els);

private:
  ParticleSystemPool& particlePool;
};
}
#endif
