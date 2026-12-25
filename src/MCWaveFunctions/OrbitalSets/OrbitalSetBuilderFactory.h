

#ifndef SIMLIB_ORBITALSET_FACTORY_H
#define SIMLIB_ORBITALSET_FACTORY_H

#include "MCWaveFunctions/PsiPartBuilder.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilder.h"
#include "type_traits/template_kinds.hpp"

namespace simlib
{
class OrbitalSetBuilderFactory : public MpiContextHolder
{
public:
  using OrbitalByName  = ORBITALSet::OrbitalByName;
  using ParticleSetDict = std::map<std::string, const std::unique_ptr<ParticleSystem>>;

  OrbitalSetBuilderFactory(MpiContext& comm, ParticleSystem& els, const ParticleSetDict& walker_particle_sets);

  ~OrbitalSetBuilderFactory();

  std::unique_ptr<OrbitalSetBuilder> createOrbitalSetBuilder(xmlNodePtr top_element);

  const ORBITALSet* getOrbitalSetByName(const std::string& name) const;

  void buildOrbitalSetCollection(xmlNodePtr cur);

  bool empty() const { return orbitalsets.empty(); }

  void addOrbitalSet(std::unique_ptr<ORBITALSet>);

  OrbitalByName&& exportOrbitalSets() { return std::move(orbitalsets); }

private:
  ParticleSystem& targetParticle;

  const ParticleSetDict& particlePool;

  OrbitalByName orbitalsets;

  static std::string basis_tag;
};
}
#endif
