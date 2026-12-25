

#ifndef SIMLIB_USPLINE_SPINORSET_BUILDER_H
#define SIMLIB_USPLINE_SPINORSET_BUILDER_H

#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilder.h"
#include "SplineSetFactory/UsplineSetBuilder.h"
class MpiContext;

namespace simlib
{

class UsplineSpinorSetBuilder : public UsplineSetBuilder
{
  using ParticleSetDict = std::map<std::string, const std::unique_ptr<ParticleSystem>>;

public:
  UsplineSpinorSetBuilder(ParticleSystem& p, const ParticleSetDict& walker_particle_sets, MpiContext& comm, xmlNodePtr cur)
      : UsplineSetBuilder(p, walker_particle_sets, comm, cur) {};

  ~UsplineSpinorSetBuilder() override {};

  std::unique_ptr<ORBITALSet> createOrbitalSetFromXML(xmlNodePtr cur) override;
};

}


#endif
