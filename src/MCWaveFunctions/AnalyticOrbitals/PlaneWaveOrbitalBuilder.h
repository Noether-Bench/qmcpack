#ifndef SIMLIB_PLANE_WAVE_ORBITAL_BUILDER_H
#define SIMLIB_PLANE_WAVE_ORBITAL_BUILDER_H

#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilder.h"

namespace simlib
{
class PlaneWaveOrbitalBuilder : public OrbitalSetBuilder
{
public:
  PlaneWaveOrbitalBuilder(ParticleSystem& els, MpiContext& comm, xmlNodePtr cur);
  ~PlaneWaveOrbitalBuilder() {}

  std::unique_ptr<ORBITALSet> createOrbitalSetFromXML(xmlNodePtr cur) override;

private:
  ParticleSystem& targetParticle;
  bool contains_index(const int j, const std::vector<int> l);
};
}
#endif
