

#ifndef SIMLIB_PARTICLESYSTEMPOOL_H
#define SIMLIB_PARTICLESYSTEMPOOL_H

#include "CoreData/CoreElementBase.h"
#include "SpatialSets/Walkers/WalkerPopulation.h"
#include "Transport/MpiContextHolder.h"
#include "CellGeometry.h"

namespace simlib
{
class ParticleSystemPool : public MpiContextHolder
{
public:
  using SystemMap = std::map<std::string, const std::unique_ptr<ParticleSystem>>;

  ParticleSystemPool(MpiContext& c, const char* attribute_name = "species_set");
  ~ParticleSystemPool();

  ParticleSystemPool(const ParticleSystemPool&)            = delete;
  ParticleSystemPool& operator=(const ParticleSystemPool&) = delete;
  ParticleSystemPool(ParticleSystemPool&& particle_set) noexcept;
  ParticleSystemPool& operator=(ParticleSystemPool&&) = delete;

  bool put(xmlNodePtr cur);
  bool get(std::ostream& os) const;
  void reset();

  void output_particle_system_info(XmlDocument& doc, xmlNodePtr root);

  inline bool empty() const { return mySystems.empty(); }

  bool readSupercellXML(xmlNodePtr cur);

  void createSupercellFromLattice(const PeriodicCell& sim_cell);

  void addParticleSystem(std::unique_ptr<ParticleSystem>&& p);

  ParticleSystem* findParticleSet(const std::string& entry_name);

  WalkerPopulation* getWalkerConfig(const std::string& entry_name);

  inline const SystemMap& getSystemMap() const { return mySystems; }

  const auto& getSystemCell() const { return *supercell_; }

  void apply_randomization();

private:
  std::unique_ptr<CellGeometry> supercell_;
  SystemMap mySystems;
  std::vector<xmlNodePtr> pending_init_nodes;
};
}
#endif
