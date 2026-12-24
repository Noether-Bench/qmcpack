

#ifndef SIMLIB_HAMILTONIAN_REGISTRY_H
#define SIMLIB_HAMILTONIAN_REGISTRY_H

#include "MCHamiltonian.h"
#include "CoreData/CoreElementBase.h"
#include "Transport/MpiContextHolder.h"
#include "MiscTools/NamedObjectStore.h"

struct XmlDocument;

namespace simlib
{
class ParticleSystem;
class WalkerPopulation;
class ParticleSystemPool;
class PsiPool;

class HamiltonianRegistry : public MpiContextHolder, public NamedObjectStore<MCHamiltonian>
{
public:
  HamiltonianRegistry(ParticleSystemPool& particle_set_pool,
                  PsiPool& trial_wf_pool,
                  MpiContext& c,
                  const char* attribute_name = "walker_hamiltonian");
  HamiltonianRegistry(const HamiltonianRegistry&)            = delete;
  HamiltonianRegistry& operator=(const HamiltonianRegistry&) = delete;
  HamiltonianRegistry(HamiltonianRegistry&&)                 = default;
  HamiltonianRegistry& operator=(HamiltonianRegistry&&)      = delete;
  ~HamiltonianRegistry();

  bool put(xmlNodePtr cur);
  bool get(std::ostream& os) const;

  NullableRef<MCHamiltonian> pickHamiltonian(const std::string& entry_name = "");

private:
  ParticleSystemPool& particle_pool_;

  PsiPool& wavefunction_catalog_;
};
}
#endif
