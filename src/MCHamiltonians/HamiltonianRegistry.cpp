

#include "HamiltonianRegistry.h"
#include "HamiltonianBuilder.h"
#include "MCWaveFunctions/PsiPool.h"
#include "SpatialSets/ParticleSystemPool.h"
#include "CoreData/AttributeCollection.h"
#include "Threading/OmpSupport.h"
#include "MiscTools/TraceScopeLog.h"
#include "Transport/UniformAbortError.h"

namespace simlib
{
HamiltonianRegistry::HamiltonianRegistry(ParticleSystemPool& particle_set_pool,
                                 PsiPool& trial_wf_pool,
                                 MpiContext& c,
                                 const char* attribute_name)
    : MpiContextHolder(c), particle_pool_(particle_set_pool), wavefunction_catalog_(trial_wf_pool)
{}

HamiltonianRegistry::~HamiltonianRegistry() = default;

bool HamiltonianRegistry::put(xmlNodePtr cur)
{
  ScopeTracer PRE("HamiltonianRegistry", "put");
  std::string id("h0"), target("e"), psi_label;
  CoreAttributeSet xml_attributes;
  xml_attributes.add(id, "id");
  xml_attributes.add(id, "name");
  xml_attributes.add(target, "target");
  xml_attributes.add(psi_label, "psi_setup");
  xml_attributes.put(cur);
  ParticleSystem* qp = particle_pool_.findParticleSet(target);
  if (qp == 0)
  {
    PRE.error("No target particle " + target + " exists.");
    return false;
  }

  if (mySystems.find(id) != mySystems.end())
    throw UniformAbortError(
        "Hamiltonian object named \"" + id +
        "\" already exists in the pool! Please set a different name using \"name\" attribute of \"walker_hamiltonian\" node.");

  HamiltonianBuilder ham_builder(id, *qp, particle_pool_.getSystemMap(), wavefunction_catalog_.lookupTrialState(psi_label), mpiContext);
  ham_builder.put(cur);
  add(id, ham_builder.takeHamiltonian());
  return true;
}

bool HamiltonianRegistry::get(std::ostream& os) const
{
  for (auto& [name, ham] : mySystems)
  {
    os << "  Hamiltonian " << name << std::endl;
    ham->get(os);
  }
  os << std::endl;
  return true;
}

NullableRef<MCHamiltonian> HamiltonianRegistry::pickHamiltonian(const std::string& entry_name)
{
  if (empty())
    throw UniformAbortError(
        "The Hamiltonian pool is empty. Need at least one Hamiltonian node in the xml input!");

  if (entry_name.empty())
    return getSoleObject();
  else
    return findByName(entry_name);
}


}
