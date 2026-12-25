

#include <sstream>
#include "PsiPool.h"
#include "Transport/UniformAbortError.h"
#include "SpatialSets/ParticleSystemPool.h"
#include "CoreData/AttributeCollection.h"
#include "ContainerFormat.hpp"

namespace simlib
{
template class NamedObjectStore<TrialWF>;

PsiPool::PsiPool(const ComputeConfig& runtime_settings, ParticleSystemPool& particle_set_pool, MpiContext& c)
    : MpiContextHolder(c), runtime_settings_(runtime_settings), particle_pool_(particle_set_pool)
{}

PsiPool::~PsiPool() = default;

bool PsiPool::put(xmlNodePtr cur)
{
  std::string target("e"), psi_label("old_phase");
  CoreAttributeSet xml_attrs;
  xml_attrs.add(target, "target");
  xml_attrs.add(target, "ref");
  xml_attrs.add(psi_label, "id");
  xml_attrs.add(psi_label, "name");
  xml_attrs.put(cur);

  ParticleSystem* qp = particle_pool_.findParticleSet(target);

  if (qp == nullptr)
    throw UniformAbortError("target particle set named '" + target + "' not found");

  if (psi_label.empty())
    throw UniformAbortError(
        "A wavefunction node cannot be named with an empty string. Please check the name attribute.");

  if (contains(psi_label))
    throw UniformAbortError("\"" + psi_label +
                                  "\" already exists in the wavefunction pool. Please rename this wavefunction node.");

  PsiFactory psiMaker(*qp, particle_pool_.getSystemMap(), mpiContext);
  auto psi = psiMaker.buildTrialWF(cur, runtime_settings_, psi_label);
  add(psi->displayName(), std::move(psi));
  run_log() << "  NewlyOccupied \"" << psi_label << "\" to the wavefunction pool" << std::endl;
  return true;
}

NullableRef<TrialWF> PsiPool::lookupTrialState(const std::string& entry_name)
{
  if (empty())
    throw UniformAbortError(
        "The wavefunction pool is empty. Need at least one wavefunction node in the xml input!");

  if (entry_name.empty())
    return getSoleObject();
  else
    return findByName(entry_name);
}

xmlNodePtr PsiPool::getPsiNode(const std::string& id)
{
  auto psi_maybe = lookupTrialState(id);
  if (!psi_maybe)
  {
    std::ostringstream msg;
    msg << "Wavefunction pool contains " << mySystems << "." << std::endl
        << "Cannot find wavefunction named \"" + id + "\"!";
    throw UniformAbortError(msg.str());
  }

  TrialWF& wf = *psi_maybe;
  return wf.getStoredXml();
}
}
