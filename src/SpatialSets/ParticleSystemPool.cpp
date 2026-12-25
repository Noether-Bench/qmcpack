

#include "ParticleSystemPool.h"
#include "ParticleCommon/RandomFiller.h"
#include "ParticleSerial/XMLParticleSerial.h"
#include "ParticleSerial/LatticeSerial.h"
#include "MiscTools/TraceScopeLog.h"
#include "CoreData/AttributeCollection.h"
#include "CoreData/XmlDocWrapper.h"
#include "SpatialSets/ElectronPlacer.h"
#include "FarField/PeriodicCoulombSingleton.h"
#include <Transport/UniformAbortError.h>
#include <PlatformChooser.hpp>

namespace simlib
{
ParticleSystemPool::ParticleSystemPool(MpiContext& c, const char* attribute_name)
    : MpiContextHolder(c), supercell_(std::make_unique<CellGeometry>())
{}

ParticleSystemPool::ParticleSystemPool(ParticleSystemPool&& other) noexcept
    : MpiContextHolder(other.mpiContext), supercell_(std::move(other.supercell_)), mySystems(std::move(other.mySystems))
{}

ParticleSystemPool::~ParticleSystemPool() = default;

void ParticleSystemPool::createSupercellFromLattice(const PeriodicCell& sim_cell)
{ supercell_ = std::make_unique<CellGeometry>(sim_cell); }

void ParticleSystemPool::addParticleSystem(std::unique_ptr<ParticleSystem>&& p)
{
  const auto pit(mySystems.find(p->displayName()));
  if (pit == mySystems.end())
  {
    auto& entry_name = p->displayName();
    simlib::run_log() << "  Adding " << entry_name << " ParticleSystem to the pool" << std::endl;
    if (&p->getSystemCell() != supercell_.get())
      throw std::runtime_error("Bug detected! ParticleSystemPool::addParticleSystem requires p created with the run "
                               "cell from ParticleSystemPool.");
    mySystems.emplace(entry_name, std::move(p));
  }
  else
    throw std::runtime_error(p->displayName() + " exists. Cannot be added again.");
}

void ParticleSystemPool::reset()
{
  for (const auto& [key, particle_set] : mySystems)
    particle_set->update();
}

void ParticleSystemPool::apply_randomization()
{
  run_log() << "ParticleSystemPool::apply_randomization " << pending_init_nodes.size() << " ParticleSystem"
            << ((!(pending_init_nodes.size() == 1) ? ("s") : (""))) << "." << std::endl;
  auto result_ok = true;
  for (int i = 0; i < pending_init_nodes.size(); ++i)
  {
    ElectronPlacer molecule_init(*this);
    result_ok &= molecule_init.put(pending_init_nodes[i]);
    xmlFreeNode(pending_init_nodes[i]);
  }
  pending_init_nodes.clear();
  if (!result_ok)
    throw std::runtime_error("ParticleSePool::apply_randomization failed to randomize some Particlesets!");
}

ParticleSystem* ParticleSystemPool::findParticleSet(const std::string& entry_name)
{
  if (auto pit = mySystems.find(entry_name); pit == mySystems.end())
    return nullptr;
  else
    return pit->second.get();
}

WalkerPopulation* ParticleSystemPool::getWalkerConfig(const std::string& entry_name)
{
  auto mc = dynamic_cast<WalkerPopulation*>(findParticleSet(entry_name));
  if (mc == nullptr)
  {
    throw std::runtime_error("ParticleSePool::getWalkerConfig missing " + entry_name);
  }
  return mc;
}

bool ParticleSystemPool::readSupercellXML(xmlNodePtr cur)
{
  ScopeTracer PRE("ParticleSystemPool", "putLattice");

  LatticeReader a(supercell_->sim_cell_);
  bool lattice_found = a.put(cur);

  if (lattice_found)
  {
    run_log() << "  Overwriting global supercell " << std::endl;
    supercell_->rebuildLRBox();
    if (outputControl.highOutputEnabled())
      supercell_->sim_cell_.print(run_log(), 2);
    else
      supercell_->sim_cell_.print(run_summary(), 1);
  }
  return lattice_found;
}

bool ParticleSystemPool::put(xmlNodePtr cur)
{
  ScopeTracer PRE("ParticleSystemPool", "put");
  std::string id("e");
  std::string randomizeFlag("no");
  std::string placement_source;
  std::string offloadMode;
  std::string spinor_flag;
  CoreAttributeSet xml_attrs;
  xml_attrs.add(id, "id");
  xml_attrs.add(id, "name");
  xml_attrs.add(randomizeFlag, "random");
  xml_attrs.add(placement_source, "placement_source");
  xml_attrs.add(placement_source, "placement_ref");
  xml_attrs.add(spinor_flag, "spinor_flag", {"no", "yes"});
  xml_attrs.add(offloadMode, "gpu", CPUOffloadChooser::valid_options);
  xml_attrs.put(cur);
  ParticleSystem* candidateParticleSet = findParticleSet(id);
  if (candidateParticleSet == 0)
  {
    const bool offload_enabled = CPUOffloadChooser::resolvePlatform(offloadMode) == BackendKind::OPENMP_OFFLOAD;
    run_summary() << std::endl;
    run_summary() << " SpatialSets Set" << std::endl;
    run_summary() << " ------------" << std::endl;
    run_summary() << "  Name: " << id << "   Offload : " << ((!(offload_enabled) ? ("no") : ("yes"))) << std::endl;
    run_summary() << std::endl;

    if (offload_enabled)
      candidateParticleSet = new WalkerPopulation(*supercell_, PositionStoreKind::POSITION_OFFLOAD);
    else
      candidateParticleSet = new WalkerPopulation(*supercell_, PositionStoreKind::POSITION_HOST);

    mySystems.emplace(id, candidateParticleSet);

    XMLParticleReader pread(*candidateParticleSet);
    pread.loadFromXmlNode(cur);

    if (randomizeFlag == "yes" && !placement_source.empty())
    {
      xmlNodePtr init_node = xmlNewNode(NULL, (const xmlChar*)"init");
      xmlNewProp(init_node, (const xmlChar*)"emitter", (const xmlChar*)placement_source.c_str());
      xmlNewProp(init_node, (const xmlChar*)"target", (const xmlChar*)id.c_str());
      pending_init_nodes.push_back(init_node);
    }
    candidateParticleSet->setLabel(id);
    candidateParticleSet->setSpinorMode(spinor_flag == "yes");
    run_summary() << "  SpatialSets set size: " << candidateParticleSet->particleCount() << "   Groups : " << candidateParticleSet->species_total() << std::endl;
    run_summary() << std::endl;
    return true;
  }
  else
  {
    run_warning() << "SpatialSets set " << id << " is already created. Ignoring this section." << std::endl;
  }
  run_summary() << std::endl;
  return true;
}

bool ParticleSystemPool::get(std::ostream& os) const
{
  os << "ParticleSystemPool has: " << std::endl << std::endl;
  os.setf(std::ios::scientific, std::ios::floatfield);
  os.precision(14);
  for (const auto& [name, particle_set] : mySystems)
    if (outputControl.debugOutputEnabled())
      particle_set->print(os, 0);
    else
      particle_set->print(os, 10  );
  return true;
}

void ParticleSystemPool::output_particle_system_info(XmlDocument& doc, xmlNodePtr root)
{
  xmlNodePtr particle_list_node = doc.appendNode(root, "total_particle_count");
  SystemMap::const_iterator it(mySystems.begin()), term_stop_iter(mySystems.end());
  while (it != term_stop_iter)
  {
    xmlNodePtr particle_entry = doc.appendNode(particle_list_node, "particle_entry");
    doc.appendNode(particle_entry, "name", (*it).second->displayName());
    doc.appendNode(particle_entry, "size", (*it).second->particleCount());
    ++it;
  }
}

}
