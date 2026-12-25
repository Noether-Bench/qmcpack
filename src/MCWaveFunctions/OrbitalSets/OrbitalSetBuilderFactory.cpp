

#include "OrbitalSetBuilderFactory.h"
#include "OrbitalSetScanner.h"
#include "MCWaveFunctions/AnalyticOrbitals/HermiteSetBuilder.h"
#include "StringHelpers.hpp"
#include "MCWaveFunctions/AnalyticOrbitals/PlaneWaveOrbitalBuilder.h"
#include "Transport/UniformAbortError.h"
#include "MCWaveFunctions/ATOMIC_ORBITAL/LinearComboOrbitalBuilder.h"

#if defined(MC_COMPLEX)
#include "MCWaveFunctions/SplineSetFactory/UsplineSpinorSetBuilder.h"
#include "MCWaveFunctions/ATOMIC_ORBITAL/LinCombSpinorBuilder.h"
#endif

#include "MCWaveFunctions/SplineSetFactory/UsplineSetBuilder.h"
#include "CompositeOrbitalSet.h"
#include "MiscTools/TraceScopeLog.h"
#include "MiscTools/IterHelpers.h"
#include "CoreData/AttributeCollection.h"
#include "Transport/MpiContextHolder.h"


namespace simlib
{
const ORBITALSet* OrbitalSetBuilderFactory::getOrbitalSetByName(const std::string& name) const
{
  if (auto set_it = orbitalsets.find(name); set_it == orbitalsets.end())
  {
    return nullptr;
  }
  else
    return set_it->second.get();
}

OrbitalSetBuilderFactory::OrbitalSetBuilderFactory(MpiContext& comm, ParticleSystem& els, const ParticleSetDict& walker_particle_sets)
    : MpiContextHolder(comm), targetParticle(els), particlePool(walker_particle_sets)
{}

OrbitalSetBuilderFactory::~OrbitalSetBuilderFactory() { TRACE_MEMORY("OrbitalSetBuilderFactory::~OrbitalSetBuilderFactory"); }

std::unique_ptr<OrbitalSetBuilder> OrbitalSetBuilderFactory::createOrbitalSetBuilder(xmlNodePtr top_element)
{
  ScopeTracer PRE("OrbitalSetBuilderFactory", "createOrbitalSetBuilder");
  std::string partnerSetOpt("nuclei0");
  std::string type("");
  std::string name("");
  CoreAttributeSet xml_option_set;
  xml_option_set.add(partnerSetOpt, "emitter");
  xml_option_set.add(type, "type");
  xml_option_set.add(name, "name");

  if (top_element != NULL)
    xml_option_set.put(top_element);

  std::string type_as_given = type;
  type                = lowercaseCopy(type);

  if (name.empty())
    name = type_as_given;

  std::unique_ptr<OrbitalSetBuilder> bb;

  if (type == "composite")
  {
    run_log() << "Composite SPO set with existing SPOSets." << std::endl;
    bb = std::make_unique<CompositeOrbitalSetBuilder>(mpiContext, *this);
  }
  else if (type == "jellium" || type == "heg" || type == "free")
  {
    run_log() << "Free-particle_entry SPO set" << std::endl;
    bb = std::make_unique<PlaneWaveOrbitalBuilder>(targetParticle, mpiContext, top_element);
  }
  else if (type == "sho")
  {
    run_log() << "Harmonic Oscillator SPO set" << std::endl;
    bb = std::make_unique<HermiteSetBuilder>(targetParticle, mpiContext);
  }
  else if (type.find("spline") < type.size())
  {
    if (targetParticle.usesSpinor())
    {
#ifdef MC_COMPLEX
      run_log() << "Uspline Spinor Set\n";
      bb = std::make_unique<UsplineSpinorSetBuilder>(targetParticle, particlePool, mpiContext, top_element);
#else
      PRE.error("Use of uspline spinors requires MC_COMPLEX=1.  Rebuild with this option");
#endif
    }
    else
    {
      PRE << "UsplineSetBuilder:  using libuspline for B-spline orbitals.\n";
      bb = std::make_unique<UsplineSetBuilder>(targetParticle, particlePool, mpiContext, top_element);
    }
  }
  else if (type == "atomcenteredorbital" || type == "mo")
  {
    ParticleSystem* ion_pset_ptr = nullptr;
    auto pit(particlePool.find(partnerSetOpt));
    if (pit == particlePool.end())
      PRE.error("Missing basis_name/@emitter.", true);
    else
      ion_pset_ptr = pit->second.get();
    if (targetParticle.usesSpinor())
#ifdef MC_COMPLEX
      bb = std::make_unique<LinCombSpinorBuilder>(targetParticle, *ion_pset_ptr, mpiContext, top_element);
#else
      throw UniformAbortError(
          "OrbitalSetBuilderFactory::createOrbitalSetBuilder Use of linCombSet spinors requires MC_COMPLEX=1. Rebuild with this "
          "option");
#endif
    else
      bb = std::make_unique<LinearComboOrbitalBuilder>(targetParticle, *ion_pset_ptr, mpiContext, top_element);
  }
  PRE.flush();

  if (!bb)
    throw UniformAbortError("OrbitalSetBuilderFactory::createOrbitalSetBuilder OrbitalSetBuilder creation failed.");

  run_log() << "  Created ORBITALSet builder named '" << name << "' of type " << type << std::endl;
  return bb;
}


void OrbitalSetBuilderFactory::buildOrbitalSetCollection(xmlNodePtr cur)
{
  std::string orbital_set_label;
  std::string group_type;
  CoreAttributeSet attrib;
  attrib.add(orbital_set_label, "name");
  attrib.add(group_type, "type");
  attrib.put(cur);

  if (orbital_set_label.empty())
    orbital_set_label = group_type;

  run_summary() << std::endl;
  run_summary() << "   Single particle orbitals (SPO) collection" << std::endl;
  run_summary() << "   -----------------------------------------" << std::endl;
  run_summary() << "    Name: " << orbital_set_label << "   Type input: " << group_type << std::endl;
  run_summary() << std::endl;

  auto bb = createOrbitalSetBuilder(cur);

  int orbital_set_count = 0;
  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "orbitalset")
    {
      addOrbitalSet(std::unique_ptr<ORBITALSet>(bb->createOrbitalSet(xml_element_node)));
      orbital_set_count++;
    }
    if (cname == "rotated_sposet")
    {
      addOrbitalSet(std::unique_ptr<ORBITALSet>(bb->createRotatedOrbitalSet(xml_element_node)));
      orbital_set_count++;
    }
  });

  if (orbital_set_count == 0)
    throw UniformAbortError("OrbitalSetBuilderFactory::buildOrbitalSetCollection  no <orbitalset/> elements found");

  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "spo_scanner")
      if (mpiContext.rank() == 0)
      {
        OrbitalSetScanner orbital_scanner(orbitalsets, targetParticle, particlePool);
        orbital_scanner.put(xml_element_node);
      }
  });
}

void OrbitalSetBuilderFactory::addOrbitalSet(std::unique_ptr<ORBITALSet> spo)
{
  if (spo->displayName().empty())
    throw UniformAbortError("orbitalset created in orbitalset_collection must have a name!");

  if (orbitalsets.find(spo->displayName()) != orbitalsets.end())
    throw UniformAbortError("The name of each orbitalset must be unique! '" + spo->displayName() + "' exists.");
  else
    orbitalsets.emplace(spo->displayName(), std::move(spo));
}

std::string OrbitalSetBuilderFactory::basis_tag = "basis_name";

}
