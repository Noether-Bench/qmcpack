

#include "OrbitalSetBuilder.h"
#include "CoreData/AttributeCollection.h"
#include <Transport/UniformAbortError.h>
#include "MCWaveFunctions/OrbitalSets/RotatedOrbitals.h"

namespace simlib
{
OrbitalSetBuilder::OrbitalSetBuilder(const std::string& xml_type_name, MpiContext& comm, std::string_view impl_type_name)
    : MpiContextHolder(comm), is_legacy(true), xml_type_name_(xml_type_name), impl_type_name_(impl_type_name)
{ ensure_state_slots(); }


void OrbitalSetBuilder::ensure_state_slots(int set_count)
{
  int missing_sets = set_count - orbital_info_store.size();
  if (missing_sets > 0)
    for (int s = 0; s < missing_sets; ++s)
      orbital_info_store.push_back(std::make_unique<OrbitalSetInfo>());
}


std::unique_ptr<ORBITALSet> OrbitalSetBuilder::createOrbitalSet(xmlNodePtr cur, OrbitalSetInputInfo& set_input_spec)
{
  throw UniformAbortError("AoBasisBase::createOrbitalSet(cur,set_input_spec) has not been implemented");
  return 0;
}


std::unique_ptr<ORBITALSet> OrbitalSetBuilder::createOrbitalSet(xmlNodePtr cur)
{
  std::string orbital_set_name;
  std::string optimize("no");

  CoreAttributeSet attrib;
  attrib.add(orbital_set_name, "id");
  attrib.add(orbital_set_name, "name");
  attrib.add(optimize, "optimize");
  attrib.put(cur);

  run_summary() << std::endl;
  run_summary() << "     Single particle orbitals (SPO)" << std::endl;
  run_summary() << "     ------------------------------" << std::endl;
  run_summary() << "      Name: " << orbital_set_name << "   Type: " << xml_type_name_
                << "   Builder class name: " << impl_type_name_ << std::endl;
  run_summary() << std::endl;

  if (orbital_set_name.empty())
    throw UniformAbortError("ORBITALSet object \"name\" attribute not given in the input!");

  OrbitalSetInputInfo set_input_spec(cur);

  std::unique_ptr<ORBITALSet> orbitalset;

  if (is_legacy && set_input_spec.legacy_input)
    orbitalset = createOrbitalSetFromXML(cur);
  else
    orbitalset = createOrbitalSet(cur, set_input_spec);

  if (!orbitalset)
    throw UniformAbortError("OrbitalSetBuilder::createOrbitalSet orbitalset creation failed");

  if (optimize == "rotation" || optimize == "yes")
  {
    run_warning() << "Specifying orbital rotation via optimize tag is deprecated. Use the rotated_spo node instead"
                  << std::endl;

    orbitalset->snapshotParamsForRotation();
    auto& orbitalset_handle = *orbitalset;
    run_log() << "  ORBITALSet " << orbitalset_handle.displayName() << " is optimizable\n";
    if (!orbitalset_handle.acceptsRotation())
      throw UniformAbortError("Orbital rotation not supported with '" + orbitalset_handle.displayName() + "' of type '" +
                                    orbitalset_handle.classIdentifier() + "'.");
    auto rotated_orbitals    = std::make_unique<RotatedOrbitals>(orbitalset_handle.displayName(), std::move(orbitalset));
    xmlNodePtr subtree_node = cur->xmlChildrenNode;
    while (subtree_node != NULL)
    {
      std::string cname((const char*)(subtree_node->name));
      if (cname == "tunable_params")
      {
        std::vector<WorkFloatType> params;
        loadArrayContent(params, subtree_node);
        rotated_orbitals->storeRotationValues(params);
      }
      subtree_node = subtree_node->next;
    }
    orbitalset = std::move(rotated_orbitals);
  }

  if (orbitalset->displayName().empty())
    run_warning() << "ORBITALSet object doesn't have a name." << std::endl;
  if (!orbital_set_name.empty() && orbitalset->displayName() != orbital_set_name)
    run_warning() << "ORBITALSet object name mismatched! input name: " << orbital_set_name
                  << "   object name: " << orbitalset->displayName() << std::endl;

  orbitalset->validateState();
  return orbitalset;
}

std::unique_ptr<ORBITALSet> OrbitalSetBuilder::createRotatedOrbitalSet(xmlNodePtr cur)
{
  std::string orbital_set_name;
  std::string method;
  CoreAttributeSet attrib;
  attrib.add(orbital_set_name, "name");
  attrib.put(cur);

  std::unique_ptr<ORBITALSet> orbitalset;
  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "orbitalset")
    {
      orbitalset = createOrbitalSet(xml_element_node);
    }
  });

  if (!orbitalset)
    throw UniformAbortError("Rotated SPO needs an SPOset");

  if (!orbitalset->acceptsRotation())
    throw UniformAbortError("Orbital rotation not supported with '" + orbitalset->displayName() + "' of type '" +
                                  orbitalset->classIdentifier() + "'.");

  orbitalset->snapshotParamsForRotation();
  auto rotated_orbitals = std::make_unique<RotatedOrbitals>(orbital_set_name, std::move(orbitalset));

  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "tunable_params")
    {
      std::vector<WorkFloatType> params;
      loadArrayContent(params, xml_element_node);
      rotated_orbitals->storeRotationValues(params);
    }
  });
  return rotated_orbitals;
}

}
