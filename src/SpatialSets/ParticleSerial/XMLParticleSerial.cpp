

#include <string>
#include <vector>
#include <utility>
#include <iostream>
#include <fstream>
#include "CoreData/FileSuffix.h"
#include "CoreData/AttributeCollection.h"
#include "CoreData/XmlParamTable.h"
#include "ParticleSerial/LatticeSerial.h"
#include "XMLParticleSerial.h"
#include "ParticleCommon/RandomFillerGlobal.h"
#include "MiscTools/TraceScopeLog.h"
#include <Transport/UniformAbortError.h>

namespace simlib
{
void readSpeciesProps(xmlNodePtr cur, int sid, SpeciesRegistry& species_registry)
{
  const double proton_in_emass = 1822.888530063;
  cur                      = cur->xmlChildrenNode;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "run_option")
    {
      std::string entry_name;
      std::string length_unit_label("au");
      CoreAttributeSet xml_attrs;
      xml_attrs.add(entry_name, "name");
      xml_attrs.add(length_unit_label, "unit_direction");
      xml_attrs.put(cur);
      if (entry_name.size())
      {
        int prop_id    = species_registry.registerAttribute(entry_name);
        double ap        = 0.0;
        double unit_scale = 1.0;
        loadArrayContent(ap, cur);
        if (entry_name == "mass_unit_set")
        {
          if (length_unit_label == "amu")
            unit_scale = proton_in_emass;
        }
        species_registry(prop_id, sid) = ap * unit_scale;
      }
    }
    cur = cur->next;
  }
}


XMLParticleReader::XMLParticleReader(ParticleSetType& pset_arg) : parsed_object_(pset_arg)
{
  parsed_object_.registerAttributes(ref_array_registry);
}

bool XMLParticleReader::reset(xmlNodePtr cur)
{
  ScopeTracer PRE("XMLParticleReader", "reset");
  SpeciesRegistry& species_registry(parsed_object_.speciesRegistry());
  cur = cur->xmlChildrenNode;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "group")
    {
      std::string group_label;
      CoreAttributeSet group_option_set;
      group_option_set.add(group_label, "name");
      group_option_set.put(cur);
      if (group_label.size())
      {
        int sid = species_registry.registerSpecies(group_label);
        readSpeciesProps(cur, sid, species_registry);
      }
    }
    cur = cur->next;
  }
  return true;
}

bool XMLParticleReader::loadFromXmlNode(xmlNodePtr cur)
{
  ScopeTracer PRE("XMLParticleReader", "loadFromXmlNode");

  if (parsed_object_.particleCount())
    throw UniformAbortError("The ParticleSystem object to load XML input was not empty. Report a bug!");

  SpeciesRegistry& species_registry(parsed_object_.speciesRegistry());
  if (species_registry.size() != 0)
    throw UniformAbortError("The SpeciesRegistry object to load XML input was not empty. Report a bug!");

  int nat = 0;
  std::vector<int> particles_per_group;

  std::string entry_name("none");
  std::string scramble_flag("no");
  CoreAttributeSet xml_attrs;
  xml_attrs.add(scramble_flag, "random");
  xml_attrs.add(nat, "size");
  xml_attrs.add(entry_name, "name");
  xml_attrs.put(cur);

  parsed_object_.setLabel(entry_name.c_str());

  if (nat != 0)
  {
    run_debug() << "Set the total size " << nat
                << " by the 'size' attribute found in 'species_set' XML node node named '" << entry_name << "'."
                << std::endl;
  }

  bool ion_tag_seen = false;
  {
    int component_total               = 0;
    int nonempty_group_count = 0;
    bool group_seen       = false;

    forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
      if (cname == "atom")
        throw UniformAbortError("XML node node atom is no more supported");
      else if (cname.find("ell") < cname.size())
        throw UniformAbortError("Constructing cell within particle set is illegal!");
      else if (cname == "group")
      {
        group_seen       = true;
        std::string group_label = readAttrString(xml_element_node, "name");
        if (group_label.empty())
          throw UniformAbortError("'group' node node must include a name attribute!");
        const int sid = species_registry.registerSpecies(group_label);
        readSpeciesProps(xml_element_node, sid, species_registry);

        int declared_group_size = 0;
        CoreAttributeSet group_option_set;
        group_option_set.add(declared_group_size, "size");
        group_option_set.put(xml_element_node);

        particles_per_group.push_back(declared_group_size);
        component_total += declared_group_size;
        if (declared_group_size > 0)
          nonempty_group_count++;
      }
      else if (cname == attribute_tag && readAttrString(xml_element_node, "name") == ion_group_tag)
        ion_tag_seen = true;
    });

    if (!group_seen)
      throw UniformAbortError("No 'group' XML node node was found. Check XML input!");

    if (nat != 0 && component_total != 0 && nat != component_total)
    {
      std::ostringstream msg;
      msg << "The total number of particles deterimined previously was " << nat
          << "but the sum of the sizes from all the 'group' XML node nodes is " << component_total
          << ". Please check the 'species_set' XML node node!" << std::endl;
      throw UniformAbortError(msg.str());
    }

    if (nat == 0 && component_total != 0)
    {
      nat = component_total;
      run_debug() << "Set the total size " << nat << " by the sum of the 'size's on all the 'group' XML node nodes."
                  << std::endl;
    }

    if (component_total > 0 && nonempty_group_count != particles_per_group.size())
      throw UniformAbortError(
          "Some 'group' XML node node doesn't contain a 'size' attribute! 'size = 0' is not permitted in the input. "
          "Make appropriate adjustments to the input or converter.");
  }

  {
    forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
      if (cname != attribute_tag)
        return;

      std::string group_label = readAttrString(xml_element_node, "name");
      if (group_label.empty())
        throw UniformAbortError("'" + ParticleKeys::attribute_tag +
                                      "' XML node node must include a name attribute!");

      int declared_size = 0;
      CoreAttributeSet xml_option_set;
      xml_option_set.add(declared_size, "size");
      xml_option_set.put(xml_element_node);

      if (nat != 0 && declared_size != 0 && nat != declared_size)
      {
        std::ostringstream msg;
        msg << "The total number of particles deterimined previously was " << nat
            << " but the 'size' atttribute found on the '" << ParticleKeys::attribute_tag
            << "' XML node nodes named '" << group_label << "' is " << declared_size
            << ". Please check the 'species_set' XML node node!" << std::endl;
        throw UniformAbortError(msg.str());
      }

      if (nat == 0 && declared_size != 0)
      {
        nat = declared_size;
        run_debug() << "Set the total size " << nat << " by the 'size' on the '" << ParticleKeys::attribute_tag
                    << "' XML node node named '" << group_label << "'." << std::endl;
      }
    });
  }

  if (nat == 0)
    throw UniformAbortError("Failed in figuring out the total number of particles. Check XML input!");

  if (ion_tag_seen)
  {
    std::vector<int> storage_to_input(nat);
    forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
      if (cname == attribute_tag && readAttrString(xml_element_node, "name") == ion_group_tag)
      {
        std::string elem_type = readAttrString(xml_element_node, value_type_tag);
        if (elem_type != string_array_tag)
          throw UniformAbortError("'ion_loop_index' only supports elem_type=\"" + string_array_tag + "\"");
        std::vector<std::string> ion_labels(nat);
        loadArrayContent(ion_labels, xml_element_node);
        bool input_unordered = false;
        int storage_pos    = 0;
        for (int ig = 0; ig < particles_per_group.size(); ig++)
        {
          const auto& group_species_label = species_registry.speciesLabel(ig);
          int group_member_count           = 0;
          for (int iat = 0; iat < nat; iat++)
          {
            const int species_ordinal = species_registry.speciesIndexOf(ion_labels[iat]);
            if (species_ordinal == species_registry.size())
              throw UniformAbortError("Element " + ion_labels[iat] +
                                            " doesn't match any species from 'group' XML node nodes.");
            if (species_ordinal == ig)
            {
              if (iat != storage_pos)
                input_unordered = true;
              group_member_count++;
              storage_to_input[storage_pos++] = iat;
            }
          }

          if (group_member_count == 0)
            throw UniformAbortError("Element '" + group_species_label + "' not found in 'ion_loop_index'.");

          if (particles_per_group[ig] == 0)
            particles_per_group[ig] = group_member_count;
          else if (particles_per_group[ig] != group_member_count)
          {
            std::ostringstream msg;
            msg << "The number of particles of node '" << group_species_label << "' from 'group' XML elment node was "
                << particles_per_group[ig] << " but 'ion_loop_index' contains " << group_member_count << " recip_entries." << std::endl;
            throw UniformAbortError(msg.str());
          }
        }

        if (input_unordered)
        {
          run_log() << "  Input particle set is not grouped by species.  Remapping particle position indices "
                       "internally."
                    << std::endl;
          run_debug() << "    Species : input particle index -> internal particle index" << std::endl;
          for (int internal_idx = 0; internal_idx < storage_to_input.size(); internal_idx++)
          {
            int input_idx = storage_to_input[internal_idx];
            if (internal_idx != input_idx)
            {
              run_debug() << "    " << ion_labels[input_idx] << " : " << input_idx << " -> " << internal_idx << std::endl;
            }
          }
        }
      }
    });

    verifyGrouping(nat, particles_per_group);
    parsed_object_.create(particles_per_group);
    parsed_object_.setStorageToInputOrder(storage_to_input);

    for (int iat = 0; iat < nat; iat++)
    {
      forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
        if (cname == attribute_tag && readAttrString(xml_element_node, "name") != ion_group_tag)
          readParticleSlice(xml_element_node, storage_to_input[iat], 1, iat);
      });
    }
  }
  else
  {
    if (particles_per_group.size() == 1 && particles_per_group[0] == 0)
      particles_per_group[0] = nat;

    verifyGrouping(nat, particles_per_group);
    parsed_object_.create(particles_per_group);

    size_t start = 0;
    size_t ig    = 0;
    forEachChild(cur, [&](const std::string& cname, const xmlNodePtr child) {
      if (cname == "group")
      {
        forEachChild(child, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
          if (cname == attribute_tag)
            readParticleSlice(xml_element_node, 0, particles_per_group[ig], start);
        });
        start += particles_per_group[ig];
        ig++;
      }
      else if (cname == attribute_tag)
      {
        if (particles_per_group.size() > 1)
          throw UniformAbortError("An 'attrib' XML node node was found outside 'group'"
                                        " without XML node node named 'ion_loop_index'."
                                        " Cannot map particles to more than one species. Check XML input!");
        readParticleSlice(child, 0, nat, 0);
      }
    });
  }

  if (parsed_object_.cellLattice().periodicity_kind)
  {
    if (scramble_flag == "yes")
    {
      fillUniformGlobal(parsed_object_.R);
      parsed_object_.R.setInputUnit(CoordFrame::PeriodicCell);
      parsed_object_.toCartesian(parsed_object_.R);
      fillUniformGlobal(parsed_object_.spin_moves);
      parsed_object_.spin_moves *= 2 * M_PI;
    }
    else
      parsed_object_.enforceBoundary(parsed_object_.R);
  }

  parsed_object_.rebuildGroups();
  parsed_object_.createStructFactor();

  return true;
}

void XMLParticleReader::verifyGrouping(int nat, const std::vector<int>& particles_per_group) const
{
  run_debug() << "There are " << nat << " particles in " << particles_per_group.size() << " species containing:" << std::endl;
  for (int ig = 0; ig < particles_per_group.size(); ig++)
  {
    const auto& group_species_label = parsed_object_.speciesRegistry().speciesLabel(ig);
    if (particles_per_group[ig] == 0)
      throw UniformAbortError("Element '" + group_species_label + "' was provided but never referenced.");
    run_debug() << "    " << particles_per_group[ig] << " '" << group_species_label << "'" << std::endl;
  }

  if (std::accumulate(particles_per_group.begin(), particles_per_group.end(), 0) != nat)
    throw UniformAbortError(
        "The total number of particles doesn't match the sum of the particle counts of all the species.");
}

template<typename PAT>
struct ParticleArrayXmlNode
{
  PAT& parsed_object_;

  inline ParticleArrayXmlNode(PAT& a, CoordFrame frame_kind) : parsed_object_(a) { parsed_object_.coord_frame = frame_kind; }

  inline bool put(xmlNodePtr cur, int input_begin, int copy_count, int output_start_index)
  {
    using sample_array = typename PAT::Elem_t;
    std::vector<sample_array> raw_values;
    loadArrayContent(raw_values, cur);
    if (raw_values.size() < input_begin + copy_count)
    {
      std::ostringstream msg;
      msg << "Insufficient data to copy from XML input which holds " << raw_values.size() << " recip_entries."
          << " Need to copy from [" << input_begin << ", " << input_begin + copy_count << ")." << std::endl;
      throw UniformAbortError(msg.str());
    }
    std::copy_n(raw_values.begin() + input_begin, copy_count, parsed_object_.begin() + output_start_index);
    return true;
  }
};

XMLParticleEmitter::XMLParticleEmitter(ParticleSetType& pin) : parsed_object_(pin) {}

XMLParticleEmitter::~XMLParticleEmitter() {}

void XMLParticleEmitter::reset(const char* file_prefix, bool append)
{
  FilePrefix = file_prefix;
  FilePath = file_prefix;
  FilePath.append(".xml");
  SpeciesLabels = parsed_object_.speciesRegistry().speciesLabelList;
}

void XMLParticleReader::readParticleSlice(xmlNodePtr cur, int input_begin, int copy_count, int output_start_index)
{
  std::string array_name, attr_type_label;
  int frame_kind   = 0;
  int declared_length = 0;
  CoreAttributeSet xml_attrs;
  xml_attrs.add(attr_type_label, value_type_tag);
  xml_attrs.add(array_name, "name");
  xml_attrs.add(frame_kind, constraint_tag);
  xml_attrs.add(declared_length, "size");
  xml_attrs.put(cur);

  if (array_name.empty() || attr_type_label.empty())
  {
    run_error_stream() << "   Missing attrib/@name or attrib/@elem_type " << std::endl;
    run_error_stream() << R"(     <attrib name="attribute_name"  elem_type="atype"/>)" << std::endl;
    return;
  }

  if (frame_kind == 1 && !parsed_object_.cellLattice().explicitly_given)
    throw UniformAbortError(
        "Fractional coordinates cannot be used without an explicit lattice in the <periodic_cell/>!");

  const int attrib_kind_id = ref_array_registry.getArrayType(attr_type_label);

  if (array_name == ion_group_tag)
    throw UniformAbortError("'ion_loop_index' should not be parsed by readParticleSlice.");
  else
  {
    if (attrib_kind_id == PA_IndexKind)
    {
      ParticleIntList* obj = ref_array_registry.lookupAttribute<ParticleOnLatticeTraits::IntIndex>(attr_type_label, array_name);
      ParticleArrayXmlNode<ParticleIntList> a(*obj, static_cast<CoordFrame>(frame_kind));
      a.put(cur, input_begin, copy_count, output_start_index);
    }
    else if (attrib_kind_id == PA_ScalarKind)
    {
      ParticleRealList* obj = ref_array_registry.lookupAttribute<ParticleOnLatticeTraits::ScalarReal>(attr_type_label, array_name);
      ParticleArrayXmlNode<ParticleRealList> a(*obj, static_cast<CoordFrame>(frame_kind));
      a.put(cur, input_begin, copy_count, output_start_index);
    }
    else if (attrib_kind_id == PA_PositionKind)
    {
      ParticleCoordList* obj = ref_array_registry.lookupAttribute<ParticleOnLatticeTraits::ParticlePoint>(attr_type_label, array_name);
      ParticleArrayXmlNode<ParticleCoordList> a(*obj, static_cast<CoordFrame>(frame_kind));
      a.put(cur, input_begin, copy_count, output_start_index);
    }
    else if (attrib_kind_id == PA_TensorKind)
    {
      ParticleTensorList* obj = ref_array_registry.lookupAttribute<ParticleOnLatticeTraits::BaseTensor>(attr_type_label, array_name);
      ParticleArrayXmlNode<ParticleTensorList> a(*obj, static_cast<CoordFrame>(frame_kind));
      a.put(cur, input_begin, copy_count, output_start_index);
    }
  }
}

void XMLParticleEmitter::print_report(int iter)
{
  std::ofstream xml_out(FilePath.c_str());
  xml_out << "<?xml version=\"1.0\"?>" << std::endl;
  get(xml_out, 1);
  xml_out.close();
}

void XMLParticleEmitter::get(std::ostream& xml_out, int out_level) const
{
  parsed_object_.open_element(xml_out);
  xml_out.setf(std::ios::scientific);
  xml_out.precision(15);
  LatticeXMLEmitter lattice_emitter(parsed_object_.cellLattice());
  lattice_emitter.get(xml_out);
  for (int i = 0; i < SpeciesLabels.size(); i++)
  {
    xml_out << "<group name=\"" << SpeciesLabels[i] << "\"/>" << std::endl;
  }
  int local_count = parsed_object_.particleCount();
  if (!(out_level)) {
    parsed_object_.R.open_element(xml_out);
    for (int iat = 0; iat < local_count; iat++)
      xml_out << parsed_object_.R[iat] << std::endl;
    parsed_object_.R.close_element(xml_out);
    parsed_object_.SpeciesIndex.open_element(xml_out);
    for (int iat = 0; iat < local_count; iat++)
    {
      xml_out << parsed_object_.SpeciesIndex[iat] << " ";
      if (iat % 20 == 19)
        xml_out << std::endl;
    }
    if (local_count % 20 != 19)
      xml_out << std::endl;
    parsed_object_.SpeciesIndex.close_element(xml_out);
  } else {
  }
  parsed_object_.close_element(xml_out);
}

bool XMLParticleEmitter::put(xmlNodePtr cur) { return true; }

namespace
{
void addSpeciesProperties(const SpeciesRegistry& species_view, int is, xmlNodePtr g)
{
  const int prop_count(species_view.numAttributes());
  for (int prop_idx = 0; prop_idx < prop_count; prop_idx++)
  {
    std::ostringstream prop;
    prop << species_view(prop_idx, is);
    xmlNodePtr p = xmlNewTextChild(g, NULL, (const xmlChar*)"run_option", (const xmlChar*)prop.str().c_str());
    xmlNewProp(p, (const xmlChar*)"name", (const xmlChar*)species_view.attrib_labels[prop_idx].c_str());
  }
}

template<typename PositionArray>
void addPositionArray(const PositionArray& R, int first, int last, xmlNodePtr parent)
{
  std::ostringstream pos;
  pos.setf(std::ios_base::scientific);
  pos << "\n";
  for (int iat = first; iat < last; iat++)
  {
    pos << R[iat] << std::endl;
  }
  xmlNodePtr pos_xml_node = xmlNewTextChild(parent, NULL, (const xmlChar*)"attrib", (const xmlChar*)pos.str().c_str());
  xmlNewProp(pos_xml_node, (const xmlChar*)"name", (const xmlChar*)"position");
  xmlNewProp(pos_xml_node, (const xmlChar*)"elem_type", (const xmlChar*)"coordArray");
}
} // namespace

xmlNodePtr XMLParticleEmitter::buildNode(bool with_lattice)
{
  if (SpeciesLabels.size() != parsed_object_.speciesRegistry().particleCount())
  {
    SpeciesLabels = parsed_object_.speciesRegistry().speciesLabelList;
  }
  xmlNodePtr cur = xmlNewNode(NULL, (const xmlChar*)"species_set");
  xmlNewProp(cur, (const xmlChar*)"name", (const xmlChar*)parsed_object_.displayName().c_str());
  if (parsed_object_.species_total() > 1)
  {
    const SpeciesRegistry& species_view(parsed_object_.speciesRegistry());
    int num_species_held(species_view.particleCount());
    for (int is = 0; is < num_species_held; is++)
    {
      std::ostringstream ng;
      ng << parsed_object_.last(is) - parsed_object_.first(is);
      xmlNodePtr g = xmlNewNode(NULL, (const xmlChar*)"group");
      xmlNewProp(g, (const xmlChar*)"name", (const xmlChar*)SpeciesLabels[is].c_str());
      xmlNewProp(g, (const xmlChar*)"size", (const xmlChar*)ng.str().c_str());
      addSpeciesProperties(species_view, is, g);
      addPositionArray(parsed_object_.R, parsed_object_.first(is), parsed_object_.last(is), g);
      xmlAddChild(cur, g);
    }
  }
  else
  {
    std::ostringstream nat;
    nat << parsed_object_.particleCount();
    xmlNewProp(cur, (const xmlChar*)"size", (const xmlChar*)nat.str().c_str());
    const SpeciesRegistry& species_view(parsed_object_.speciesRegistry());
    int num_species_held(species_view.particleCount());
    for (int is = 0; is < num_species_held; is++)
    {
      xmlNodePtr g = xmlNewNode(NULL, (const xmlChar*)"group");
      xmlNewProp(g, (const xmlChar*)"name", (const xmlChar*)SpeciesLabels[is].c_str());
      addSpeciesProperties(species_view, is, g);
      xmlAddChild(cur, g);
    }
    addPositionArray(parsed_object_.R, 0, parsed_object_.particleCount(), cur);
    std::ostringstream gid;
    gid << "\n ";
    for (int iat = 0; iat < parsed_object_.particleCount(); iat++)
    {
      gid << SpeciesLabels[parsed_object_.SpeciesIndex[iat]] << " ";
    }
    gid << std::endl;
    xmlNodePtr ion_xml_node = xmlNewTextChild(cur, NULL, (const xmlChar*)"attrib", (const xmlChar*)gid.str().c_str());
    xmlNewProp(ion_xml_node, (const xmlChar*)"name", (const xmlChar*)"ion_loop_index");
    xmlNewProp(ion_xml_node, (const xmlChar*)"elem_type", (const xmlChar*)"nameArray");
  }
  return cur;
}
}
