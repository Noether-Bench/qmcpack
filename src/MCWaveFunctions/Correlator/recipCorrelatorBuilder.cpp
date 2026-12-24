

#include "recipCorrelatorBuilder.h"
#include "CoreData/AttributeCollection.h"
#include "MiscTools/mc_run_state.h"

namespace simlib
{
template<class T>
inline bool readNodeValues(std::vector<T>& a, xmlNodePtr cur)
{
  std::istringstream stream(XmlNodeText{cur});
  T workspace_buf;
  a.clear();
  while (!stream.eof())
  {
    stream >> workspace_buf;
    if (stream.fail() || stream.bad())
      break;
    else
      a.push_back(workspace_buf);
  }
  return a.size() > 0;
}


std::unique_ptr<PsiPart> recipCorrelatorBuilder::assembleComponent(xmlNodePtr cur)
{
  xmlNodePtr child_iter = cur->xmlChildrenNode;
  recipCorrelator::SymmetryMode singleBodySymmetry, pairBodySymmetry;
  WorkFloatType kc1, kc2;
  std::string one_body_symmetry_opt, two_body_symmetry_opt, one_body_tag_opt, two_body_tag_opt, one_body_spin_opt("no"), two_body_spin_opt("no");
  std::vector<WorkFloatType> singleBodyCoefs, pairBodyCoefs;
  kc1 = kc2   = 0.0;
  singleBodySymmetry = pairBodySymmetry = recipCorrelator::LATTICE_SYMMETRY;
  one_body_tag_opt                   = "cG1";
  two_body_tag_opt                   = "cG2";
  while (child_iter != NULL)
  {
    std::string child_node_name = (char*)child_iter->name;
    std::vector<WorkFloatType>* param_vec(NULL);
    std::string* tag_dest(NULL);
    if (child_node_name == "jastrow_term")
    {
      std::string corr_kind_opt;
      CoreAttributeSet attrib;
      attrib.add(corr_kind_opt, "type");
      attrib.put(child_iter);
      if (corr_kind_opt == "One-InteractionArity")
      {
        attrib.add(one_body_symmetry_opt, "point_symmetry");
        attrib.add(kc1, "kc");
        attrib.add(one_body_spin_opt, "spinDependent");
        param_vec  = &singleBodyCoefs;
        tag_dest = &one_body_tag_opt;
      }
      else if (corr_kind_opt == "Two-InteractionArity")
      {
        attrib.add(two_body_symmetry_opt, "point_symmetry");
        attrib.add(kc2, "kc");
        attrib.add(two_body_spin_opt, "spinDependent");
        param_vec  = &pairBodyCoefs;
        tag_dest = &two_body_tag_opt;
      }
      else
        run_warning() << "  Unrecognized fourier_jastrow type \"" << corr_kind_opt
                      << "\" in recipCorrelatorBuilder::put(xmlNotPtr cur).\n";
      attrib.put(child_iter);
      if (param_vec)
      {
        xmlNodePtr coef_node = child_iter->xmlChildrenNode;
        while (coef_node != NULL)
        {
          std::string cname((const char*)coef_node->name);
          if (cname == "expansion_weights_tag")
          {
            std::string type("0"), id("0");
            CoreAttributeSet xmlAttrSet;
            xmlAttrSet.add(*tag_dest, "id");
            xmlAttrSet.add(type, "type");
            xmlAttrSet.put(coef_node);
            if (type != "NdArray")
            {
              run_error_stream() << "Unknown amplitude type "
                             ""
                          << type
                          << ""
                             " in recipCorrelatorBuilder.\n"
                          << "Resetting to "
                             "NdArray"
                             ".\n";
              xmlNewProp(coef_node, (const xmlChar*)"type", (const xmlChar*)"NdArray");
            }
            readNodeValues(*param_vec, coef_node);
            run_log() << "  Read " << param_vec->size() << " amplitude for type " << corr_kind_opt << std::endl;
          }
          coef_node = coef_node->next;
        }
      }
    }
    else if (child_node_name != "text")
    {
      run_warning() << "Unrecognized section \"" << child_node_name << "\" in recipCorrelatorBuilder.\n";
    }
    child_iter = child_iter->next;
  }
  std::map<std::string, recipCorrelator::SymmetryMode>::iterator one_body_symmetry_it = SymmetryLookup.find(one_body_symmetry_opt);
  if (one_body_symmetry_it != SymmetryLookup.end())
    singleBodySymmetry = one_body_symmetry_it->second;
  std::map<std::string, recipCorrelator::SymmetryMode>::iterator two_body_symmetry_it = SymmetryLookup.find(two_body_symmetry_opt);
  if (two_body_symmetry_it != SymmetryLookup.end())
    pairBodySymmetry = two_body_symmetry_it->second;
  const recipCorrelator::TermSettings one_body{one_body_tag_opt, {singleBodySymmetry, kc1}, one_body_spin_opt == "yes"};
  const recipCorrelator::TermSettings two_body{two_body_tag_opt, {pairBodySymmetry, kc2}, two_body_spin_opt == "yes"};
  auto recip_correlator = std::make_unique<recipCorrelator>(sourceParticle, targetParticle, one_body, two_body);
  recip_correlator->assignWeights(singleBodyCoefs, pairBodyCoefs);
  if (mc_run_state.performs_output)
    writeCorrelatorTables(recip_correlator.get());
  return recip_correlator;
}


void recipCorrelatorBuilder::writeCorrelatorTables(recipCorrelator* recip_correlator)
{
  std::array<char, 32> shard_path;

  int file_name_len = std::snprintf(shard_path.data(), shard_path.size(), "Jk1%s.dat",
                                mc_run_state.ensemble_file_tag().c_str());
  if (file_name_len < 0)
    throw std::runtime_error("Error generating filename");

  std::ofstream dump_file(std::string(shard_path.data(), file_name_len));
  if (!dump_file)
    throw std::runtime_error("Unable to open " + std::string(shard_path.data(), file_name_len));
  dump_file << "#  kx  ky  kz  coeff_real  coeff_imag" << std::endl;
  recip_correlator->dumpOneBodyTable(dump_file);
  dump_file.close();

  file_name_len = std::snprintf(shard_path.data(), shard_path.size(), "Jk2%s.dat",
                            mc_run_state.ensemble_file_tag().c_str());
  if (file_name_len < 0)
    throw std::runtime_error("Error generating filename");
  dump_file.open(std::string(shard_path.data(), file_name_len));
  if (!dump_file)
    throw std::runtime_error("Unable to open " + std::string(shard_path.data(), file_name_len));
  dump_file << "#  kx  ky  kz  coeff_real  coeff_imag" << std::endl;
  recip_correlator->dumpTwoBodyTable(dump_file);
  dump_file.close();
}
}
