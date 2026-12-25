#include "ParamObjective.h"
#include "CoreContainers/CoreVectorOperators.h"
#include "SpatialSets/Walkers/WalkerPopulation.h"
#include "CoreData/AttributeCollection.h"
#include "CoreData/XmlParamTable.h"
#include "CoreData/XmlTextAccess.h"
#include "Transport/CollectiveOps.h"
#include "Transport/UniformAbortError.h"
#include "CoreData/XmlDocWrapper.h"
#include <array>
#include "SpatialSets/Walkers/WalkerSnapshot.h"
#include "SpatialSets/Walkers/SampleStore.h"
#include "MCDrivers/WaveFnTuning/ParamObjectiveCohortData.h"
#include "Threading/ParallelRunner.hpp"
#include "MiscTools/SplitEvenly.h"
#include <algorithm>
#include <stdexcept>

namespace simlib
{
void ParamObjective::writeParamReport()
{
  syncPsiParams(true);
  if (!mpiContext.rank())
  {
    *log_stream << "  Updated wave function value_tags:\n";
    tunable_params.print(*log_stream, 4  , true);
    *log_stream << std::endl;

    std::string override_param_path(OutputPrefix + ".vp.h5");
    *log_stream << "  Updated wavefunction vp file " << override_param_path << std::endl;
    h5io_store output_archive;
    tunable_params.saveToArchive(override_param_path, output_archive);

    UniqueTunableRefs optim_object_refs = Psi.gatherOptimizableRefs();
    for (auto optim_object : optim_object_refs)
      optim_object.get().saveOptParams(output_archive);

    std::string opt_xml_path = OutputPrefix + ".opt.xml";
    *log_stream << "  Updated wavefunction xml file " << opt_xml_path << std::endl;
    refreshXmlNodes();
    xmlSaveFormatFile(opt_xml_path.c_str(), m_out_doc, 1);
  }
}

void ParamObjective::writeParamReportH5()
{
  if (!mpiContext.rank())
  {
    int config_coeff_count = 0;
    std::vector<TunableParamSet::component_type> ConfigExpansionWeights;
    for (int i = 0; i < tunable_params.size(); i++)
    {
      std::array<char, 128> Amplitude;
      if (std::snprintf(Amplitude.data(), Amplitude.size(), "CIcoeff_%d", config_coeff_count + 1) < 0)
        throw std::runtime_error("Error generating file_prefix");
      if (tunable_params.name(i) != Amplitude.data())
      {
        if (config_coeff_count > 0)
          break;
        else
          continue;
      }

      ConfigExpansionWeights.push_back(tunable_params[i]);
      config_coeff_count++;
    }
    if (config_coeff_count > 0)
    {
      CI_CoeffsSaved = true;
      h5outpath  = OutputPrefix + ".opt.h5";
      *log_stream << "  <Ci Coeffs saved in opt_coeffs=\"" << h5outpath << "\">" << std::endl;
      h5io_store output_archive;
      output_archive.create(h5outpath, H5F_ACC_TRUNC);
      output_archive.push("IsMultiDeterminant", true);
      output_archive.write(config_coeff_count, "NbDeterminants");
      output_archive.write(ConfigExpansionWeights, "Amplitude");
      output_archive.close();
    }
  }
}

bool ParamObjective::put(xmlNodePtr q)
{
  std::string legacyNonlocalIncludeOpt;
  std::string legacyNonlocalDerivOpt;
  std::string LegacyEigenMethod;
  textvalue param_subset_str;
  XmlParamTable m_input_set;
  m_input_set.add(MinWalkerFrac, "min_walker_fraction");
  m_input_set.add(WeightCap, "maxWeight");
  m_input_set.add(legacyNonlocalIncludeOpt, "nonlocalpp", {}, TagPolicy::OBSOLETE);
  m_input_set.add(legacyNonlocalDerivOpt, "use_nonlocalpp_deriv", {}, TagPolicy::OBSOLETE);
  m_input_set.add(weight_mix, "beta");
  m_input_set.add(LegacyEigenMethod, "GEVMethod", {}, TagPolicy::OBSOLETE);
  m_input_set.add(excitedStateStr, "isExcitedState");
  m_input_set.add(level_shift, "inv_sqrt_norm");
  m_input_set.add(overwrite_vp_out, "output_vp_override", {true});
  m_input_set.add(param_subset_str, "variational_subset");
  m_input_set.put(q);

  if (!legacyNonlocalIncludeOpt.empty())
    run_warning() << "'nonlocalpp' no more affects any part of the execution. Please remove it from your input file."
                  << std::endl;
  if (!legacyNonlocalDerivOpt.empty())
    run_warning()
        << "'use_nonlocalpp_deriv' no more affects any part of the execution. Please remove it from your input file."
        << std::endl;

  excitedStateStr = lowercaseCopy(excitedStateStr);
  isExcitedState    = (excitedStateStr == "yes");

  optimized_param_names = parseTokenList<std::string>(param_subset_str.s);


  std::vector<xmlNodePtr> cset;
  forEachChild(q, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "cost")
      cset.push_back(xml_element_node);
  });

  UniqueTunableRefs optim_object_refs = gatherTunableObjects(Psi);
  run_log() << " TrialWF \"" << Psi.displayName() << "\" has " << optim_object_refs.size()
            << " optimizable objects:" << std::endl;
  for (TunableObject& obj : optim_object_refs)
    run_log() << "   '" << obj.displayName() << "'" << (obj.isIncludedInOptimization() ? " optimized" : " fixed") << std::endl;

  tunable_params.clear();
  for (TunableObject& obj : optim_object_refs)
    if (obj.isIncludedInOptimization())
      obj.registerVariablesExclusive(tunable_params);
  tunable_params.renumberSlots();
  run_log() << " Variational subset selects " << tunable_params.size() << " value_tags." << std::endl;

  InitialParams = tunable_params;
  Psi.syncVariableIndices(tunable_params);

  if (const auto num_tunable_params = tunable_params.size(); num_tunable_params == 0)
    throw UniformAbortError("ParamObjective::put No valid optimizable variables are found.");
  else
    run_log() << " In total " << num_tunable_params << " parameters being optimized after applying constraints." << std::endl;
  if (log_stream)
    log_stream->setf(std::ios::scientific, std::ios::floatfield);
  syncPsiParams();
  if (cset.empty())
  {
    if (log_stream)
      *log_stream << " Using Default Cost Function: Cost = <|E-E_ff|^2>" << std::endl;
  }
  else
    resetCostSettings(cset);
  EnergyTargetEff = EnergyTarget;
  return true;
}

void ParamObjective::resetCostSettings(std::vector<xmlNodePtr>& cset)
{
  for (int i = 0; i < cset.size(); i++)
  {
    std::string entry_name;
    CoreAttributeSet xml_attrs;
    xml_attrs.add(entry_name, "name");
    xml_attrs.put(cset[i]);
    if (entry_name == "energy_unit_set")
      loadArrayContent(energy_term_wt, cset[i]);
    else if ((entry_name == "sample_variance") || (entry_name == "unreweightedvariance"))
      loadArrayContent(w_w, cset[i]);
    else if (entry_name == "difference")
      loadArrayContent(abs_cost_weight, cset[i]);
    else if ((entry_name == "reweightedVariance") || (entry_name == "reweightedvariance"))
      loadArrayContent(variance_cost_weight, cset[i]);
  }
}

void ParamObjective::refreshXmlNodes()
{
  if (m_out_doc == NULL)
  {
    m_out_doc          = xmlNewDoc((const xmlChar*)"1.0");
    xmlNodePtr system_xml_root = xmlNewNode(NULL, BAD_CAST "mcsystem");
    xmlNodePtr wf_xml_root = xmlAddChild(system_xml_root, xmlCopyNode(m_wfRoot, 1));
    xmlDocSetRootElement(m_out_doc, system_xml_root);
    xmlXPathContextPtr xpathContext = xmlXPathNewContext(m_out_doc);

    if (overwrite_vp_out)
    {
      std::ostringstream override_param_filename;
      override_param_filename << OutputPrefix << ".vp.h5";

      CoreXPathObject override_param_file_nodes("//override_variational_parameters", xpathContext);
      if (override_param_file_nodes.empty())
      {
        xmlNodePtr override_param_file_node = xmlNewNode(NULL, BAD_CAST "override_variational_parameters");
        xmlSetProp(override_param_file_node, BAD_CAST "href", BAD_CAST override_param_filename.str().c_str());
        xmlAddChild(wf_xml_root, override_param_file_node);
      }
      else
      {
        for (int param_index = 0; param_index < override_param_file_nodes.size(); param_index++)
        {
          xmlSetProp(override_param_file_nodes[param_index], BAD_CAST "href", BAD_CAST override_param_filename.str().c_str());
        }
      }
    }

    xmlXPathObjectPtr result = xmlXPathEvalExpression((const xmlChar*)"//var", xpathContext);
    for (int param_index = 0; param_index < result->nodesetval->nodeNr; param_index++)
    {
      xmlNodePtr cur = result->nodesetval->nodeTab[param_index];
      std::string attribute_name(readAttrString(cur, "id"));
      if (attribute_name.empty())
        continue;
      if (auto oit = tunable_params.find(attribute_name); oit != tunable_params.end())
        paramXmlMap[attribute_name] = cur;
    }
    xmlXPathFreeObject(result);
    result = xmlXPathEvalExpression((const xmlChar*)"//radial_table", xpathContext);
    for (int param_index = 0; param_index < result->nodesetval->nodeNr; param_index++)
    {
      xmlNodePtr cur = result->nodesetval->nodeTab[param_index];
      std::string attribute_name(readAttrString(cur, "id"));
      if (attribute_name.empty())
        continue;
      if (xmlAttrPtr srcptr = xmlHasProp(cur, (const xmlChar*)"exponent"); srcptr != nullptr)
      {
        std::string exponentParamName = attribute_name + "_E";
        if (auto oit = tunable_params.find(exponentParamName); oit != tunable_params.end())
          attrNodeMap[exponentParamName] = std::pair<xmlNodePtr, std::string>(cur, "exponent");
      }
      std::string cID = attribute_name + "_C";
      if (xmlAttrPtr srcptr = xmlHasProp(cur, (const xmlChar*)"radial_weight"); srcptr != nullptr)
        if (auto oit = tunable_params.find(cID); oit != tunable_params.end())
          attrNodeMap[cID] = std::pair<xmlNodePtr, std::string>(cur, "radial_weight");
    }
    xmlXPathFreeObject(result);
    result = xmlXPathEvalExpression((const xmlChar*)"//ci", xpathContext);
    for (int param_index = 0; param_index < result->nodesetval->nodeNr; param_index++)
    {
      xmlNodePtr cur = result->nodesetval->nodeTab[param_index];
      std::string attribute_name(readAttrString(cur, "id"));
      if (attribute_name.empty())
        continue;
      xmlAttrPtr srcptr = xmlHasProp(cur, (const xmlChar*)"weights_tag");
      TunableParamSet::iterator oit(tunable_params.find(attribute_name));
      if (xmlAttrPtr srcptr = xmlHasProp(cur, (const xmlChar*)"weights_tag"); srcptr != NULL)
        if (auto oit = tunable_params.find(attribute_name); oit != tunable_params.end())
          attrNodeMap[attribute_name] = std::pair<xmlNodePtr, std::string>(cur, "weights_tag");
    }
    xmlXPathFreeObject(result);
    result = xmlXPathEvalExpression((const xmlChar*)"//csf", xpathContext);
    for (int param_index = 0; param_index < result->nodesetval->nodeNr; param_index++)
    {
      xmlNodePtr cur = result->nodesetval->nodeTab[param_index];
      std::string attribute_name(readAttrString(cur, "id"));
      if (attribute_name.empty())
        continue;
      if (xmlAttrPtr srcptr = xmlHasProp(cur, (const xmlChar*)"weights_tag"); srcptr != nullptr)
        if (auto oit = tunable_params.find(attribute_name); oit != tunable_params.end())
          attrNodeMap[attribute_name] = std::pair<xmlNodePtr, std::string>(cur, "weights_tag");
    }
    xmlXPathFreeObject(result);
    if (CI_CoeffsSaved)
    {
      result = xmlXPathEvalExpression((const xmlChar*)"//expansion_list", xpathContext);
      for (int param_index = 0; param_index < result->nodesetval->nodeNr; param_index++)
      {
        xmlNodePtr cur = result->nodesetval->nodeTab[param_index];
        xmlSetProp(cur, (const xmlChar*)"opt_coeffs", (const xmlChar*)h5outpath.c_str());
      }
      xmlXPathFreeObject(result);
    }

    registerCoefficientVars(xpathContext, "//orbital_weights_tag");
    registerCoefficientVars(xpathContext, "//expansion_weights_tag");
    registerJastrowVars(xpathContext, "//recip_correlator");
    xmlXPathFreeContext(xpathContext);
  }
  for (const auto& [entry_name, pptr] : paramXmlMap)
  {
    ResultReal v = std::real(tunable_params[entry_name]);
    setNodeContent(v, pptr);
  }
  for (const auto& [attribute_name, attrib] : attrNodeMap)
  {
    std::ostringstream num_formatter;
    num_formatter.setf(std::ios::scientific, std::ios::floatfield);
    num_formatter.precision(16);
    num_formatter << tunable_params[attribute_name];
    xmlSetProp(attrib.first, (const xmlChar*)attrib.second.c_str(), (const xmlChar*)num_formatter.str().c_str());
  }
  for (const auto& [cname, coeff_data_ptr] : coeffXmlMap)
  {
    std::string real_attr_names(cname);
    CoreAttributeSet xmlAttrSet;
    std::string elem_type("none");
    std::string attribute_name("0");
    xmlAttrSet.add(elem_type, "type");
    xmlAttrSet.add(attribute_name, "id");
    xmlAttrSet.put(coeff_data_ptr);
    if (elem_type == "NdArray")
    {
      attribute_name.append("_");
      std::vector<ResultReal> c;
      for (const auto& [name, value] : tunable_params)
      {
        if (name.find(attribute_name) == 0)
        {
          c.push_back(std::real(value));
        }
      }
      xmlNodePtr contentNode = coeff_data_ptr;
      if (xmlNodeIsText(contentNode->children))
        contentNode = contentNode->children;
      setNodeContent(c, contentNode);
    }
    else if (real_attr_names.find("cj_") == 0)
    {
      printJastrowParams(coeff_data_ptr, real_attr_names);
    }
    else
    {
      xmlNodePtr cur = coeff_data_ptr->children;
      while (cur != NULL)
      {
        std::string subnodeLabel((const char*)(cur->name));
        if (subnodeLabel == "lambda")
        {
          int i = 0;
          int j = -1;
          CoreAttributeSet xml_attrs;
          xml_attrs.add(i, "i");
          xml_attrs.add(j, "j");
          xml_attrs.put(cur);
          std::string lambda_param_name = real_attr_names + "_" + std::to_string(i);
          if (j >= 0)
            lambda_param_name += "_" + std::to_string(j);
          TunableParamSet::iterator targetIter(tunable_params.find(lambda_param_name));
          if (targetIter != tunable_params.end())
          {
            std::ostringstream num_formatter;
            num_formatter.setf(std::ios::scientific, std::ios::floatfield);
            num_formatter.precision(16);
            num_formatter << (*targetIter).second;
            xmlSetProp(cur, (const xmlChar*)"c", (const xmlChar*)num_formatter.str().c_str());
          }
        }
        cur = cur->next;
      }
    }
  }
}

void ParamObjective::registerCoefficientVars(xmlXPathContextPtr xpathContext, const char* cname)
{
  xmlXPathObjectPtr result = xmlXPathEvalExpression((const xmlChar*)cname, xpathContext);
  for (int param_index = 0; param_index < result->nodesetval->nodeNr; param_index++)
  {
    xmlNodePtr cur = result->nodesetval->nodeTab[param_index];
    CoreAttributeSet xmlAttrSet;
    std::string attribute_name("0");
    std::string optimize("yes");
    std::string elem_type("none");
    xmlAttrSet.add(attribute_name, "id");
    xmlAttrSet.add(attribute_name, "name");
    xmlAttrSet.add(elem_type, "type");
    xmlAttrSet.add(optimize, "optimize");
    xmlAttrSet.put(cur);
    if (attribute_name[0] == '0')
      continue;
    if (!(elem_type == "NdArray")) {
      bool isUnlisted = true;
      TunableParamSet::iterator oit(tunable_params.begin()), var_iter_end(tunable_params.end());
      while (isUnlisted && oit != var_iter_end)
      {
        const std::string& array_name((*oit).first);
        isUnlisted = (array_name.find(attribute_name) >= array_name.size());
        ++oit;
      }
      if (!isUnlisted)
      {
        coeffXmlMap[attribute_name] = cur;
      }
    } else {
      if (optimize == "yes")
        coeffXmlMap[attribute_name] = cur;
    }
  }
  xmlXPathFreeObject(result);
}

void ParamObjective::registerJastrowVars(xmlXPathContextPtr xpathContext, const char* cname)
{
  xmlXPathObjectPtr result = xmlXPathEvalExpression((const xmlChar*)cname, xpathContext);
  for (int param_index = 0; param_index < result->nodesetval->nodeNr; param_index++)
  {
    xmlNodePtr cur = result->nodesetval->nodeTab[param_index];
    CoreAttributeSet xmlAttrSet;
    std::string attribute_name("none");
    std::string atype("none");
    xmlAttrSet.add(attribute_name, "name");
    xmlAttrSet.add(atype, "type");
    xmlAttrSet.put(cur);
    if (atype == "Counting")
    {
      xmlNodePtr level2Node = cur->xmlChildrenNode;
      int NumCountingEntries        = 0;
      auto counting_entry_found = false;
      while (level2Node != NULL)
      {
        std::string level2Tag((const char*)level2Node->name);
        CoreAttributeSet level2Attrs;
        std::string level2_attr_name("none");
        std::string level2_attr_opt("yes");
        std::string ref_group_id("g0");
        level2Attrs.add(level2_attr_name, "name");
        level2Attrs.add(level2_attr_opt, "opt");
        level2Attrs.add(ref_group_id, "reference_id");
        level2Attrs.put(level2Node);
        if (level2Tag == "var" && level2_attr_name == "F" && (level2_attr_opt == "yes" || level2_attr_opt == "true"))
        {
          coeffXmlMap["cj_F"] = level2Node;
          counting_entry_found         = true;
        }
        level2Node = level2Node->next;
      }

      TunableParamSet::iterator oit(tunable_params.begin()), var_iter_end(tunable_params.end());
      for (; oit != var_iter_end; ++oit)
      {
        const std::string& array_name((*oit).first);
        if (array_name.find("F_") == 0)
          ++NumCountingEntries;
      }
      ++NumCountingEntries;

      if (!counting_entry_found)
      {
        xmlNodeAddContent(cur, (const xmlChar*)"\n      ");
        xmlNodePtr xml_param_node_f = xmlNewChild(cur, NULL, (const xmlChar*)"var", NULL);
        xmlSetProp(xml_param_node_f, (const xmlChar*)"name", (const xmlChar*)"F");
        xmlSetProp(xml_param_node_f, (const xmlChar*)"opt", (const xmlChar*)"true");
        xmlNodeSetContent(xml_param_node_f, (const xmlChar*)" ");
        coeffXmlMap["cj_F"] = xml_param_node_f;
        xmlNodeAddContent(cur, (const xmlChar*)"\n    ");
      }

      level2Node = cur->xmlChildrenNode;
      while (level2Node != NULL)
      {
        std::string level2Tag((const char*)level2Node->name);
        CoreAttributeSet level2Attrs;
        std::string level2_attr_name("none");
        std::string level2_attr_type("normalized_gaussian");
        std::string level2_attr_opt("yes");
        std::string ref_group_id("g0");
        level2Attrs.add(level2_attr_name, "name");
        level2Attrs.add(level2_attr_type, "type");
        level2Attrs.add(level2_attr_opt, "opt");
        level2Attrs.add(ref_group_id, "reference_id");
        level2Attrs.put(level2Node);
        if (level2Tag == "hybrid_zone" && (level2_attr_opt == "true" || level2_attr_opt == "yes") && NumCountingEntries != 0)
        {
          if (level2_attr_type == "cell_partition")
          {
            xmlUnsetProp(cur, (const xmlChar*)"emitter");
            xmlSetProp(level2Node, (const xmlChar*)"type", (const xmlChar*)"normalized_gaussian");
            xmlSetProp(level2Node, (const xmlChar*)"reference_id", (const xmlChar*)ref_group_id.c_str());
            xmlNodePtr child = level2Node->xmlChildrenNode;
            while (child != NULL)
            {
              xmlUnlinkNode(child);
              child = level2Node->xmlChildrenNode;
            }
            auto appendInitialVar = [this](xmlNodePtr func_xml_node, const char* var_name, const std::string& opt,
                                           const std::string& gid, bool is_reference,
                                           std::initializer_list<const char*> key_suffixes, const char* indent_after) {
              xmlNodePtr xml_param_node = xmlNewChild(func_xml_node, NULL, (const xmlChar*)"var", NULL);
              xmlNodeAddContent(func_xml_node, (const xmlChar*)indent_after);
              xmlNewProp(xml_param_node, (const xmlChar*)"name", (const xmlChar*)var_name);
              xmlNewProp(xml_param_node, (const xmlChar*)"opt", (const xmlChar*)opt.c_str());
              std::ostringstream values;
              if (is_reference)
              {
                values << std::setprecision(6) << std::scientific;
                const char* separator = "";
                for (const char* suffix : key_suffixes)
                {
                  values << separator << InitialParams.find(gid + suffix)->second;
                  separator = " ";
                }
              }
              else
                values << " ";
              xmlNodeSetContent(xml_param_node, (const xmlChar*)(values.str().c_str()));
            };
            int TriangularDim = (std::sqrt(1 + 8 * NumCountingEntries) - 1) / 2;
            for (int i = 0; i < TriangularDim; ++i)
            {
              std::ostringstream os;
              os << "g" << i;
              std::string gid = os.str();
              std::string opt = (gid != ref_group_id) ? "true" : "false";

              xmlNodeAddContent(level2Node, (const xmlChar*)"\n        ");
              xmlNodePtr func_xml_node = xmlNewChild(level2Node, NULL, (const xmlChar*)"function", NULL);
              xmlNewProp(func_xml_node, (const xmlChar*)"id", (const xmlChar*)gid.c_str());
              xmlNodeAddContent(func_xml_node, (const xmlChar*)"\n          ");
              appendInitialVar(func_xml_node, "A", opt, gid, gid == ref_group_id,
                               {"_A_xx", "_A_xy", "_A_xz", "_A_yy", "_A_yz", "_A_zz"}, "\n          ");
              appendInitialVar(func_xml_node, "B", opt, gid, gid == ref_group_id, {"_B_x", "_B_y", "_B_z"},
                               "\n          ");
              appendInitialVar(func_xml_node, "C", opt, gid, gid == ref_group_id, {"_C"}, "\n        ");
            }
            xmlNodeAddContent(level2Node, (const xmlChar*)"\n      ");
          }

          xmlNodePtr level3Node = level2Node->xmlChildrenNode;
          while (level3Node != NULL)
          {
            std::string level3Tag((const char*)level3Node->name);
            CoreAttributeSet level3Attrs;
            std::string fid("none");
            level3Attrs.add(fid, "id");
            level3Attrs.put(level3Node);
            if (level3Tag == "function")
            {
              xmlNodePtr level4Node = level3Node->xmlChildrenNode;
              while (level4Node != NULL)
              {
                std::string level4Tag((const char*)level4Node->name);
                CoreAttributeSet level4Attrs;
                std::string level4_attr_name("none");
                std::string level4_attr_opt("false");
                level4Attrs.add(level4_attr_name, "name");
                level4Attrs.add(level4_attr_opt, "opt");
                level4Attrs.put(level4Node);
                if (level4Tag == "var" && (level4_attr_opt == "true" || level4_attr_opt == "yes"))
                {
                  std::string coeffParamName = "cj_" + fid + "_" + level4_attr_name;
                  auto isUnlisted      = true;
                  TunableParamSet::iterator oit(tunable_params.begin()), var_iter_end(tunable_params.end());
                  while (isUnlisted && oit != var_iter_end)
                  {
                    const std::string& array_name((*oit).first);
                    isUnlisted = (array_name.find(coeffParamName.substr(3)) >= array_name.size());
                    ++oit;
                  }
                  if (!isUnlisted)
                  {
                    coeffXmlMap[coeffParamName] = level4Node;
                  }
                }
                level4Node = level4Node->next;
              }
            }
            level3Node = level3Node->next;
          }
        }
        level2Node = level2Node->next;
      }
    }
  }
  xmlXPathFreeObject(result);
}

void ParamObjective::printJastrowParams(xmlNodePtr cur, std::string& real_attr_names)
{
  TunableParamSet::iterator vit(tunable_params.begin());
  if (real_attr_names.find("cj_F") < real_attr_names.size())
  {
    std::vector<ResultReal> counting_values;
    for (auto vit = tunable_params.begin(); vit != tunable_params.end(); ++vit)
    {
      if ((*vit).first.find("F_") == 0)
      {
        ResultReal counting_value = std::real(vit->second);
        counting_values.push_back(counting_value);
      }
    }
    counting_values.push_back(0);
    int TriangularDim = (std::sqrt(1 + 8 * counting_values.size()) - 1) / 2;
    std::ostringstream os;
    std::string gap_spaces = std::string(14, ' ');
    os << std::endl;
    os << std::setprecision(6) << std::scientific;
    auto fit = counting_values.begin();
    for (int i = 0; i < TriangularDim; ++i)
    {
      os << gap_spaces;
      for (int j = 0; j < TriangularDim; ++j)
      {
        if (j < i)
          os << gap_spaces;
        else
        {
          os << "  " << (*fit);
          ++fit;
        }
      }
      if (i < TriangularDim - 1)
        os << std::endl;
    }
    xmlNodePtr level2Node = cur->children;
    xmlNodeSetContent(level2Node, (const xmlChar*)(os.str().c_str()));
    xmlNodeAddContent(level2Node, (const xmlChar*)"\n      ");
  }
  else
  {
    std::string coeff_base_name = real_attr_names.substr(3);
    std::vector<ResultReal> out_values;

    for (auto vit = tunable_params.begin(); vit != tunable_params.end(); ++vit)
    {
      if (vit->first.find(coeff_base_name) == 0)
      {
        ResultReal val = std::real(vit->second);
        out_values.push_back(val);
      }
    }
    std::ostringstream os;
    os << std::setprecision(6) << std::scientific;
    for (int i = 0; i < out_values.size(); ++i)
    {
      os << out_values[i];
      if (i < out_values.size() - 1)
        os << " ";
    }
    xmlNodePtr level2Node = cur->children;
    xmlNodeSetContent(level2Node, (const xmlChar*)(os.str().c_str()));
  }
}

UniqueTunableRefs ParamObjective::gatherTunableObjects(TrialWF& psi) const
{
  const auto& names(optimized_param_names);
  const auto optim_object_refs = psi.gatherOptimizableRefs();
  for (auto& name : names)
    if (std::find_if(optim_object_refs.begin(), optim_object_refs.end(),
                     [&name](const TunableObject& obj) { return name == obj.displayName(); }) == optim_object_refs.end())
    {
      std::ostringstream msg;
      msg << "Variational subset entry '" << name << "' doesn't exist in the trial wavefunction which contains";
      for (TunableObject& obj : optim_object_refs)
        msg << " '" << obj.displayName() << "'";
      msg << "." << std::endl;
      throw UniformAbortError(msg.str());
    }

  for (TunableObject& obj : optim_object_refs)
    obj.setIncludedInOptimization(names.empty() || std::find_if(names.begin(), names.end(), [&obj](const std::string& name) {
                                           return name == obj.displayName();
                                         }) != names.end());
  return optim_object_refs;
}

void ParamObjective::resetTunableObjects(TrialWF& psi, const TunableParamSet& tunable_variables) const
{
  const auto optim_object_refs = gatherTunableObjects(psi);
  for (TunableObject& obj : optim_object_refs)
    if (obj.isIncludedInOptimization())
      obj.applyParamValuesExclusive(tunable_variables);
}

void ParamObjective::bindRandomGens(RefList<RngInterface<FullReal>> r)
{
  if (MoverRandomGens.size() < r.size())
  {
    MoverRandomGens.resize(r.size());
    RngBackup.resize(r.size());
  }
  for (int ip = 0; ip < r.size(); ++ip)
    MoverRandomGens[ip] = &r[ip].get();
  for (int ip = 0; ip < r.size(); ++ip)
    RngBackup[ip] = r[ip].get().makeReplica();
}

void ParamObjective::assignEnergyTarget(ResultReal et)
{
  EnergyTargetEff = EnergyTarget = et;
}

}
