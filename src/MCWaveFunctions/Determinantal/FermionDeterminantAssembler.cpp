

#include "FermionDeterminantAssembler.h"
#include <type_traits>
#include <bitset>
#include <unordered_map>
#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilderFactory.h"
#include "MiscTools/TraceScopeLog.h"
#include "CoreData/AttributeCollection.h"
#include "PlatformChooser.hpp"
#include <Transport/UniformAbortError.h>

#include "MCWaveFunctions/Determinantal/SlaterWfComponent.h"
#include "MCWaveFunctions/Determinantal/SlaterExpansionCached.h"
#include "MCWaveFunctions/Determinantal/SlaterDeterminantBatched.h"
#include <vector>
#include "MCWaveFunctions/Determinantal/det_config.h"
#include "MCWaveFunctions/Determinantal/occ_config.h"

namespace simlib
{
template<typename VT, typename RT>
static VT ciCoefficient(RT real_coeff, RT imag_coeff)
{
#ifdef MC_COMPLEX
  return VT(real_coeff, imag_coeff);
#else
  if (imag_coeff != RT(0))
    throw UniformAbortError(
        "FermionDeterminantAssembler::loadConfigList. Build with MC_COMPLEX if using complex CI expansion amplitudes.");
  return real_coeff;
#endif
}

static void addOccupationAttributes(CoreAttributeSet& attrib, std::vector<std::string>& occ_strings)
{
  const int group_count = occ_strings.size();
  for (int grp = 0; grp < group_count; grp++)
    attrib.add(occ_strings[grp], "occ" + std::to_string(grp));
  if (group_count == 2)
  {
    attrib.add(occ_strings[0], "alpha");
    attrib.add(occ_strings[1], "beta");
  }
}

FermionDeterminantAssembler::FermionDeterminantAssembler(MpiContext& comm,
                                   OrbitalSetBuilderFactory& component_factory,
                                   ParticleSystem& els,
                                   TrialWF& psi,
                                   const ParticleSetDict& walker_particle_sets)
    : PsiPartBuilder(comm, els, "FermionDeterminantAssembler"),
      orbitalset_builder_factory_(component_factory),
      resultPsi(psi),
      particlePool(walker_particle_sets)
{}

std::unique_ptr<PsiPart> FermionDeterminantAssembler::assembleComponent(xmlNodePtr cur)
{
  ScopeTracer PRE(impl_type_name_, "put(xmlNodePtr)");
  bool isMultiDetInput = false;
  std::string multidet_method;

  std::unique_ptr<PsiPart> result_component;

  std::unique_ptr<OrbitalSetBuilder> legacy_input_orbitalset_builder;

  if (orbitalset_builder_factory_.empty())
  {
    run_warning() << "!!!!!!! Deprecated input style: creating SPO set within determinant set. Support for this usage "
                     "will soon be removed. SPO sets should be built outside using orbitalset_collection."
                  << std::endl;
    legacy_input_orbitalset_builder = orbitalset_builder_factory_.createOrbitalSetBuilder(cur);
  }

  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == orbitalset_tag)
    {
      run_warning() << "!!!!!!! Deprecated input style: creating SPO set within determinant set. Support for this usage "
                       "will soon be removed. SPO sets should be built outside using orbitalset_collection."
                    << std::endl;
      run_log() << "Creating ORBITALSet in FermionDeterminantAssembler::put(xmlNodePtr cur).\n";
      assert(legacy_input_orbitalset_builder);
      orbitalset_builder_factory_.addOrbitalSet(legacy_input_orbitalset_builder->createOrbitalSet(xml_element_node));
    }
  });

  if (orbitalset_builder_factory_.empty())
  {
    forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
      if (cname == slater_tag)
      {
        forEachChild(xml_element_node, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
          if (cname != single_det_tag)
            return;

          run_warning() << "!!!!!!! Deprecated input style: creating SPO set within Slater determinant and nested "
                           "determinant tags. Support for this usage "
                           "will soon be removed. SPO sets should be built outside using orbitalset_collection."
                        << std::endl;
          auto orbitalset_name = readAttrString(xml_element_node, "orbitalset");
          if (orbitalset_name.empty())
            orbitalset_name = readAttrString(xml_element_node, "id");
          if (orbitalset_name.empty())
            orbitalset_name = "0";

          run_log() << "      Create a new ORBITALSet " << orbitalset_name << std::endl;
          assert(legacy_input_orbitalset_builder);
          auto orbitalset = legacy_input_orbitalset_builder->createOrbitalSet(xml_element_node);
          orbitalset_builder_factory_.addOrbitalSet(std::move(orbitalset));
        });
      }
    });
  }

  OrbitalSetList unique_orbitalsets;
  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == slater_tag)
    {
      run_summary() << std::endl;
      run_summary() << "   Single Exponential determinant" << std::endl;
      run_summary() << "   -------------------------" << std::endl;

      if (result_component)
        throw UniformAbortError("Only one Slater determinant or multi determinant entry permitted in XML");

      std::vector<std::unique_ptr<SlaterDeterminantBase>> per_group_dets;
      size_t det_channel_id = 0;
      forEachChild(xml_element_node, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
        if (cname != single_det_tag && cname != release_node_tag)
          return;

        if (det_channel_id >= targetParticle.species_total())
        {
          std::ostringstream failure_message;
          failure_message << "Need only " << targetParticle.species_total() << " determinant input elements. Found more." << std::endl;
          throw std::runtime_error(failure_message.str());
        }
        per_group_dets.push_back(parseDeterminant(xml_element_node, det_channel_id, unique_orbitalsets));
        det_channel_id++;
      });

      if (det_channel_id < targetParticle.species_total())
      {
        std::ostringstream failure_message;
        failure_message << "Not enough determinant input elements. "
                << "Need " << targetParticle.species_total() << " but only found " << det_channel_id << "." << std::endl;
        throw std::runtime_error(failure_message.str());
      }

        result_component =
            std::make_unique<SlaterWfComponent>(targetParticle, std::move(unique_orbitalsets), std::move(per_group_dets));
    }
    else if (cname == multi_det_tag)
    {
      run_summary() << std::endl;
      run_summary() << "   Multi Exponential determinants" << std::endl;
      run_summary() << "   -------------------------" << std::endl;
      run_summary() << std::endl;

      if (result_component)
        throw UniformAbortError("Only one Slater determinant or multi determinant entry permitted in XML");

      const int particleGroupTotal = targetParticle.species_total();
      std::vector<std::string> orbitalNames(particleGroupTotal);

      std::string legacyFastFlag;
      CoreAttributeSet orbitalAttrib;
      for (int grp = 0; grp < particleGroupTotal; grp++)
        orbitalAttrib.add(orbitalNames[grp], "spo_" + std::to_string(grp));
      if (particleGroupTotal == 2)
      {
        orbitalAttrib.add(orbitalNames[0], "orbital_up");
        orbitalAttrib.add(orbitalNames[1], "orbital_down");
      }
      orbitalAttrib.add(legacyFastFlag, "Fast", {"", "yes", "no"}, TagPolicy::RETIRED);
      orbitalAttrib.add(multidet_method, "algorithm", {"precomputed_table_method", "table_method"});
      orbitalAttrib.put(xml_element_node);

      OrbitalSetList orbital_clones;

      for (int grp = 0; grp < particleGroupTotal; grp++)
      {
        const ORBITALSet* orbital_source = orbitalset_builder_factory_.getOrbitalSetByName(orbitalNames[grp]);
        if (orbital_source == nullptr)
        {
          std::stringstream failure_message;
          failure_message << "In FermionDeterminantAssembler: ORBITALSet \"" << orbitalNames[grp]
                  << "\" is not found. Expected for MultiSlaterDeterminant." << std::endl;
          throw UniformAbortError(failure_message.str());
        }
        orbital_clones.emplace_back(orbital_source->makeReplica());
      }

      run_summary() << "    Using table method for multi determinant evaluation" << std::endl
                    << "    See B. K. Clark et al. J. Chem. Phys. 135 244105 (2011) https://doi.org/10.1063/1.3665391"
                    << std::endl;
      if (multidet_method == "precomputed_table_method")
        run_summary() << "    Using precomputing for faster evaluation" << std::endl;
      else
        run_summary() << "    Not using precomputing for faster evaluation" << std::endl;

      result_component =
          makeMultiDetTable(xml_element_node, targetParticle, std::move(orbital_clones), targetParticle.usesSpinor(), multidet_method);
    }
  });

  if (result_component)
    return result_component;

  PRE.error("Failed to create a Single Exponential determinant or Multi Exponential determinants object.", true);
  return nullptr;
}


std::unique_ptr<SlaterDeterminantBase> FermionDeterminantAssembler::parseDeterminant(
    xmlNodePtr cur,
    int det_channel_id,
    OrbitalSetList& unique_orbitalsets)
{
  ScopeTracer PRE(impl_type_name_, "parseDeterminant(xmlNodePtr,int)");

  const SpeciesRegistry& target_species_set = targetParticle.speciesRegistry();

  std::string spin_label = target_species_set.speciesLabelList[det_channel_id];
  std::string orbitalset_name;
  std::string basisLabel("bad_weight_flag");
  std::string detLabel("0");

  CoreAttributeSet xml_option_set;
  xml_option_set.add(basisLabel, "basis_name");
  xml_option_set.add(detLabel, "id");
  xml_option_set.add(orbitalset_name, "orbitalset");
  xml_option_set.add(spin_label, "group");
  xml_option_set.put(cur);

  std::string inverter_mode;
  std::string batched_flag;
  std::string offloadMode;
  int delayed_update_size(0);

  CoreAttributeSet detBlockAttrib;
  detBlockAttrib.add(delayed_update_size, "delayed_update_size");
  detBlockAttrib.add(inverter_mode, "inverter_mode", {"gpu", "host"});
  detBlockAttrib.add(batched_flag, "multi_walker", {"yes"});
  detBlockAttrib.add(offloadMode, "gpu", CPUOffloadVendorChooser::valid_options);
  detBlockAttrib.put(cur->parent);

  {
    int parsed_spin_index = det_channel_id;
    if (isdigit(spin_label[0]))
      parsed_spin_index = atoi(spin_label.c_str());
    else
      parsed_spin_index = target_species_set.speciesIndexOf(spin_label);
    if (parsed_spin_index < target_species_set.size() && parsed_spin_index != det_channel_id)
    {
      det_channel_id = parsed_spin_index;
      run_log() << "  Overwrite group = " << det_channel_id << std::endl;
    }
  }

  if (orbitalset_name.empty())
    orbitalset_name = detLabel;

  run_summary() << std::endl;
  run_summary() << "     LuDetValue" << std::endl;
  run_summary() << "     -----------" << std::endl;
  run_summary() << "      Name: " << detLabel << "   SpinChannel group: " << det_channel_id << "   SPO name: " << orbitalset_name
                << std::endl;
  run_summary() << std::endl;

  auto add_orbitalset_if_unique = [&](OrbitalSetList& unique_orbitalsets,
                                  const std::string& name) -> ORBITALSet& {
    auto it = std::find_if(unique_orbitalsets.begin(), unique_orbitalsets.end(),
                           [&](const std::unique_ptr<ORBITALSet>& orbitalset) { return orbitalset->displayName() == name; });
    if (it == unique_orbitalsets.end())
    {
      if (const ORBITALSet* psi = orbitalset_builder_factory_.getOrbitalSetByName(name); psi == nullptr)
      {
        std::ostringstream failure_message;
        failure_message << "A orbitalset named \"" << name
                << "\" cannot be found for constructing a Exponential determinant! Please check the xml input file!"
                << std::endl;
        throw UniformAbortError(failure_message.str());
      }
      else
      {
        unique_orbitalsets.emplace_back(psi->makeReplica());
        unique_orbitalsets.back()->validateState();
        return *unique_orbitalsets.back();
      }
    }
    return **it;
  };

  ORBITALSet& unique_orbital_set = add_orbitalset_if_unique(unique_orbitalsets, orbitalset_name);

  if (const auto group_particle_count = targetParticle.species_population(det_channel_id); unique_orbital_set.getOrbitalExtent() < group_particle_count)
  {
    std::ostringstream failure_message;
    failure_message << "The ORBITALSet " << unique_orbital_set.displayName() << " only has " << unique_orbital_set.getOrbitalExtent() << " orbitals "
            << "but this determinant needs at least " << group_particle_count << std::endl;
    throw UniformAbortError(failure_message.str());
  }

  const int groupStartIndex = targetParticle.first(det_channel_id);
  const int groupEnd  = targetParticle.last(det_channel_id);

  if (delayed_update_size < 0 || delayed_update_size > groupEnd - groupStartIndex)
  {
    std::ostringstream failure_message;
    failure_message << "FermionDeterminantAssembler::parseDeterminant delayed_update_size must be positive "
            << "and no larger than the electron count within a determinant!\n"
            << "Acceptable value [1," << groupEnd - groupStartIndex << "], "
            << "user input " + std::to_string(delayed_update_size);
    throw UniformAbortError(failure_message.str());
  }
  else if (delayed_update_size == 0)
  {
    if (groupEnd - groupStartIndex >= 192)
      delayed_update_size = 32;
    else
      delayed_update_size = 1;
    run_summary() << "      Setting delayed_update_size to default value " << delayed_update_size << std::endl;
  }

  if (delayed_update_size > 1)
    run_summary()
        << "      Using rank-" << delayed_update_size << " delayed update" << std::endl
        << "      See Y. Luo et al. J. Chem. Theory Comput. 21 12064 (2025) https://doi.org/10.1021/acs.jctc.5c01541"
        << std::endl;
  else
    run_summary() << "      Using rank-1 Sherman-Morrison Fahy update (SM1)" << std::endl
                  << "      See S. Fahy et al. Phys. Rev. B 42 3503 (1990) https://doi.org/10.1103/PhysRevB.42.3503"
                  << std::endl;

  std::unique_ptr<SlaterDeterminantBase> group_det_ptr;

  const InverterKind inverter_kind =
        (inverter_mode == "host") ? InverterKind::HOST_CPU : InverterKind::ON_DEVICE;
  if (inverter_kind == InverterKind::HOST_CPU)
  run_summary() << "      Table2D inversion running on host." << std::endl;

  run_summary() << "      Using walker batching." << std::endl;

  if (CPUOffloadVendorChooser::resolvePlatform(offloadMode) == BackendKind::CUDA)
  {
        run_summary() << "      Running on a GPU via CUDA acceleration and OmpSupport offload." << std::endl;
        group_det_ptr =
            std::make_unique<SlaterDeterminantBatched<BackendKind::CUDA, MCTraits::ValueType,
                                                     MCTraits::FullTypes::ValueType>>(unique_orbital_set, groupStartIndex, groupEnd,
                                                                                    delayed_update_size, inverter_kind);
  }
  else
  {
        if (CPUOffloadVendorChooser::resolvePlatform(offloadMode) == BackendKind::CPU)
          throw std::runtime_error("No pure CPU implementation of walker-walker_driver Exponential determinant.");
        run_summary() << "      Running OmpSupport offload code path on a GPU. " << std::endl;
        group_det_ptr =
            std::make_unique<SlaterDeterminantBatched<BackendKind::OPENMP_OFFLOAD, MCTraits::ValueType,
                                                     MCTraits::FullTypes::ValueType>>(unique_orbital_set, groupStartIndex, groupEnd,
                                                                                    delayed_update_size, inverter_kind);
  }

  run_log() << std::endl;
  run_log().flush();
  return group_det_ptr;
}

std::unique_ptr<PsiPart> FermionDeterminantAssembler::makeMultiDetTable(
    xmlNodePtr cur,
    ParticleSystem& target_particle_handle,
    OrbitalSetList&& orbital_clones,
    const bool spinor_flag,
    const std::string& multidet_method) const
{
  const size_t particleGroupTotal = targetParticle.species_total();

  std::vector<std::vector<size_t>> CoeffIndexMap(particleGroupTotal);
  auto CoeffIndexSorted_ptr = std::make_unique<std::vector<std::vector<size_t>>>(particleGroupTotal);
  auto& config_node_sorted(*CoeffIndexSorted_ptr);

  auto CoeffVec_ptr = std::make_unique<std::vector<ValueType>>();
  auto& C(*CoeffVec_ptr);

  bool coeffsOptimizable = false;
  std::vector<std::vector<det_config>> uniqueConfs(particleGroupTotal);
  std::vector<std::string> CoeffLabels;

  xmlNodePtr scanNode = cur->children, ConfigBlockNode = nullptr;
  while (scanNode != nullptr)
  {
    if (std::string(lowerTagName(scanNode)) == "expansion_list")
      ConfigBlockNode = scanNode;
    scanNode = scanNode->next;
  }

  std::unique_ptr<ConfigData> spin_adapted_ptr;
  {
    std::vector<int> particles_in_group(particleGroupTotal);
    for (size_t grp = 0; grp < particleGroupTotal; grp++)
      particles_in_group[grp] = targetParticle.species_population(grp);

    std::string DetFilePath(readAttrString(ConfigBlockNode, "href"));
    if (!DetFilePath.empty())
    {
      run_log() << "Found Multideterminants in H5 File" << std::endl;
      loadConfigListHdf(cur, uniqueConfs, CoeffIndexMap, CoeffLabels, C, coeffsOptimizable, particles_in_group);
    }
    else
      loadConfigList(cur, uniqueConfs, CoeffIndexMap, CoeffLabels, C, coeffsOptimizable, particles_in_group, spin_adapted_ptr);
  }

  const auto largestCoeffIter   = std::max_element(C.begin(), C.end(), [](ValueType const& lhs, ValueType const& rhs) {
    return std::norm(lhs) < std::norm(rhs);
  });
  const int reference_index = std::distance(C.begin(), largestCoeffIter);
  run_log() << "max CI amplitudes at det ordinal " << reference_index << " with value " << std::abs(C[reference_index]) << std::endl;

  assert(particleGroupTotal == orbital_clones.size());
  std::vector<std::vector<occ_config>> det_conf_lists(particleGroupTotal);
  for (size_t grp = 0; grp < particleGroupTotal; grp++)
  {
    const auto group_particle_count = targetParticle.species_population(grp);
    auto& list             = det_conf_lists[grp];
    list.resize(uniqueConfs[grp].size());
    for (size_t i = 0; i < list.size(); i++)
    {
      std::ostringstream failure_message;
      if (const auto orbital_space_total = uniqueConfs[grp][i].occupied_flags.size();
          orbital_space_total > orbital_clones[grp]->getOrbitalExtent())
        failure_message << "The unique determinant " << i << " needs at least " << orbital_space_total
                << " occupied and unoccupied single particle orbitals but ORBITALSet '" << orbital_clones[grp]->displayName()
                << "' only contains " << orbital_clones[grp]->getOrbitalExtent() << "." << std::endl;
      else
      {
        list[i].occupied_flags.resize(group_particle_count);
        int cnt = 0;
        for (size_t k = 0; k < orbital_space_total; k++)
          if (uniqueConfs[grp][i].occupied_flags[k])
            list[i].occupied_flags[cnt++] = k;
        if (cnt != group_particle_count)
          failure_message << "The unique determinant configuration " << i << " contains " << cnt
                  << " occupied orbitals not matching " << group_particle_count << " total_particle_count." << std::endl;
      }
      if (const std::string msg = failure_message.str(); msg.length())
        throw UniformAbortError("FermionDeterminantAssembler::makeMultiDetTable Issues found in the particle group " +
                                      std::to_string(grp) + " :\n" + msg);
    }
  }

  auto opt_vars_ptr     = std::make_unique<TunableParamSet>();
  auto& myParams(*opt_vars_ptr);
  bool HasOptParams    = false;
  bool Coeff_Optimizable = false;

  if (spin_adapted_ptr && spin_adapted_ptr->config_coeffs.size() == 1)
    coeffsOptimizable = false;

  if (coeffsOptimizable)
  {
    run_log() << "CI amplitudes are optimizable. \n";
    std::string resetCoeffFlag("no");
    CoreAttributeSet orbitalAttrib;
    orbitalAttrib.add(resetCoeffFlag, "reset_coeff");
    orbitalAttrib.put(cur);
    if (resetCoeffFlag == "yes")
    {
      if (spin_adapted_ptr)
        for (int i = 1; i < spin_adapted_ptr->config_coeffs.size(); i++)
          spin_adapted_ptr->config_coeffs[i] = 0;
      else
        for (int i = 1; i < C.size(); i++)
          C[i] = 0;
      run_log() << "CI amplitudes are reset. \n";
    }
    HasOptParams = Coeff_Optimizable = true;
    if (spin_adapted_ptr)
      for (int i = 1; i < spin_adapted_ptr->config_coeffs.size(); i++)
        myParams.insert(CoeffLabels[i], std::real(spin_adapted_ptr->config_coeffs[i]), true, optimize::LINEAR_COEFF);
    else
      for (int i = 1; i < C.size(); i++)
        myParams.insert(CoeffLabels[i], std::real(C[i]), true, optimize::LINEAR_COEFF);
  }
  else
  {
    run_log() << "CI amplitudes are not optimizable. \n";
    Coeff_Optimizable = false;
  }

  bool any_orbital_optimizable = false;
  for (size_t grp = 0; grp < particleGroupTotal; grp++)
  {
    if (orbital_clones[grp]->hasOptimizableOrbitals() == true)
    {
      any_orbital_optimizable = true;
      break;
    }
  }
  if (any_orbital_optimizable)
  {
    for (size_t grp = 0; grp < particleGroupTotal; grp++)
    {
      if (orbital_clones[grp]->hasOptimizableOrbitals() != true)
        RUN_ABORT("Optimizing the ORBITALSet of only only species is not supported!\n");
    }
    if (spin_adapted_ptr)
      RUN_ABORT("Currently, Using CSF is not available with MSJ Orbital Tuning!\n");

    for (size_t grp = 0; grp < particleGroupTotal; grp++)
      for (int i = 0; i < targetParticle.species_population(grp); i++)
      {
        if (uniqueConfs[grp][0].occupied_flags[i] != true)
          RUN_ABORT(
              "The Hartee Fock Reference Determinant must be the first in the Multi-ExpRadial expansion for the input!\n");
      }
    run_warning() << "Unrestricted Orbital Tuning will be performed. Spin symmetry is not guaranteed to be "
                     "preserved!\n";

    HasOptParams = true;
  }

  std::vector<std::unique_ptr<MultiDetExpansion>> spin_blocks;
  spin_blocks.reserve(particleGroupTotal);
  for (size_t grp = 0; grp < particleGroupTotal; grp++)
  {
    spin_blocks.emplace_back(std::make_unique<MultiDetExpansion>(std::move(orbital_clones[grp]), spinor_flag, targetParticle.first(grp),
                                                              targetParticle.species_population(grp)));
    spin_blocks[grp]->sortAndTabulateDets(CoeffIndexMap[grp][reference_index], det_conf_lists[grp], CoeffIndexMap[grp], config_node_sorted[grp]);
  }

  const bool precompute_enabled = (multidet_method == "precomputed_table_method");
  auto multidet_table             = std::make_unique<SlaterExpansionCached>(targetParticle, std::move(spin_blocks), precompute_enabled);
  multidet_table->initialize(std::move(CoeffIndexSorted_ptr), std::move(CoeffVec_ptr), std::move(opt_vars_ptr), std::move(spin_adapted_ptr),
                       HasOptParams, Coeff_Optimizable);

  multidet_table->defineOptParams();
  return multidet_table;
}

bool FermionDeterminantAssembler::loadConfigList(xmlNodePtr cur,
                                   std::vector<std::vector<det_config>>& uniqueConfs,
                                   std::vector<std::vector<size_t>>& CoeffIndexMap,
                                   std::vector<std::string>& CoeffLabels,
                                   std::vector<ValueType>& weights_tag,
                                   bool& coeffsOptimizable,
                                   const std::vector<int>& particles_in_group,
                                   std::unique_ptr<ConfigData>& spin_adapted_ptr) const
{
  bool result_ok = true;

  const int particleGroupTotal = uniqueConfs.size();
  for (int grp = 0; grp < particleGroupTotal; grp++)
  {
    uniqueConfs[grp].clear();
    CoeffIndexMap[grp].clear();
  }
  CoeffLabels.clear();
  weights_tag.clear();
  std::vector<std::vector<det_config>> groupConfLists(particleGroupTotal);
  std::string coeffTuningMode    = "no";
  WorkFloatType min_spacing      = 0.0;
  WorkFloatType zero_threshold = 0.0;
  CoreAttributeSet expansionAttrib;
  expansionAttrib.add(coeffTuningMode, "optimize");
  expansionAttrib.add(coeffTuningMode, "Optimize");
  expansionAttrib.put(cur);
  coeffsOptimizable         = (coeffTuningMode == "yes");
  xmlNodePtr expansionRoot = cur, ConfigBlockNode = nullptr;
  cur = expansionRoot->children;
  while (cur != NULL)
  {
    std::string cname(lowerTagName(cur));
    if (cname == "expansion_list")
    {
      ConfigBlockNode = cur;
      run_log() << "Found determinant list. \n";
    }
    cur = cur->next;
  }

  std::vector<size_t> NCs(particleGroupTotal);
  std::vector<size_t> NEs(particleGroupTotal);
  size_t determinant_state_total        = 0;
  size_t nconfigs          = 0;
  size_t entry_counter           = 0;
  std::string ExpansionKind   = "EXPANSION";
  std::string SortCriterion = "qchem_coeff";
  CoreAttributeSet orbitalAttrib;
  for (int grp = 0; grp < particleGroupTotal; grp++)
  {
    orbitalAttrib.add(NCs[grp], "nc" + std::to_string(grp));
    orbitalAttrib.add(NEs[grp], "ne" + std::to_string(grp));
  }
  if (particleGroupTotal == 2)
  {
    orbitalAttrib.add(NCs[0], "nca");
    orbitalAttrib.add(NCs[1], "ncb");
    orbitalAttrib.add(NEs[0], "nea");
    orbitalAttrib.add(NEs[1], "neb");
  }
  orbitalAttrib.add(nconfigs, "size");
  orbitalAttrib.add(determinant_state_total, "determinant_state_total");
  orbitalAttrib.add(ExpansionKind, "type");
  orbitalAttrib.add(min_spacing, "min_spacing");
  orbitalAttrib.add(zero_threshold, "zero_threshold");
  orbitalAttrib.add(zero_threshold, "zerocutoff");
  orbitalAttrib.add(SortCriterion, "sortby");
  orbitalAttrib.put(ConfigBlockNode);

  if (nconfigs == 0)
  {
    RUN_ABORT("size==0 in determinant list is not permitted. Use Slater determinant in this case.\n");
  }

  if (ExpansionKind == "CSF")
    spin_adapted_ptr = std::make_unique<ConfigData>();
  else if (ExpansionKind != "EXPANSION" && ExpansionKind != "Determinants")
  {
    RUN_ABORT("Only permitted type in determinant list is EXPANSION or CSF.\n");
  }

  if (zero_threshold > 0)
    run_log() << "  Initializing CI config_coeffs less than " << zero_threshold << " to zero." << std::endl;

  for (int grp = 0; grp < particleGroupTotal; grp++)
  {
    if (NEs[grp] == 0)
      NEs[grp] = particles_in_group[grp] - NCs[grp];
    else if (NEs[grp] != particles_in_group[grp] - NCs[grp])
      throw std::runtime_error("ne is not equal to n - nc for group " + std::to_string(grp));
  }

  cur = ConfigBlockNode->children;
  std::vector<det_config> placeholderConfs(particleGroupTotal);
  for (int grp = 0; grp < particleGroupTotal; grp++)
  {
    placeholderConfs[grp].occupied_flags.resize(NCs[grp] + determinant_state_total, false);
    for (size_t i = 0; i < NCs[grp] + NEs[grp]; i++)
      placeholderConfs[grp].occupied_flags[i] = true;
  }
  WorkFloatType sort_norm_sq = 0.0;
  WorkFloatType coeff_norm_sq    = 0.0;
  if (spin_adapted_ptr)
  {
    auto& SpinAdaptedCoeffs     = spin_adapted_ptr->config_coeffs;
    auto& DetCountsPerCoeff   = spin_adapted_ptr->terms_per_config;
    auto& SpinAdaptedExpansion = spin_adapted_ptr->term_weights;

    run_log() << "Reading CSFs." << std::endl;
    while (cur != NULL)
    {
      std::string cname(lowerTagName(cur));
      if (cname == "csf")
      {
        WorkFloatType excitationLevel, sort_coeff = 0.0;
        CoreAttributeSet entryAttrib;
        std::string tag, OccupationText;
        WorkFloatType real_coeff = 0.0, imag_coeff = 0.0;
        entryAttrib.add(real_coeff, "weights_tag");
        entryAttrib.add(real_coeff, "coeff_real");
        entryAttrib.add(imag_coeff, "coeff_imag");
        entryAttrib.add(sort_coeff, "qchem_coeff");
        entryAttrib.add(tag, "id");
        entryAttrib.add(OccupationText, "occ");
        entryAttrib.add(excitationLevel, "excitationLevel");
        entryAttrib.put(cur);

        if (sort_coeff == 0.0)
          sort_coeff = real_coeff;

        ValueType ci = ciCoefficient<ValueType>(real_coeff, imag_coeff);
        if (((std::abs(sort_coeff) < min_spacing) && (SortCriterion == "qchem_coeff")) ||
            ((SortCriterion == "excitationLevel") && (excitationLevel > min_spacing)) || ((SortCriterion == "weights_tag") && (std::abs(ci) < min_spacing)))
        {
          cur = cur->next;
          entry_counter++;
          continue;
        }
        entry_counter++;
        if (std::abs(sort_coeff) < zero_threshold)
          ci = 0.0;
        SpinAdaptedCoeffs.push_back(ci);
        sort_norm_sq += sort_coeff * sort_coeff;
        DetCountsPerCoeff.push_back(0);
        CoeffLabels.push_back(tag);
        xmlNodePtr csf = cur->children;
        while (csf != NULL)
        {
          std::string csf_child_name(lowerTagName(csf));
          if (csf_child_name == "det")
          {
            std::vector<std::string> occ_strings(particleGroupTotal);
            std::string det_label;
            WorkFloatType mode_weight = 0.0;
            CoreAttributeSet detNodeAttrib;
            detNodeAttrib.add(det_label, "id");
            detNodeAttrib.add(mode_weight, "weights_tag");
            addOccupationAttributes(detNodeAttrib, occ_strings);
            detNodeAttrib.put(csf);
            for (int grp = 0; grp < particleGroupTotal; grp++)
            {
              size_t nq = 0;
              if (occ_strings[grp].size() < determinant_state_total)
              {
                std::cerr << "occ" << grp << ": " << occ_strings[grp] << std::endl;
                RUN_ABORT("Found incorrect group" + std::to_string(grp) + " determinant label. size < nc+determinant_state_total");
              }
              for (size_t i = 0; i < determinant_state_total; i++)
              {
                if (occ_strings[grp][i] != '0' && occ_strings[grp][i] != '1')
                {
                  std::cerr << occ_strings[grp] << std::endl;
                  RUN_ABORT("Found incorrect determinant label.");
                }
                if (occ_strings[grp][i] == '1')
                  nq++;
              }
              if (nq != NEs[grp])
              {
                std::cerr << "occ" << grp << ": " << occ_strings[grp] << std::endl;
                RUN_ABORT("Found incorrect group" + std::to_string(grp) + " determinant label. num_occ != nc+ne");
              }
            }
            DetCountsPerCoeff.back()++;
            SpinAdaptedExpansion.push_back(mode_weight);
            weights_tag.push_back(mode_weight * ci);
            for (int grp = 0; grp < particleGroupTotal; grp++)
            {
              groupConfLists[grp].push_back(placeholderConfs[grp]);
              for (size_t i = 0; i < NCs[grp]; i++)
                groupConfLists[grp].back().occupied_flags[i] = true;
              for (size_t i = NCs[grp]; i < NCs[grp] + determinant_state_total; i++)
                groupConfLists[grp].back().occupied_flags[i] = (occ_strings[grp][i - NCs[grp]] == '1');
            }
          }
          csf = csf->next;
        }
        if (DetCountsPerCoeff.back() == 0)
        {
          RUN_ABORT("Found empty CSF (no det blocks).");
        }
      }
      cur = cur->next;
    }
    if (entry_counter != nconfigs)
    {
      std::cerr << "count, nconfigs: " << entry_counter << "  " << nconfigs << std::endl;
      RUN_ABORT("Problems reading determinant ci_configurations. Found a number of determinants inconsistent with xml "
                "file size parameter.\n");
    }

    for (int grp = 0; grp < particleGroupTotal; grp++)
      CoeffIndexMap[grp].resize(weights_tag.size());
    run_log() << "Found " << weights_tag.size() << " terms in the MSD expansion.\n";
    WorkFloatType coeff_norm_sq = 0.0;
    for (size_t i = 0; i < weights_tag.size(); i++)
      coeff_norm_sq += std::abs(weights_tag[i] * weights_tag[i]);
    run_log() << "Norm of ci vector (sum of ci^2): " << coeff_norm_sq << std::endl;
    run_log() << "Norm of qchem ci vector (sum of qchem_ci^2): " << sort_norm_sq << std::endl;
    for (int grp = 0; grp < particleGroupTotal; grp++)
    {
      for (size_t i = 0; i < groupConfLists[grp].size(); i++)
      {
        auto found = false;
        int k      = -1;
        for (size_t j = 0; j < uniqueConfs[grp].size(); j++)
        {
          if (groupConfLists[grp][i] == uniqueConfs[grp][j])
          {
            found = true;
            k     = j;
            break;
          }
        }
        if (found)
        {
          CoeffIndexMap[grp][i] = k;
        }
        else
        {
          uniqueConfs[grp].push_back(groupConfLists[grp][i]);
          CoeffIndexMap[grp][i] = uniqueConfs[grp].size() - 1;
        }
      }
    }
  }
  else
  {
    run_log() << "Reading CI expansion." << std::endl;

    std::vector<int> groupCounts(particleGroupTotal, 0);
    std::vector<std::unordered_map<std::string, int>> OccIndexMaps(particleGroupTotal);
    while (cur != NULL)
    {
      std::string cname(lowerTagName(cur));
      if (cname == "configuration" || cname == "ci")
      {
        WorkFloatType sort_coeff = 0.0;
        std::vector<std::string> occ_strings(particleGroupTotal);
        std::string tag;
        CoreAttributeSet entryAttrib;
        WorkFloatType real_coeff = 0.0, imag_coeff = 0.0;
        entryAttrib.add(real_coeff, "weights_tag");
        entryAttrib.add(real_coeff, "coeff_real");
        entryAttrib.add(imag_coeff, "coeff_imag");
        entryAttrib.add(sort_coeff, "qchem_coeff");
        addOccupationAttributes(entryAttrib, occ_strings);
        entryAttrib.add(tag, "id");
        entryAttrib.put(cur);

        ValueType ci = ciCoefficient<ValueType>(real_coeff, imag_coeff);

        if (std::abs(ci) < min_spacing)
        {
          cur = cur->next;
          continue;
        }

        for (int grp = 0; grp < particleGroupTotal; grp++)
        {
          for (size_t i = 0; i < determinant_state_total; i++)
          {
            if (occ_strings[grp][i] != '0' && occ_strings[grp][i] != '1')
            {
              std::cerr << occ_strings[grp] << std::endl;
              RUN_ABORT("Found incorrect determinant label for group " + std::to_string(grp));
            }
          }
          if (occ_strings[grp].size() < determinant_state_total)
          {
            std::cerr << "occ" << grp << ": " << occ_strings[grp] << std::endl;
            RUN_ABORT("Found incorrect group" + std::to_string(grp) + " determinant label. size < nc+determinant_state_total");
          }
        }

        weights_tag.push_back(ci);
        CoeffLabels.push_back(tag);

        for (int grp = 0; grp < particleGroupTotal; grp++)
        {
          std::unordered_map<std::string, int>::const_iterator got = OccIndexMaps[grp].find(occ_strings[grp]);
          if (!(got == OccIndexMaps[grp].end())) {
            CoeffIndexMap[grp].push_back(got->second);
          } else {
            uniqueConfs[grp].push_back(placeholderConfs[grp]);
            uniqueConfs[grp].back().load_occ_string(occ_strings[grp]);
            CoeffIndexMap[grp].push_back(groupCounts[grp]);
            OccIndexMaps[grp].insert(std::pair<std::string, int>(occ_strings[grp], groupCounts[grp]));
            groupCounts[grp]++;
          }
        }

        entry_counter++;
        sort_norm_sq += sort_coeff * sort_coeff;
        coeff_norm_sq += std::abs(ci * ci);
      }
      cur = cur->next;
    }

    run_log() << "Found " << weights_tag.size() << " terms in the MSD expansion.\n";

    if (weights_tag.size() == 0)
      throw std::runtime_error(
          "MSD expansion is empty with either zero determinants input or remaining after cutoff applied.");

    run_log() << "Norm of ci vector (sum of ci^2): " << coeff_norm_sq << std::endl;
    run_log() << "Norm of qchem ci vector (sum of qchem_ci^2): " << sort_norm_sq << std::endl;

  }

  for (auto grp = 0; grp < particleGroupTotal; grp++)
    run_log() << "Found " << uniqueConfs[grp].size() << " unique group " << grp << " determinants.\n";

  return result_ok;
}

bool FermionDeterminantAssembler::loadConfigListHdf(xmlNodePtr cur,
                                     std::vector<std::vector<det_config>>& uniqueConfs,
                                     std::vector<std::vector<size_t>>& CoeffIndexMap,
                                     std::vector<std::string>& CoeffLabels,
                                     std::vector<ValueType>& weights_tag,
                                     bool& coeffsOptimizable,
                                     const std::vector<int>& particles_in_group) const
{
  auto result_ok = true;
  int excitation_limit(0);
  const int particleGroupTotal = uniqueConfs.size();
  for (int grp = 0; grp < particleGroupTotal; grp++)
  {
    uniqueConfs[grp].clear();
    CoeffIndexMap[grp].clear();
  }
  CoeffLabels.clear();
  weights_tag.clear();
  std::string OptCoeffPath("");
  std::vector<std::vector<det_config>> groupConfLists(particleGroupTotal);
  std::vector<ValueType> ConfigExpansionWeights;
  std::vector<std::string> ConfigLabels;
  std::string coeffTuningMode = "no";
  WorkFloatType min_spacing   = 0.0;
  CoreAttributeSet expansionAttrib;
  expansionAttrib.add(coeffTuningMode, "optimize");
  expansionAttrib.put(cur);
  coeffsOptimizable         = (coeffTuningMode == "yes");
  xmlNodePtr expansionRoot = cur, ConfigBlockNode = nullptr;
  std::string multidetFilePath;
  cur = expansionRoot->children;
  while (cur != NULL)
  {
    std::string cname(lowerTagName(cur));
    if (cname == "expansion_list")
    {
      ConfigBlockNode = cur;
      run_log() << "Found determinant list. \n";
    }
    cur = cur->next;
  }

  run_log() << "  H5 code path implicitly assumes NC0 = NC1 = ...  = 0" << std::endl;
  for (int grp = 0; grp < particleGroupTotal; grp++)
    run_log() << "NE" << grp << " = " << particles_in_group[grp] << ", ";
  run_log() << std::endl;
  size_t determinant_state_total = 0;
  size_t nconfigs   = 0;
  size_t File_det_count, File_state_count;
  const unsigned word_bits = 64;
  static_assert(word_bits == sizeof(uint64_t) * 8, "Must be 64 bit fixed width integer");
  int Word_count;
  std::string ExpansionKind = "EXPANSION";
  ValueType coeff_norm_sq     = 0.0;
  CoreAttributeSet orbitalAttrib;
  orbitalAttrib.add(nconfigs, "size");
  orbitalAttrib.add(ExpansionKind, "type");
  orbitalAttrib.add(determinant_state_total, "determinant_state_total");
  orbitalAttrib.add(excitation_limit, "excitation_order");
  orbitalAttrib.add(min_spacing, "min_spacing");
  orbitalAttrib.add(multidetFilePath, "href");
  orbitalAttrib.add(OptCoeffPath, "opt_coeffs");
  orbitalAttrib.put(ConfigBlockNode);
  if (nconfigs == 0)
  {
    RUN_ABORT("size==0 in determinant list is not permitted. Use Slater determinant in this case.\n");
  }
  if (ExpansionKind != "EXPANSION" && ExpansionKind != "Determinants")
    RUN_ABORT("Reading from HDF5 is only enabled for CI EXPANSION. Must be accessed through (type=\"EXPANSION\") or "
              "(type=\"Determinants\") .\n");
  run_log() << "Reading CI expansion from HDF5:" << multidetFilePath << std::endl;

  h5io_store hin;
  if (!hin.open(multidetFilePath.c_str(), H5F_ACC_RDONLY))
  {
    std::cerr << "Could not open H5 file" << std::endl;
    abort();
  }


  hin.push("IsMultiDeterminant", false);

  hin.read(File_det_count, "NbDeterminants");
  if (nconfigs != File_det_count)
  {
    std::cerr << "Number of determinants in H5 file (" << File_det_count << ") different from number of determinants in XML ("
              << nconfigs << ")" << std::endl;
    abort();
  }

  hin.read(File_state_count, "det_state_count");
  if (determinant_state_total == 0)
    determinant_state_total = File_state_count;
  else if (determinant_state_total != File_state_count)
  {
    std::cerr << "Number of orbital_info_store/orbitals in H5 file (" << File_state_count
              << ") different from number of orbital_info_store/orbitals in XML (" << determinant_state_total << ")" << std::endl;
    abort();
  }

  hin.read(Word_count, "NbBits");
  ConfigExpansionWeights.resize(nconfigs);
  ConfigLabels.resize(nconfigs);

  loadCoeffs(hin, ConfigExpansionWeights, nconfigs, excitation_limit);

  if (OptCoeffPath != "")
  {
    int OptCoeffCount = 0;
    std::vector<ValueType> OptCoeffs;
    h5io_store opt_coeff_reader;
    if (!opt_coeff_reader.open(OptCoeffPath.c_str(), H5F_ACC_RDONLY))
    {
      std::cerr << "Could not open H5 file containing Optimized Coefficients" << std::endl;
      abort();
    }

    opt_coeff_reader.push("IsMultiDeterminant", false);

    opt_coeff_reader.read(OptCoeffCount, "NbDeterminants");
    OptCoeffs.resize(OptCoeffCount);

    loadCoeffs(opt_coeff_reader, OptCoeffs, nconfigs, excitation_limit);

    opt_coeff_reader.close();

    for (int i = 0; i < OptCoeffCount; i++)
      ConfigExpansionWeights[i + 1] = OptCoeffs[i];

    run_log() << "The first " << OptCoeffCount
              << " Optimized amplitudes were substituted to the original set of amplitudes." << std::endl;
  }

  std::vector<Table2D<uint64_t>> bit_tables;
  for (int grp = 0; grp < particleGroupTotal; grp++)
  {
    Table2D<uint64_t> tmp(nconfigs, Word_count);
    bit_tables.push_back(tmp);
    std::string coeff_text;

    std::string dataset_key = "CI_" + std::to_string(grp);
    if (!hin.has_dataset(dataset_key))
    {
      if (grp == 0)
        dataset_key = "CI_UpStrings";
      else if (grp == 1)
        dataset_key = "CI_DownStrings";
    }

    if (!hin.has_dataset_of_type<uint64_t>(dataset_key))
    {
      if (hin.has_dataset_of_type<int64_t>(dataset_key))
        RUN_ABORT(
            "MCSIM expects the HDF5 CI vectors to be stored as unsigned 64 bit integers. This HDF5 uses signed 64 "
            "bit integers. The determinants_tools.py script can transform this file using the 'transform' flag.");
      RUN_ABORT("Unknown HDF5 CI format");
    }

    if (!hin.loadValue(bit_tables[grp], dataset_key))
      throw std::runtime_error("Unknown HDF5 CI format");
  }

  std::vector<std::string> BitOccStrings(particleGroupTotal);
  std::vector<det_config> placeholderConfs(particleGroupTotal);
  for (int grp = 0; grp < particleGroupTotal; grp++)
  {
    BitOccStrings[grp].resize(determinant_state_total);
    placeholderConfs[grp].occupied_flags.resize(determinant_state_total, false);
    for (size_t i = 0; i < determinant_state_total; i++)
      placeholderConfs[grp].occupied_flags[i] = true;
  }

  hin.close();
  run_log() << " Done reading " << nconfigs << " CIs from H5!" << std::endl;

  std::vector<int> groupCounts(particleGroupTotal, 0);
  std::vector<std::unordered_map<std::string, int>> OccIndexMaps(particleGroupTotal);

  run_log() << " Sorting unique CIs" << std::endl;
  for (int ni = 0; ni < nconfigs; ni++)
  {
    if (std::abs(ConfigExpansionWeights[ni]) < min_spacing)
      continue;

    int j = 0;
    for (int k = 0; k < Word_count; k++)
    {
      std::vector<std::bitset<word_bits>> a2s(particleGroupTotal);
      for (int grp = 0; grp < particleGroupTotal; grp++)
      {
        uint64_t a = bit_tables[grp][ni][k];
        a2s[grp]   = a;
      }

      for (int i = 0; i < word_bits; i++)
      {
        if (j < determinant_state_total)
        {
          for (int grp = 0; grp < particleGroupTotal; grp++)
            BitOccStrings[grp][j] = a2s[grp][i] ? '1' : '0';
          j++;
        }
      }
    }
    weights_tag.push_back(ConfigExpansionWeights[ni]);
    std::ostringstream coeff_label_stream;
    coeff_label_stream << "CIcoeff_" << ni;
    CoeffLabels.push_back(coeff_label_stream.str());

    for (int grp = 0; grp < particleGroupTotal; grp++)
    {
      std::unordered_map<std::string, int>::const_iterator got = OccIndexMaps[grp].find(BitOccStrings[grp]);

      if (!(got == OccIndexMaps[grp].end())) {
        CoeffIndexMap[grp].push_back(got->second);
      } else {
        uniqueConfs[grp].push_back(placeholderConfs[grp]);
        uniqueConfs[grp].back().load_occ_string(BitOccStrings[grp]);
        CoeffIndexMap[grp].push_back(groupCounts[grp]);
        OccIndexMaps[grp].insert(std::pair<std::string, int>(BitOccStrings[grp], groupCounts[grp]));
        groupCounts[grp]++;
      }
    }
    coeff_norm_sq += ConfigExpansionWeights[ni] * ConfigExpansionWeights[ni];
  }

  run_log() << " Done Sorting unique CIs" << std::endl;
  run_log() << "Found " << weights_tag.size() << " terms in the MSD expansion.\n";
  if (weights_tag.size() == 0)
    throw std::runtime_error(
        "MSD expansion is empty with either zero determinants input or remaining after cutoff applied.");

  run_log() << "Norm of ci vector (sum of ci^2): " << coeff_norm_sq << std::endl;

  for (auto grp = 0; grp < particleGroupTotal; grp++)
    run_log() << "Found " << uniqueConfs[grp].size() << " unique group " << grp << " determinants.\n";

  return result_ok;
}
}
