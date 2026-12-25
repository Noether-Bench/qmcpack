

#include "LinearComboOrbitalBuilder.h"
#include <PlatformChooser.hpp>
#include "CoreData/AttributeCollection.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "QuinticSplineBatch.h"
#include "MathKernels/Angular/CartesianHarmonics.h"
#include "MathKernels/Angular/SphHarmTensor.h"
#include "CenterOrbitalSet.h"
#include "SoaAtomCenteredBasisSet.h"
#include "LinearComboOrbitalSet.h"
#include "AtomBasisBuilder.h"
#include "RadialFunctorBatch.h"
#if !defined(MC_COMPLEX)
#include "CuspCorrectedOrbitalSet.h"
#include "KinkRepairConstruction.h"
#endif
#include "hdf/h5io_store.h"
#include "Transport/CollectiveOps.h"
#include "Transport/UniformAbortError.h"
#include "MiscTools/TraceScopeLog.h"
#include "CPU/math.hpp"

#include <array>

namespace simlib
{
template<typename T, typename ORBVAL, int ROT, int SH>
struct basis_kind_traits
{};

template<typename T, typename ORBVAL>
struct basis_kind_traits<T, ORBVAL, 0, 0>
{
  using radial_spline_type  = QuinticSplineBatch<T>;
  using angular_tensor_type = CartesianHarmonics<T>;
  using atom_set_type      = CenterOrbitalSet<radial_spline_type, angular_tensor_type>;
  using localized_set_type   = SoaAtomCenteredBasisSet<atom_set_type, ORBVAL>;
};

template<typename T, typename ORBVAL>
struct basis_kind_traits<T, ORBVAL, 0, 1>
{
  using radial_spline_type  = QuinticSplineBatch<T>;
  using angular_tensor_type = SphHarmTensor<T>;
  using atom_set_type      = CenterOrbitalSet<radial_spline_type, angular_tensor_type>;
  using localized_set_type   = SoaAtomCenteredBasisSet<atom_set_type, ORBVAL>;
};

template<typename T, typename ORBVAL>
struct basis_kind_traits<T, ORBVAL, 1, 0>
{
  using radial_spline_type  = RadialFunctorBatch<SqExpContraction<T>>;
  using angular_tensor_type = CartesianHarmonics<T>;
  using atom_set_type      = CenterOrbitalSet<radial_spline_type, angular_tensor_type>;
  using localized_set_type   = SoaAtomCenteredBasisSet<atom_set_type, ORBVAL>;
};

template<typename T, typename ORBVAL>
struct basis_kind_traits<T, ORBVAL, 1, 1>
{
  using radial_spline_type  = RadialFunctorBatch<SqExpContraction<T>>;
  using angular_tensor_type = SphHarmTensor<T>;
  using atom_set_type      = CenterOrbitalSet<radial_spline_type, angular_tensor_type>;
  using localized_set_type   = SoaAtomCenteredBasisSet<atom_set_type, ORBVAL>;
};

template<typename T, typename ORBVAL>
struct basis_kind_traits<T, ORBVAL, 2, 1>
{
  using radial_spline_type  = RadialFunctorBatch<ExpLinearCombo<T>>;
  using angular_tensor_type = SphHarmTensor<T>;
  using atom_set_type      = CenterOrbitalSet<radial_spline_type, angular_tensor_type>;
  using localized_set_type   = SoaAtomCenteredBasisSet<atom_set_type, ORBVAL>;
};

template<typename T, typename ORBVAL>
struct basis_kind_traits<T, ORBVAL, 2, 0>
{
  using radial_spline_type  = RadialFunctorBatch<ExpLinearCombo<T>>;
  using angular_tensor_type = CartesianHarmonics<T>;
  using atom_set_type      = CenterOrbitalSet<radial_spline_type, angular_tensor_type>;
  using localized_set_type   = SoaAtomCenteredBasisSet<atom_set_type, ORBVAL>;
};


inline bool is_same(const xmlChar* a, const char* b) { return !strcmp((const char*)a, b); }

using BuilderBasis_t = LinearComboOrbitalSet::localized_set_type;

LinearComboOrbitalBuilder::LinearComboOrbitalBuilder(ParticleSystem& els, ParticleSystem& ion_pset_ptr, MpiContext& comm, xmlNodePtr cur)
    : OrbitalSetBuilder("ATOMIC_ORBITAL", comm, "LinearComboOrbitalBuilder"),
      targetParticle(els),
      sourceParticle(ion_pset_ptr),
      archive_path(""),
      BoundaryTwist(0.0),
      needsCuspFix(false)
{
  ScopeTracer PRE(impl_type_name_, "buildBasisFromXmlNode");

  std::string cuspOption("no");
  CoreAttributeSet xml_option_set;
  xml_option_set.add(cuspOption, "cuspFix");
  xml_option_set.add(archive_path, "href");
  xml_option_set.add(PeriodicCopies, "PeriodicImages");
  xml_option_set.add(BoundaryTwist, "k_twist");
  xml_option_set.add(offloadMode, "gpu", CPUOffloadChooser::valid_options);
  xml_option_set.put(cur);

  if (cuspOption == "yes")
    needsCuspFix = true;
  ComputeImageShiftsAndPhases(BoundaryTwist, ImagePhases, ImageShifts);


  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "basis_name")
    {
      std::string raw_basis_label(readAttrString(xml_element_node, "name"));
      std::string basis_key(raw_basis_label.empty() ? "AtomicBasis" : raw_basis_label);
      if (basis_registry_.find(basis_key) != basis_registry_.end())
      {
        std::ostringstream failure_message;
        failure_message << "Cannot create basis set " << basis_key << " which already exists." << std::endl;
        throw std::runtime_error(failure_message.str());
      }
      if (archive_path != "")
        basis_registry_[basis_key] = readBasisFromH5(xml_element_node);
      else
        basis_registry_[basis_key] = parseBasisFromXml(xml_element_node, cur);
    }
  });

  if (basis_registry_.size() == 0 && archive_path != "")
  {
    run_warning() << "!!!!!!! Deprecated input style: missing basis set node. "
                  << "ATOMIC_ORBITAL needs an explicit basis set XML node. "
                  << "Fallback on loading an implicit one." << std::endl;
    basis_registry_["AtomicBasis"] = readBasisFromH5(cur);
  }

  if (basis_registry_.size() == 0)
    throw UniformAbortError("No basis set found in the XML input!");
}

LinearComboOrbitalBuilder::~LinearComboOrbitalBuilder()
{
}

template<int I, int J>
std::unique_ptr<LinearComboOrbitalBuilder::BuilderBasis_t> LinearComboOrbitalBuilder::buildBasisFromXmlNode(xmlNodePtr cur) const
{
  ScopeTracer PRE(impl_type_name_, "buildBasisFromXmlNode(xmlNodePtr)");

  using atom_set_type    = typename basis_kind_traits<WorkFloatType, ValueType, I, J>::atom_set_type;
  using localized_set_type = typename basis_kind_traits<WorkFloatType, ValueType, I, J>::localized_set_type;

  auto builtBasis = std::make_unique<localized_set_type>(sourceParticle, targetParticle);

  std::vector<std::string> built_element_types;

  cur = cur->xmlChildrenNode;
  while (cur != NULL)
  {
    std::string cname((const char*)(cur->name));

    if (cname == "centerBasis")
    {
      std::string chemicalSymbol;
      std::string sph;
      CoreAttributeSet att;
      att.add(chemicalSymbol, "chemicalSymbol");
      att.put(cur);

      if (chemicalSymbol.empty())
        PRE.error("Missing chemicalSymbol attribute of centerBasis.", true);

      auto it = std::find(built_element_types.begin(), built_element_types.end(), chemicalSymbol);
      if (it == built_element_types.end())
      {
        int elementSpeciesId = sourceParticle.speciesRegistry().speciesIndexOf(chemicalSymbol);
        if (elementSpeciesId == sourceParticle.speciesRegistry().size())
          throw UniformAbortError("ElementSymbol " + chemicalSymbol + " not found.");

        AtomBasisBuilder<atom_set_type> any(chemicalSymbol, mpiContext);
        any.put(cur);
        auto atomBasis = any.makeAtomSet(cur);
        if (atomBasis)
        {
          builtBasis->add(elementSpeciesId, std::move(atomBasis));
        }
        built_element_types.push_back(chemicalSymbol);
      }
    }
    cur = cur->next;
  }
  builtBasis->setAoBasisSize(-1);
  builtBasis->setImageParams(PeriodicCopies, BoundaryTwist, ImagePhases, ImageShifts);
  return builtBasis;
}

template<int I, int J>
std::unique_ptr<LinearComboOrbitalBuilder::BuilderBasis_t> LinearComboOrbitalBuilder::buildBasisFromH5() const
{
  ScopeTracer PRE(impl_type_name_, "buildBasisFromH5(xmlNodePtr)");

  using atom_set_type    = typename basis_kind_traits<WorkFloatType, ValueType, I, J>::atom_set_type;
  using localized_set_type = typename basis_kind_traits<WorkFloatType, ValueType, I, J>::localized_set_type;

  auto builtBasis = std::make_unique<localized_set_type>(sourceParticle, targetParticle);

  std::vector<std::string> built_element_types;

  int SavedBasisCount(0);
  std::string basis_set_label;

  run_log() << "Reading BasisSet from HDF5 file:" << archive_path << std::endl;

  h5io_store hin;
  if (mpiContext.rank() == 0)
  {
    if (!hin.open(archive_path, H5F_ACC_RDONLY))
      PRE.error("Could not open H5 file", true);

    hin.push("basis_name", false);

    hin.read(SavedBasisCount, "NbSpecies");
  }

  mpiContext.broadcastFromRoot(SavedBasisCount);
  if (SavedBasisCount < 1)
    PRE.error("Missing chemicalSymbol attribute of centerBasis.", true);

  if (SavedBasisCount > sourceParticle.speciesRegistry().size())
    throw UniformAbortError("Number of elements in the HDF5 basis set (" + std::to_string(SavedBasisCount) +
                                  ") is more than the number of species (" +
                                  std::to_string(sourceParticle.speciesRegistry().size()) + ") in the particle set.");

  for (int i = 0; i < SavedBasisCount; i++)
  {
    std::string chemicalSymbol, dataset;
    std::stringstream nameBuilder;
    std::string group_prefix = "centerBasis", basis_group_name;
    nameBuilder << group_prefix << i;
    basis_group_name = nameBuilder.str();

    if (mpiContext.rank() == 0)
    {
      hin.push(basis_group_name.c_str(), false);

      if (!hin.loadValue(basis_set_label, "name"))
        PRE.error("Could not find name of  basis set group in H5; Probably Corrupt H5 file", true);
      if (!hin.loadValue(chemicalSymbol, "chemicalSymbol"))
        PRE.error("Could not read chemicalSymbol in H5; Probably Corrupt H5 file", true);
    }
    mpiContext.broadcastFromRoot(basis_set_label);
    mpiContext.broadcastFromRoot(chemicalSymbol);

    auto it = std::find(built_element_types.begin(), built_element_types.end(), chemicalSymbol);
    if (it == built_element_types.end())
    {
      int elementSpeciesId = sourceParticle.speciesRegistry().speciesIndexOf(chemicalSymbol);
      if (elementSpeciesId == sourceParticle.speciesRegistry().size())
        throw UniformAbortError("ElementSymbol " + chemicalSymbol + " not found.");

      AtomBasisBuilder<atom_set_type> any(chemicalSymbol, mpiContext);
      any.loadCenterH5(hin);
      auto atomBasis = any.makeAtomSetH5(hin);
      if (atomBasis)
      {
        builtBasis->add(elementSpeciesId, std::move(atomBasis));
      }
      built_element_types.push_back(chemicalSymbol);
    }

    if (mpiContext.rank() == 0)
      hin.pop();
  }

  if (mpiContext.rank() == 0)
  {
    hin.pop();
    hin.close();
  }
  builtBasis->setAoBasisSize(-1);
  builtBasis->setImageParams(PeriodicCopies, BoundaryTwist, ImagePhases, ImageShifts);
  return builtBasis;
}

std::unique_ptr<ORBITALSet> LinearComboOrbitalBuilder::createOrbitalSetFromXML(xmlNodePtr cur)
{
  ScopeTracer PRE(impl_type_name_, "createSPO(xmlNodePtr)");
  std::string orbital_name(""), cusp_info_path(""), optimize("no");
  std::string basis_key("AtomicBasis");
  size_t orbitals_in_set(0);
  CoreAttributeSet orbitalAttrib;
  orbitalAttrib.add(orbital_name, "name");
  orbitalAttrib.add(orbital_name, "id");
  orbitalAttrib.add(cusp_info_path, "cuspTable");
  orbitalAttrib.add(basis_key, "basis_name");
  orbitalAttrib.add(orbitals_in_set, "size");
  orbitalAttrib.add(orbitals_in_set, "orbitals", {}, TagPolicy::RETIRED);
  orbitalAttrib.put(cur);

  const bool offloadActive = CPUOffloadChooser::resolvePlatform(offloadMode) == BackendKind::OPENMP_OFFLOAD;

  bool identity = true;
  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname.find("weights_tag") < cname.size() || cname == "run_option" || cname == "Var")
      identity = false;
  });

  std::unique_ptr<BuilderBasis_t> basisPtr;
  if (basis_registry_.find(basis_key) == basis_registry_.end())
    throw UniformAbortError("basis_name \"" + basis_key + "\" cannot be found\n");
  else
    basisPtr.reset(basis_registry_[basis_key]->makeReplica());

  if (orbitals_in_set == 0)
    orbitals_in_set = basisPtr->getBasisCount();

  std::unique_ptr<ORBITALSet> orbitalset;
  if (needsCuspFix)
  {
#if defined(MC_COMPLEX)
    throw UniformAbortError(
        "LinearComboOrbitalBuilder::createOrbitalSetFromXML cusp correction is not supported on complex ATOMIC_ORBITAL.");
#else
    run_summary() << "        Using cusp correction." << std::endl;
    if (offloadActive)
      run_warning() << "    ATOMIC_ORBITAL with cusp correction doesn't support OmpSupport offload. Running on CPU." << std::endl;
    auto cuspSet = std::make_unique<CuspCorrectedOrbitalSet>(orbital_name, std::move(basisPtr), orbitals_in_set, identity,
                                                              sourceParticle, targetParticle);
    if (!identity)
      loadOrbitalCoeffs(cuspSet->linCombSet, cur);
    orbitalset = std::move(cuspSet);
#endif
  }
  else
  {
    if (offloadActive)
      run_summary() << "    Running OmpSupport offload code path." << std::endl;
    else
      run_summary() << "    Running on CPU." << std::endl;
    auto plainSet = std::make_unique<LinearComboOrbitalSet>(orbital_name, std::move(basisPtr), orbitals_in_set, identity, offloadActive);
    if (!identity)
      loadOrbitalCoeffs(*plainSet, cur);
    orbitalset = std::move(plainSet);
  }

#if !defined(MC_COMPLEX)
  if (needsCuspFix)
  {
    ParticleSystem tmp_targetParticle(targetParticle);
    tmp_targetParticle.update();

    const int center_count = sourceParticle.particleCount();
    auto& cuspSet            = dynamic_cast<CuspCorrectedOrbitalSet&>(*orbitalset);

    const int orbital_set_total = cuspSet.getOrbitalExtent();
    Table2D<KinkRepairParameters> info(center_count, orbital_set_total);

    if (cusp_info_path.empty())
      cusp_info_path = orbital_name + ".cuspTable.xml";

    bool file_exists(mpiContext.rank() == 0 && std::ifstream(cusp_info_path).good());
    mpiContext.broadcastFromRoot(file_exists);
    run_log() << "  Cusp correction file " << cusp_info_path << (file_exists ? " exits." : " doesn't exist.") << std::endl;

    if (file_exists)
    {
      bool valid = 0;
      if (mpiContext.rank() == 0)
        valid = readKinkInfo(cusp_info_path, orbital_name, orbital_set_total, info);
      mpiContext.broadcastFromRoot(valid);
      if (!valid)
        throw UniformAbortError("Invalid cusp correction file " + cusp_info_path);
    }
    else
    {
      generateKinkInfo(info, tmp_targetParticle, sourceParticle, cuspSet.linCombSet, orbital_name, mpiContext);
      if (mpiContext.rank() == 0)
        saveKink(cusp_info_path, info, orbital_name);
    }

    applyKinkRepair(info, tmp_targetParticle, sourceParticle, cuspSet.linCombSet, cuspSet.cusp_value, orbital_name);
  }
#endif

  orbitalset->finishConstruction();
  return orbitalset;
}

std::unique_ptr<BuilderBasis_t> LinearComboOrbitalBuilder::parseBasisFromXml(xmlNodePtr cur, xmlNodePtr parent) const
{
  ScopeTracer PRE(impl_type_name_, "parseBasisFromXml(xmlNodePtr)");
  int ylm = -1;
  {
    xmlNodePtr inner_node = cur->xmlChildrenNode;
    while (inner_node != NULL && ylm < 0)
    {
      if (is_same(inner_node->name, "centerBasis"))
      {
        std::string sph;
        CoreAttributeSet att;
        att.add(sph, "azimuthal");
        att.put(inner_node);
        ylm = (!((sph == "cartesian")) ? (1) : (0));
      }
      inner_node = inner_node->next;
    }
  }

  if (ylm < 0)
    PRE.error("Missing azimuthal attribute of centerBasis.", true);

  int radialKind = resolveRadialKind(cur);
  if (radialKind < 0)
  {
    run_warning() << "Radial orbital type cannot be determined based on the attributes of basis set line. "
                  << "Trying the parent node." << std::endl;
    radialKind = resolveRadialKind(parent);
  }

  if (radialKind < 0)
    PRE.error("Unknown radial function for ATOMIC_ORBITAL orbitals. Specify search_tag=\"NMO/GTO/STO\" .", true);

  std::unique_ptr<BuilderBasis_t> basisPtr;
  switch (radialKind)
  {
  case (0):
    run_log() << "  ATOMIC_ORBITAL: CenterOrbitalSet<MultiQuintic," << ylm << ">" << std::endl;
    if (ylm)
      basisPtr = buildBasisFromXmlNode<0, 1>(cur);
    else
      basisPtr = buildBasisFromXmlNode<0, 0>(cur);
    break;
  case (1):
    run_log() << "  ATOMIC_ORBITAL: CenterOrbitalSet<MultiGTO," << ylm << ">" << std::endl;
    if (ylm)
      basisPtr = buildBasisFromXmlNode<1, 1>(cur);
    else
      basisPtr = buildBasisFromXmlNode<1, 0>(cur);
    break;
  case (2):
    run_log() << "  ATOMIC_ORBITAL: CenterOrbitalSet<MultiSTO," << ylm << ">" << std::endl;
    if (ylm)
      basisPtr = buildBasisFromXmlNode<2, 1>(cur);
    else
      basisPtr = buildBasisFromXmlNode<2, 0>(cur);
    break;
  default:
    PRE.error("Cannot construct CenterOrbitalSet<ROT,YLM>.", true);
    break;
  }

  return basisPtr;
}

std::unique_ptr<BuilderBasis_t> LinearComboOrbitalBuilder::readBasisFromH5(xmlNodePtr parent) const
{
  ScopeTracer PRE(impl_type_name_, "readBasisFromH5()");

  int ylm = -1;
  if (mpiContext.rank() == 0)
  {
    h5io_store hin;
    if (!hin.open(archive_path, H5F_ACC_RDONLY))
      PRE.error("Could not open H5 file", true);

    hin.push("basis_name", false);

    std::string sph;
    std::string group_prefix = "centerBasis0";

    hin.push(group_prefix.c_str(), false);

    if (!hin.loadValue(sph, "azimuthal"))
      PRE.error("Could not find name of  basis set group in H5; Probably Corrupt H5 file", true);
    ylm = (!((sph == "cartesian")) ? (1) : (0));
    hin.close();
  }

  mpiContext.broadcastFromRoot(ylm);
  if (ylm < 0)
    PRE.error("Missing azimuthal attribute of centerBasis.", true);

  int radialKind = resolveRadialKind(parent);
  if (radialKind < 0)
    PRE.error("Unknown radial function for ATOMIC_ORBITAL orbitals. Specify search_tag=\"NMO/GTO/STO\" .", true);

  std::unique_ptr<BuilderBasis_t> basisPtr;
  switch (radialKind)
  {
  case (0):
    run_log() << "  ATOMIC_ORBITAL: CenterOrbitalSet<MultiQuintic," << ylm << ">" << std::endl;
    if (ylm)
      basisPtr = buildBasisFromH5<0, 1>();
    else
      basisPtr = buildBasisFromH5<0, 0>();
    break;
  case (1):
    run_log() << "  ATOMIC_ORBITAL: CenterOrbitalSet<MultiGTO," << ylm << ">" << std::endl;
    if (ylm)
      basisPtr = buildBasisFromH5<1, 1>();
    else
      basisPtr = buildBasisFromH5<1, 0>();
    break;
  case (2):
    run_log() << "  ATOMIC_ORBITAL: CenterOrbitalSet<MultiSTO," << ylm << ">" << std::endl;
    basisPtr = buildBasisFromH5<2, 1>();
    break;
  default:
    PRE.error("Cannot construct CenterOrbitalSet<ROT,YLM>.", true);
    break;
  }
  return basisPtr;
}

bool LinearComboOrbitalBuilder::loadOrbitalCoeffs(LinearComboOrbitalSet& spo, xmlNodePtr cur)
{
#undef TraceFunction
#define TraceFunction                                      \
  printf("Calling TraceFunction from %s\n", __FUNCTION__); \
  TraceCallTail
  ScopeTracer PRE("LinearComboOrbitalBuilder", "put(xmlNodePtr)");

  std::string debugMode("no");
  auto PBC = false;
  CoreAttributeSet xml_option_set;
  xml_option_set.add(debugMode, "debug");
  xml_option_set.put(cur);
  xmlNodePtr occupancy_node   = NULL;
  xmlNodePtr coeff_ptr = NULL;
  cur                  = cur->xmlChildrenNode;
  while (cur != NULL)
  {
    std::string cname((const char*)(cur->name));
    if (cname == "orbital_fill_mode")
    {
      occupancy_node = cur;
    }
    else if (cname.find("weights_tag") < cname.size() || cname == "run_option" || cname == "Var")
    {
      coeff_ptr = cur;
    }
    cur = cur->next;
  }
  if (coeff_ptr == NULL)
  {
    run_log() << "   Using BasisIsOrbitals for the LCOrbitalSet " << std::endl;
    return true;
  }
  bool result_ok = assignOccupation(spo, occupancy_node);
  if (archive_path == "")
    result_ok = assignCoefsFromXml(spo, coeff_ptr);
  else
  {
    if (mpiContext.rank() == 0)
    {
      h5io_store hin;
      if (!hin.open(archive_path, H5F_ACC_RDONLY))
        RUN_ABORT("LinearComboOrbitalBuilder::putSpinorFromHdf missing or incorrect path to H5 file.");

      try
      {
        hin.push("PBC", false);
        PBC = true;
      }
      catch (const std::exception& e)
      {
        run_debug() << e.what() << std::endl;
        PBC = false;
      }

      if (PBC)
        hin.read(PBC, "PBC");

      hin.close();
    }
    mpiContext.broadcastFromRoot(PBC);
    if (PBC)
      result_ok = assignPbcCoefsFromH5(spo, coeff_ptr);
    else
      result_ok = putSpinorFromHdf(spo, coeff_ptr);
  }

  if (debugMode == "yes")
  {
    run_log() << "   Single-particle orbital amplitudes dims=" << spo.C->rows() << " x " << spo.C->cols()
              << std::endl;
    run_log() << *spo.C << std::endl;
  }

  return result_ok;
}

int LinearComboOrbitalBuilder::resolveRadialKind(xmlNodePtr cur) const
{
  std::string basisKeyword;
  std::string transformOption;
  CoreAttributeSet xml_option_set;
  xml_option_set.add(basisKeyword, "search_tag");
  xml_option_set.add(basisKeyword, "key");
  xml_option_set.add(transformOption, "transform");
  xml_option_set.put(cur);

  int radialKind = -1;
  if (transformOption == "yes" || basisKeyword == "NMO")
    radialKind = 0;
  else
  {
    if (basisKeyword == "GTO")
      radialKind = 1;
    if (basisKeyword == "STO")
      radialKind = 2;
  }
  return radialKind;
}

bool LinearComboOrbitalBuilder::assignCoefsFromXml(LinearComboOrbitalSet& spo, xmlNodePtr coeff_ptr)
{
  int orbitals_in_set = 0;
  CoreAttributeSet xml_option_set;
  xml_option_set.add(orbitals_in_set, "size");
  xml_option_set.add(orbitals_in_set, "orbitals", {}, TagPolicy::RETIRED);
  xml_option_set.put(coeff_ptr);
  if (orbitals_in_set < spo.getOrbitalExtent())
  {
    return false;
    RUN_ABORT("LinearComboOrbitalBuilder::assignCoefsFromXml missing or incorrect size");
  }
  if (orbitals_in_set)
  {
    std::vector<ValueType> coef_buffer;
    int AoBasisSize = spo.getBasisCount();
    coef_buffer.resize(orbitals_in_set * AoBasisSize);
    loadArrayContent(coef_buffer, coeff_ptr);
    int n = 0, i = 0;
    std::vector<ValueType>::iterator cit(coef_buffer.begin());
    while (i < spo.getOrbitalExtent())
    {
      if (Occ[n] > std::numeric_limits<WorkFloatType>::epsilon())
      {
        std::copy(cit, cit + AoBasisSize, (*spo.C)[i]);
        i++;
      }
      n++;
      cit += AoBasisSize;
    }
  }
  return true;
}

bool LinearComboOrbitalBuilder::putSpinorFromHdf(LinearComboOrbitalSet& spo, xmlNodePtr coeff_ptr)
{
  int spin_dataset_id = -1;
  int numEigen;
  CoreAttributeSet xml_option_set;
  xml_option_set.add(spin_dataset_id, "spin_slot");
  xml_option_set.add(numEigen, "size", {}, TagPolicy::OBSOLETE);
  xml_option_set.add(numEigen, "orbitals", {}, TagPolicy::RETIRED);
  xml_option_set.put(coeff_ptr);
  int coef_row_count = 0;
  int coef_col_count = 0;
  Table2D<WorkFloatType> coef_buffer;
  if (mpiContext.rank() == 0)
  {
    h5io_store hin;
    if (!hin.open(archive_path, H5F_ACC_RDONLY))
      RUN_ABORT("LinearComboOrbitalBuilder::putSpinorFromHdf missing or incorrect path to H5 file.");

    std::array<char, 72> name;


    int name_len = std::snprintf(name.data(), name.size(), "%s%d", "/Cell_Twist/mo_matrix_", spin_dataset_id);
    if (name_len < 0)
      throw std::runtime_error("Error generating name");
    std::string datasetPath(name.data(), name_len);
    if (!hin.loadValue(coef_buffer, datasetPath))
    {
      name_len = std::snprintf(name.data(), name.size(), "%s%d", "/TWISTS_0/mo_matrix_", spin_dataset_id);
      if (name_len < 0)
        throw std::runtime_error("Error generating name");
      datasetPath = std::string(name.data(), name_len);
      hin.read(coef_buffer, datasetPath);
    }
    hin.close();

    coef_row_count = coef_buffer.rows();
    coef_col_count = coef_buffer.cols();
  }

  mpiContext.broadcastFromRoot(coef_row_count);
  mpiContext.broadcastFromRoot(coef_col_count);

  if (coef_col_count != spo.getBasisCount())
  {
    std::ostringstream failure_message;
    failure_message << "Basis set size " << spo.getBasisCount() << " mismatched the number of MO amplitudes columns "
            << coef_col_count << " from h5." << std::endl;
    throw UniformAbortError(failure_message.str());
  }

  int orbitals_in_set = spo.getOrbitalExtent();
  if (coef_row_count < orbitals_in_set)
  {
    std::ostringstream failure_message;
    failure_message << "Need " << orbitals_in_set << " orbitals. Insufficient rows of MO amplitudes " << coef_row_count << " from h5."
            << std::endl;
    throw UniformAbortError(failure_message.str());
  }

  if (mpiContext.rank() == 0)
  {
    int n = 0, i = 0;
    while (i < orbitals_in_set)
    {
      if (Occ[n] > 0.0)
      {
        std::copy(coef_buffer[n], coef_buffer[n + 1], (*spo.C)[i]);
        i++;
      }
      n++;
    }
  }
  mpiContext.broadcastFromRoot(*spo.C);
  return true;
}

bool LinearComboOrbitalBuilder::assignPbcCoefsFromH5(LinearComboOrbitalSet& spo, xmlNodePtr coeff_ptr)
{
  ScopeTracer PRE("LinearComboOrbitalBuilder", "LinearComboOrbitalBuilder::assignPbcCoefsFromH5");
  int spin_dataset_id = -1;
  int numEigen;
  auto ComplexGate = false;
  bool IsMultiDeterminant  = false;
  PointVec BoundaryTwist(0.0);
  PointVec H5BoundaryTwist(0.0);
  CoreAttributeSet xml_option_set;
  xml_option_set.add(spin_dataset_id, "spin_slot");
  xml_option_set.add(numEigen, "size", {}, TagPolicy::OBSOLETE);
  xml_option_set.add(numEigen, "orbitals", {}, TagPolicy::RETIRED);
  xml_option_set.put(coeff_ptr);

  xmlNodePtr ancestorNode = coeff_ptr;

  std::string searchTag("slater_set");
  std::string ExpansionTag("orbitalset");
  std::string SingleDetTag("slater_member");
  std::string StopTag("mcsystem");
  std::string currentTagName;

  do
  {
    std::stringstream ss;
    ancestorNode = ancestorNode->parent;
    ss << ancestorNode->name;
    ss >> currentTagName;
    if (currentTagName == ExpansionTag)
      IsMultiDeterminant = true;
    if (currentTagName == SingleDetTag)
      IsMultiDeterminant = false;

  } while ((searchTag != currentTagName) && (currentTagName != StopTag) && currentTagName != "orbitalset_collection");
  if (currentTagName == StopTag)
  {
    RUN_ABORT(
        "Could not find in wf file the \"orbitalset\" or \"slater_member\" tags. Please verify input or contact developers");
  }

  xml_option_set.add(BoundaryTwist, "k_twist");
  xml_option_set.put(ancestorNode);

  if (mpiContext.rank() == 0)
  {
    h5io_store hin;
    if (!hin.open(archive_path, H5F_ACC_RDONLY))
      RUN_ABORT("LinearComboOrbitalBuilder::putSpinorFromHdf missing or incorrect path to H5 file.");
    hin.push("value_tags");
    hin.read(ComplexGate, "ComplexGate");
    hin.pop();

    std::string datasetPath("/Cell_Twist/PointFrame");
    hin.read(H5BoundaryTwist, datasetPath);
    if (std::abs(H5BoundaryTwist[0] - BoundaryTwist[0]) >= 1e-6 || std::abs(H5BoundaryTwist[1] - BoundaryTwist[1]) >= 1e-6 ||
        std::abs(H5BoundaryTwist[2] - BoundaryTwist[2]) >= 1e-6)
    {
      run_log() << "Super Twist in XML : " << BoundaryTwist[0] << "    In H5:" << H5BoundaryTwist[0] << std::endl;
      run_log() << "                     " << BoundaryTwist[1] << "          " << H5BoundaryTwist[1] << std::endl;
      run_log() << "                     " << BoundaryTwist[2] << "          " << H5BoundaryTwist[2] << std::endl;
      run_log() << "Diff in PointFrame     x :" << std::abs(H5BoundaryTwist[0] - BoundaryTwist[0]) << std::endl;
      run_log() << "                  y :" << std::abs(H5BoundaryTwist[1] - BoundaryTwist[1]) << std::endl;
      run_log() << "                  z :" << std::abs(H5BoundaryTwist[2] - BoundaryTwist[2]) << std::endl;
      RUN_ABORT("Requested Super Twist in XML and Super Twist in HDF5 do not Match!!! Aborting.");
    }
    Table2D<ValueType> coef_buffer;
    ReadFullCoefficients(hin, spin_dataset_id, BoundaryTwist, coef_buffer, IsMultiDeterminant);

    int n = 0, i = 0;
    while (i < spo.getOrbitalExtent())
    {
      if (Occ[n] > 0.0)
      {
        std::copy(coef_buffer[n], coef_buffer[n + 1], (*spo.C)[i]);
        i++;
      }
      n++;
    }

    hin.close();
  }
  mpiContext.broadcastFromRoot(*spo.C);
  return true;
}

bool LinearComboOrbitalBuilder::assignOccupation(LinearComboOrbitalSet& spo, xmlNodePtr occupancy_node)
{
  if (spo.getBasisCount() == 0)
  {
    RUN_ABORT("LinearComboOrbitalBuilder::assignOccupation detected ZERO AoBasisSize");
    return false;
  }
  Occ.resize(std::max(spo.getBasisCount(), spo.getOrbitalExtent()));
  Occ = 0.0;
  for (int i = 0; i < spo.getOrbitalExtent(); i++)
    Occ[i] = 1.0;
  std::vector<int> occ_indices;
  std::string occ_scheme("table");
  if (occupancy_node == NULL)
  {
    occ_scheme = "lowest_fill";
  }
  else
  {
    const std::string o(readAttrString(occupancy_node, "mode"));
    if (!o.empty())
      occ_scheme = o;
  }
  if (occ_scheme == "raised_fill")
  {
    loadArrayContent(occ_indices, occupancy_node);
    for (int k = 0; k < occ_indices.size(); k++)
    {
      if (occ_indices[k] < 0)
        Occ[-occ_indices[k] - 1] = 0.0;
      else
        Occ[occ_indices[k] - 1] = 1.0;
    }
  }
  else if (occ_scheme == "table")
  {
    loadArrayContent(Occ, occupancy_node);
  }
  return true;
}

void LinearComboOrbitalBuilder::fetchRealCoefsFromH5(h5io_store& hin,
                                             const std::string& datasetPath,
                                             Table2D<LinearComboOrbitalBuilder::WorkFloatType>& real_coefs) const
{ hin.read(real_coefs, datasetPath); }

void LinearComboOrbitalBuilder::ReadFullCoefficients(h5io_store& hin,
                                            int spin_dataset_id,
                                            PointVec& BoundaryTwist,
                                            Table2D<std::complex<WorkFloatType>>& coef_buffer,
                                            bool IsMultiDeterminant)
{
  Table2D<WorkFloatType> real_coefs;
  Table2D<WorkFloatType> imag_zeros;

  std::array<char, 72> name;
  int name_len{0};

  if (IsMultiDeterminant == false)
    name_len = std::snprintf(name.data(), name.size(), "%s%d", "/Cell_Twist/mo_matrix_", spin_dataset_id);
  else
    name_len = std::snprintf(name.data(), name.size(), "%s%d", "/Cell_Twist/mo_matrix_raw_", spin_dataset_id);
  if (name_len < 0)
    throw std::runtime_error("Error generating name");

  std::string datasetPath(name.data(), name_len);
  fetchRealCoefsFromH5(hin, datasetPath, real_coefs);

  bool ComplexGate = true;
  hin.read(ComplexGate, "/value_tags/ComplexGate");
  if (!(ComplexGate == false)) {
    datasetPath += "_imag";
    fetchRealCoefsFromH5(hin, datasetPath, imag_zeros);
  } else {
    imag_zeros.resize(real_coefs.rows(), real_coefs.cols());
    imag_zeros = 0.0;
  }

  coef_buffer.resize(real_coefs.rows(), real_coefs.cols());
  for (int i = 0; i < coef_buffer.rows(); i++)
    for (int j = 0; j < coef_buffer.cols(); j++)
      coef_buffer[i][j] = std::complex<WorkFloatType>(real_coefs[i][j], imag_zeros[i][j]);
}

void LinearComboOrbitalBuilder::ReadFullCoefficients(h5io_store& hin,
                                            int spin_dataset_id,
                                            PointVec& BoundaryTwist,
                                            Table2D<WorkFloatType>& real_coefs,
                                            bool IsMultiDeterminant)
{
  auto ComplexGate = false;
  hin.read(ComplexGate, "/value_tags/ComplexGate");
  if (ComplexGate &&
      (std::abs(BoundaryTwist[0]) >= 1e-6 || std::abs(BoundaryTwist[1]) >= 1e-6 || std::abs(BoundaryTwist[2]) >= 1e-6))
  {
    std::string datasetPath("This Wavefunction is Complex and you are using the real version of MCSIM. "
                        "Please re-run this job with the Complex assemble of MCSIM.");
    RUN_ABORT(datasetPath.c_str());
  }

  std::array<char, 72> name;
  int name_len{0};
  bool PBC = false;
  hin.read(PBC, "/PBC/PBC");
  if (IsMultiDeterminant && PBC)
    name_len = std::snprintf(name.data(), name.size(), "%s%d", "/Cell_Twist/mo_matrix_raw_", spin_dataset_id);
  else
    name_len = std::snprintf(name.data(), name.size(), "%s%d", "/Cell_Twist/mo_matrix_", spin_dataset_id);
  if (name_len < 0)
    throw std::runtime_error("Error generating name");

  fetchRealCoefsFromH5(hin, std::string(name.data(), name_len), real_coefs);
}

void LinearComboOrbitalBuilder::ComputeImageShiftsAndPhases(
    PointVec BoundaryTwist,
    Vector<WorkFloatType, PageLockedMappedAllocator<WorkFloatType>>& OutImagePhases,
    NdArray<WorkFloatType, 2, PageLockedMappedAllocator<WorkFloatType>>& OutImageShifts)
{
  bool isOpenBoundary = PeriodicCopies[0] == 0 && PeriodicCopies[1] == 0 && PeriodicCopies[2] == 0;

  if (archive_path != "" && !isOpenBoundary)
  {
    if (mpiContext.rank() == 0)
    {
      h5io_store hin;
      if (!hin.open(archive_path, H5F_ACC_RDONLY))
        RUN_ABORT("Could not open H5 file");

      hin.push("PeriodicBox", false);

      hin.read(PeriodicCell, "CellAxes");
      hin.close();
    }
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        mpiContext.broadcastFromRoot(PeriodicCell(i, j));
  }
  else if (!isOpenBoundary)
  {
    RUN_ABORT("Attempting to run PBC ATOMIC_ORBITAL with no HDF5 support. Behaviour is unknown. Safer to exit");
  }

  const int Nx       = PeriodicCopies[0] + 1;
  const int Ny       = PeriodicCopies[1] + 1;
  const int Nz       = PeriodicCopies[2] + 1;
  const int PeriodicImageTotal = Nx * Ny * Nz;
  OutImagePhases.resize(PeriodicImageTotal);
  OutImageShifts.resize(PeriodicImageTotal, 3);
  for (size_t ix = 0; ix < Nx; ix++)
    for (size_t iy = 0; iy < Ny; iy++)
      for (size_t iz = 0; iz < Nz; iz++)
      {
        const size_t i                  = iz + Nz * (iy + Ny * ix);
        int ImageOffsetX                      = ((ix % 2) * 2 - 1) * ((ix + 1) / 2);
        int ImageOffsetY                      = ((iy % 2) * 2 - 1) * ((iy + 1) / 2);
        int ImageOffsetZ                      = ((iz % 2) * 2 - 1) * ((iz + 1) / 2);
        OutImagePhases[i] = 1.0;
        for (size_t cart_axis = 0; cart_axis < 3; cart_axis++)
          OutImageShifts(i, cart_axis) =
              ImageOffsetX * PeriodicCell(0, cart_axis) + ImageOffsetY * PeriodicCell(1, cart_axis) + ImageOffsetZ * PeriodicCell(2, cart_axis);
      }
}

void LinearComboOrbitalBuilder::ComputeImageShiftsAndPhases(
    PointVec BoundaryTwist,
    Vector<std::complex<WorkFloatType>, PageLockedMappedAllocator<std::complex<WorkFloatType>>>& OutImagePhases,
    NdArray<WorkFloatType, 2, PageLockedMappedAllocator<WorkFloatType>>& OutImageShifts)
{
  bool isOpenBoundary = PeriodicCopies[0] == 0 && PeriodicCopies[1] == 0 && PeriodicCopies[2] == 0;

  if (archive_path != "" && !isOpenBoundary)
  {
    if (mpiContext.rank() == 0)
    {
      h5io_store hin;
      if (!hin.open(archive_path, H5F_ACC_RDONLY))
        RUN_ABORT("Could not open H5 file");

      hin.push("PeriodicBox", false);

      hin.read(PeriodicCell, "CellAxes");
      hin.close();
    }
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        mpiContext.broadcastFromRoot(PeriodicCell(i, j));
  }
  else if (!isOpenBoundary)
  {
    RUN_ABORT("Attempting to run PBC ATOMIC_ORBITAL with no HDF5 support. Behaviour is unknown. Safer to exit");
  }

  int image_phase_index = 0;
  int ImageOffsetX, ImageOffsetY, ImageOffsetZ;
  WorkFloatType wave_angle;
  const int Nx       = PeriodicCopies[0] + 1;
  const int Ny       = PeriodicCopies[1] + 1;
  const int Nz       = PeriodicCopies[2] + 1;
  const int PeriodicImageTotal = Nx * Ny * Nz;
  OutImagePhases.resize(PeriodicImageTotal);
  OutImageShifts.resize(PeriodicImageTotal, 3);
  for (size_t ix = 0; ix < Nx; ix++)
    for (size_t iy = 0; iy < Ny; iy++)
      for (size_t iz = 0; iz < Nz; iz++)
      {
        const size_t i = iz + Nz * (iy + Ny * ix);
        int ImageOffsetX     = ((ix % 2) * 2 - 1) * ((ix + 1) / 2);
        int ImageOffsetY     = ((iy % 2) * 2 - 1) * ((iy + 1) / 2);
        int ImageOffsetZ     = ((iz % 2) * 2 - 1) * ((iz + 1) / 2);
        WorkFloatType s, c;
        PointVec Val;
        for (size_t cart_axis = 0; cart_axis < 3; cart_axis++)
        {
          Val[cart_axis] = ImageOffsetX * PeriodicCell(0, cart_axis) + ImageOffsetY * PeriodicCell(1, cart_axis) + ImageOffsetZ * PeriodicCell(2, cart_axis);
          OutImageShifts(i, cart_axis) = Val[cart_axis];
        }

        wave_angle = dot(BoundaryTwist, Val);
        simlib::sincos(wave_angle, &s, &c);

        OutImagePhases[i] = std::complex<WorkFloatType>(c, s);
      }
}
}
