

#include "CoreData/AttributeCollection.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "threeBody_JastrowBuilder.h"
#include "MCWaveFunctions/Correlator/ThreeBodyJastrowSoA.h"
#include "MCWaveFunctions/OrbitalSets/CoefficientIdReader.h"
#include "MiscTools/TraceScopeLog.h"
#include "MCWaveFunctions/Correlator/ThreeBodyFunctor3D.h"

namespace simlib
{
threeBody_JastrowBuilder::threeBody_JastrowBuilder(MpiContext& comm, ParticleSystem& target, ParticleSystem& emitter)
    : PsiPartBuilder(comm, target, "eeI_JastroBuilder"), sourceParticle(&emitter)
{}


template<typename ThreeBodyKind>
bool threeBody_JastrowBuilder::readChildren(xmlNodePtr child_iter, ThreeBodyKind& J3)
{
  auto& component_name      = J3.displayName();
  SpeciesRegistry& ionSet = sourceParticle->speciesRegistry();
  SpeciesRegistry& elecSet = targetParticle.speciesRegistry();
  for (; child_iter != NULL; child_iter = child_iter->next)
  {
    std::string child_node_name = (char*)child_iter->name;
    if (child_node_name != "jastrow_term")
      continue;

    WorkFloatType elec_elec_cusp = 0.0;
    WorkFloatType elec_ion_cusp = 0.0;
    std::string ionGroup, elecGroupFirst("u"), elecGroupSecond("u");
    CoreAttributeSet param_option_set;
    param_option_set.add(ionGroup, "ion_species");
    param_option_set.add(elecGroupFirst, "electron_species1");
    param_option_set.add(elecGroupSecond, "electron_species2");
    param_option_set.add(elec_elec_cusp, "ecusp");
    param_option_set.add(elec_ion_cusp, "icusp");
    param_option_set.put(child_iter);
    using FT           = typename ThreeBodyKind::FunctorModelType;
    const auto coeff_set_name = readCoefficientId(child_iter);
    auto radial_fn = std::make_unique<FT>(coeff_set_name.empty() ? component_name + "_" + ionGroup + elecGroupFirst + elecGroupSecond : coeff_set_name,
                                        elec_elec_cusp, elec_ion_cusp, ionGroup, elecGroupFirst, elecGroupSecond);
    int ionIdx     = ionSet.speciesIndexOf(ionGroup);
    int elecIdx1          = elecSet.speciesIndexOf(elecGroupFirst);
    int elecIdx2          = elecSet.speciesIndexOf(elecGroupSecond);
    if (ionIdx == ionSet.size())
    {
      RUN_ABORT("ion species " + ionGroup + " requested for Correlator " + component_name + " does not exist in ParticleSystem " +
                sourceParticle->displayName());
    }
    std::string unknown_eSpecies;
    if (elecIdx1 == elecSet.size())
      unknown_eSpecies = elecGroupFirst;
    if (elecIdx2 == elecSet.size())
    {
      if (unknown_eSpecies.size())
        unknown_eSpecies += " and ";
      unknown_eSpecies += elecGroupSecond;
    }
    if (unknown_eSpecies.size())
      RUN_ABORT("electron species " + unknown_eSpecies + " requested for Correlator " + component_name +
                " does not exist in ParticleSystem " + targetParticle.displayName());
    radial_fn->put(child_iter);
    if (sourceParticle->cellLattice().periodicity_kind != CELL_NONPERIODIC)
    {
      const WorkFloatType CellSphereRad = sourceParticle->cellLattice().equal_volume_radius;
      if (radial_fn->queryRange() > CellSphereRad)
      {
        if (radial_fn->queryRange() - CellSphereRad > 1e-4)
        {
          RUN_ABORT("  The eeI Correlator cutoff specified should not be larger than Wigner-Seitz radius.");
        }
        else
        {
          run_log() << "  The eeI Correlator cutoff specified is slightly larger than the Wigner-Seitz radius.";
          run_log() << "  Setting to Wigner-Seitz reach_dist = " << CellSphereRad << ".\n";
          radial_fn->assignRange(CellSphereRad);
        }
      }
      if (radial_fn->queryRange() < 1.0e-6)
      {
        run_log() << "  eeI functor cut_radius is currently zero.\n"
                  << "  Setting to Wigner-Seitz reach_dist = " << CellSphereRad << std::endl;
        radial_fn->assignRange(CellSphereRad);
      }
    }
    else if (radial_fn->queryRange() < 1.0e-6)
    {
      RUN_ABORT("  eeI Correlator cutoff unspecified.  Cutoff must be given when using open boundary conditions");
    }
    J3.addProfile(ionIdx, elecIdx1, elecIdx2, std::move(radial_fn));
  }
  J3.verify_coverage();
  return true;
}

std::unique_ptr<PsiPart> threeBody_JastrowBuilder::assembleComponent(xmlNodePtr cur)
{
  ScopeTracer PRE(impl_type_name_, "put(xmlNodePtr)");
  xmlNodePtr child_iter = cur->xmlChildrenNode;

  if (sourceParticle)
  {
    std::string funcKind("power_series");
    CoreAttributeSet funcAttr;
    funcAttr.add(funcKind, "function");
    funcAttr.put(cur);

    std::string input_label(readAttrString(cur, "name"));
    std::string component_name = input_label.empty() ? "JeeI_" + funcKind : input_label;
    SpeciesRegistry& ionSet  = sourceParticle->speciesRegistry();
    if (funcKind == "power_series")
    {
      using ThreeBodyType = ThreeBodyJastrowSoA<ThreeBodyFunctor3D>;
      auto J3      = std::make_unique<ThreeBodyType>(component_name, *sourceParticle, targetParticle);
      readChildren(child_iter, *J3);
      return J3;
    }
    else
    {
      std::ostringstream failure_message;
      failure_message << "Unknown function \"" << funcKind << "\" in"
              << " threeBody_JastrowBuilder.  Aborting.\n";
      RUN_ABORT(failure_message.str());
    }
  }
  else
    RUN_ABORT("You must specify the \"emitter\" particle set for a three-body Correlator.\n");
  return nullptr;
}

}
