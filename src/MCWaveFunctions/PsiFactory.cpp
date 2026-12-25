

#include "PsiFactory.h"
#include "MCWaveFunctions/Correlator/CorrelationFactorBuilder.h"
#include "MCWaveFunctions/Determinantal/FermionDeterminantAssembler.h"

#include "MiscTools/TraceScopeLog.h"
#include "MiscTools/IterHelpers.h"
#include "CoreData/AttributeCollection.h"
namespace simlib
{
PsiFactory::PsiFactory(ParticleSystem& qp, const ParticleSetDict& particle_set, MpiContext& c)
    : MpiContextHolder(c), targetParticle(qp), particlePool(particle_set), impl_type_name_("PsiFactory")
{}

PsiFactory::~PsiFactory() = default;

std::unique_ptr<TrialWF> PsiFactory::buildTrialWF(xmlNodePtr cur,
                                                                 const ComputeConfig& runtime_settings,
                                                                 const std::string psi_label)
{
  if (cur == NULL)
    return nullptr;

  ScopeTracer PRE(impl_type_name_, "assemble");

  std::string tasking_enabled;
  CoreAttributeSet xml_attrs;
  xml_attrs.add(tasking_enabled, "tasking_enabled", {"no", "yes"});
  xml_attrs.put(cur);

  run_summary() << std::endl;
  run_summary() << " Many-body wavefunction" << std::endl;
  run_summary() << " -------------------" << std::endl;
  run_summary() << "  Name: " << psi_label << "   Tasking: " << ((!(tasking_enabled == "yes") ? ("no") : ("yes"))) << std::endl;
  run_summary() << std::endl;

  auto resultPsi = std::make_unique<TrialWF>(runtime_settings, psi_label, tasking_enabled == "yes");
  resultPsi->storeSourceXml(cur);

  OrbitalSetBuilderFactory orbitalset_builder_factory(mpiContext, targetParticle, particlePool);

  std::string param_file_to_load;
  cur = cur->children;
  while (cur != NULL)
  {
    std::string cname((const char*)(cur->name));
    if (cname == "sposet_builder" || cname == "orbitalset_collection")
      orbitalset_builder_factory.buildOrbitalSetCollection(cur);
    else if (cname == PsiPartBuilder::det_group_tag)
    {
      attachDetPart(*resultPsi, orbitalset_builder_factory, cur);
      resultPsi->setTwistVector(std::vector<ParticleSystem::WorkFloatType>(3, 0));
    }
    else if (cname == PsiPartBuilder::correlation_tag)
    {
      auto corr_builder = std::make_unique<CorrelationFactorBuilder>(mpiContext, targetParticle, particlePool);
      resultPsi->attachGroupComponent(corr_builder->assembleComponent(cur));
    }
    else if (cname == "override_variational_parameters")
    {
      CoreAttributeSet attr_set;
      attr_set.add(param_file_to_load, "href");
      attr_set.put(cur);
    }

    cur = cur->next;
  }
  TunableParamSet unused_pad;
  resultPsi->registerOptVariables(unused_pad);
  unused_pad.renumberSlots();
  resultPsi->syncVariableIndices(unused_pad);

  if (!param_file_to_load.empty())
  {
    run_log() << "  Reading variational parameters from " << param_file_to_load << std::endl;
    h5io_store hin;
    unused_pad.loadFromArchive(param_file_to_load, hin);

    UniqueTunableRefs optim_object_refs = resultPsi->gatherOptimizableRefs();
    for (auto optim_object : optim_object_refs)
      optim_object.get().restoreOptParams(hin);
  }

  resultPsi->syncOptParameters(unused_pad);
  run_log() << "  Wave function " << resultPsi->displayName() << " value_tags:" << std::endl;
  std::ostringstream oss;
  unused_pad.print(run_log(), 4  , true);
  run_log() << std::endl;
  resultPsi->storeOrbitalMap(orbitalset_builder_factory.exportOrbitalSets());
  return resultPsi;
}

bool PsiFactory::attachDetPart(TrialWF& psi, OrbitalSetBuilderFactory& orbital_factory, xmlNodePtr cur)
{
  ScopeTracer PRE(impl_type_name_, "attachDetPart");
  std::string orbitalKind("AtomCenteredOrbital");
  std::string ionSource("i");
  CoreAttributeSet attributeReader;
  attributeReader.add(orbitalKind, "type");
  attributeReader.add(ionSource, "emitter");
  attributeReader.put(cur);
  std::unique_ptr<PsiPartBuilder> det_builder;
  if (orbitalKind == "electron-gas")
  {
    std::ostringstream msg;
    msg << "electron-gas in determinant set is deprecated";
    msg << " please use \"free\" orbitals in sposet_builder" << std::endl;
    throw std::runtime_error(msg.str());
  }
  else
    det_builder = std::make_unique<FermionDeterminantAssembler>(mpiContext, orbital_factory, targetParticle, psi, particlePool);
  psi.attachGroupComponent(det_builder->assembleComponent(cur));
  return true;
}

}
