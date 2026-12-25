

#include "CorrelationFactorBuilder.h"
#include "MCWaveFunctions/Correlator/recipCorrelatorBuilder.h"
#include "MCWaveFunctions/Correlator/threeBody_JastrowBuilder.h"
#include "MCWaveFunctions/Correlator/FunctorJastrowBuilder.h"
#include "MiscTools/TraceScopeLog.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
CorrelationFactorBuilder::CorrelationFactorBuilder(MpiContext& comm, ParticleSystem& p, const ParticleSetDict& walker_particle_sets)
    : PsiPartBuilder(comm, p, "CorrelationFactorBuilder"), particlePool(walker_particle_sets)
{ restoreDefaults(); }

std::unique_ptr<PsiPart> CorrelationFactorBuilder::buildReciprocal(xmlNodePtr cur)
{
  run_log() << "  CorrelationFactorBuilder::buildReciprocal(xmlNodePtr)" << std::endl;
  auto source_it(particlePool.find(partnerSetOpt));
  if (source_it == particlePool.end())
  {
    run_warning() << "  CorrelationFactorBuilder::buildReciprocal failed. " << partnerSetOpt << " does not exist" << std::endl;
    return nullptr;
  }
  run_log() << "\n  Using recipCorrelatorBuilder for reciprocal-space Jastrows" << std::endl;
  recipCorrelatorBuilder recip_builder(mpiContext, targetParticle, *source_it->second);
  return recip_builder.assembleComponent(cur);
}

std::unique_ptr<PsiPart> CorrelationFactorBuilder::buildElecIon(xmlNodePtr cur)
{
  ScopeTracer PRE(impl_type_name_, "addOneBody(xmlNodePtr)");
  if (partnerSetOpt == targetParticle.displayName())
  {
    PRE.error("One-InteractionArity Correlator Function needs a emitter different from " + targetParticle.displayName() +
              "\nExit CorrelationFactorBuilder::buildElecIon.\n");
    return nullptr;
  }
  auto source_it(particlePool.find(partnerSetOpt));
  if (source_it == particlePool.end())
  {
    PRE.error("CorrelationFactorBuilder::buildElecIon failed. " + partnerSetOpt + " does not exist.");
    return nullptr;
  }
  FunctorJastrowBuilder rb(mpiContext, targetParticle, *source_it->second);
  return rb.assembleComponent(cur);
}

std::unique_ptr<PsiPart> CorrelationFactorBuilder::build_threeBody(xmlNodePtr cur)
{
  ScopeTracer PRE(impl_type_name_, "add_eeI(xmlNodePtr)");
  auto pit(particlePool.find(partnerSetOpt));
  if (pit == particlePool.end())
  {
    run_error_stream() << "     CorrelationFactorBuilder::build_threeBody requires a emitter attribute. " << partnerSetOpt << " is invalid "
                << std::endl;
    RUN_ABORT("  CorrelationFactorBuilder::build_threeBody");
    return nullptr;
  }
  ParticleSystem& sourceParticle = *((*pit).second);
  threeBody_JastrowBuilder jb(mpiContext, targetParticle, sourceParticle);
  return jb.assembleComponent(cur);
}

std::unique_ptr<PsiPart> CorrelationFactorBuilder::buildPairTerm(xmlNodePtr cur)
{
  ScopeTracer PRE(impl_type_name_, "addTwoBody(xmlNodePtr)");
  FunctorJastrowBuilder rb(mpiContext, targetParticle);
  return rb.assembleComponent(cur);
}

void CorrelationFactorBuilder::restoreDefaults()
{
  CorrelationKind = 0;
  labelOpt     = "0";
  bodyOrderOpt     = "Two";
  functionalFormOpt     = "any";
  spinResolvedOpt     = "yes";
  partnerSetOpt   = targetParticle.displayName();
}

std::unique_ptr<PsiPart> CorrelationFactorBuilder::assembleComponent(xmlNodePtr cur)
{
  inputNode = cur;
  restoreDefaults();
  CoreAttributeSet attributeReader;
  attributeReader.add(bodyOrderOpt, "type");
  attributeReader.add(labelOpt, "name");
  attributeReader.add(functionalFormOpt, "function");
  attributeReader.add(partnerSetOpt, "emitter");
  attributeReader.add(spinResolvedOpt, "spin_component");
  attributeReader.put(cur);
  if (labelOpt[0] == '0')
  {
    RUN_ABORT("  CorrelationFactorBuilder::put does not have name!\n");
    return nullptr;
  }
  run_summary() << std::endl;
  run_summary() << "   Correlator" << std::endl;
  run_summary() << "   -------" << std::endl;
  run_summary() << "    Name: " << labelOpt << "   Type: " << bodyOrderOpt << "   Function: " << functionalFormOpt << std::endl;
  run_summary() << std::endl;

  if (bodyOrderOpt.find("One") < bodyOrderOpt.size())
    return buildElecIon(cur);
  else if (bodyOrderOpt.find("Two") < bodyOrderOpt.size())
    return buildPairTerm(cur);
  else if (bodyOrderOpt.find("eeI") < bodyOrderOpt.size())
    return build_threeBody(cur);
  else if (bodyOrderOpt.find("fourier_jastrow") < bodyOrderOpt.size())
    return buildReciprocal(cur);
  else
  {
    RUN_ABORT("  CorrelationFactorBuilder::assembleComponent unknown type!\n");
    return nullptr;
  }
}

}
