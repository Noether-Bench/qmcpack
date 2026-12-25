#include <stdexcept>
#include "TrialWF.h"
#include "WorkspacePool.h"
#include "MiscTools/IterHelpers.h"
#include "Threading/ThreadQuery.hpp"
#include "type_traits/CoerceToReal.h"
#include "NanDetector.h"
#include "Determinantal/SlaterWfComponent.h"
#include "Determinantal/SlaterExpansionBase.h"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"

namespace simlib
{
void TrialWF::syncVariableIndices(const TunableParamSet& active)
{
  for (int i = 0; i < Z.size(); i++)
    if (Z[i]->hasOptimizableOrbitals())
      Z[i]->syncVariableIndices(active);
}

void TrialWF::syncOptParameters(const TunableParamSet& active)
{
  auto optim_object_refs = gatherOptimizableRefs();
  for (TunableObject& obj : optim_object_refs)
    obj.applyParamValuesExclusive(active);
}

void TrialWF::batch_computeParameterDerivatives(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                        const RefListWithHead<ParticleSystem>& particle_sets,
                                                        const TunableParamSet& optimizable_params,
                                                        ParamTable<ValueType>& logpsi_param_derivs,
                                                        ParamTable<ValueType>& param_deriv_local_op)
{
  const int param_tally = logpsi_param_derivs.getNumCols();
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
  {
    Vector<ValueType> logderiv_row_view(logpsi_param_derivs[iw], param_tally);
    Vector<ValueType> param_deriv_view(param_deriv_local_op[iw], param_tally);

    wavefunction_batch[iw].collectOptimizerDerivs(particle_sets[iw], optimizable_params, logderiv_row_view, param_deriv_view);
  }
}

void TrialWF::batch_computeWavefunctionDerivatives(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                                          const TunableParamSet& optimizable_params,
                                                          ParamTable<ValueType>& logpsi_param_derivs)
{
  const int param_tally = logpsi_param_derivs.getNumCols();
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
  {
    Vector<ValueType> logderiv_row_view(logpsi_param_derivs[iw], param_tally);
    wavefunction_batch[iw].collectOptimizerDerivsWF(particle_sets[iw], optimizable_params, logderiv_row_view);
  }
}

void TrialWF::registerOptVariables(TunableParamSet& active)
{
  auto optim_object_refs = gatherOptimizableRefs();
  for (TunableObject& obj : optim_object_refs)
    obj.registerVariablesExclusive(active);
}

void TrialWF::initializeTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const
{
  for (int i = 0; i < Z.size(); ++i)
  {
    if (Z[i]->isAntisymmetric())
    {
      Z[i]->registerTrialWFFastDerivWrapper(P, twf);
    }
    else
      twf.appendJastrow(Z[i].get());
  }
}

UniqueTunableRefs TrialWF::gatherOptimizableRefs()
{
  UniqueTunableRefs optim_object_refs;
  for (int i = 0; i < Z.size(); i++)
    Z[i]->gatherOptimizableRefs(optim_object_refs);
  return optim_object_refs;
}

void TrialWF::logOptimizerStatus(std::ostream& os)
{
  auto optim_object_refs = gatherOptimizableRefs();
  for (TunableObject& obj : optim_object_refs)
    obj.logOptimizerStatus(os);
}

TrialWFDerivEvaluator& TrialWF::getOrCreateTrialWFFastDerivWrapper(const ParticleSystem& P)
{
  if (!trial_wf_fast_deriv_)
  {
    trial_wf_fast_deriv_ = std::make_unique<TrialWFDerivEvaluator>();
    initializeTrialWFFastDerivWrapper(P, *trial_wf_fast_deriv_);
  }
  return *trial_wf_fast_deriv_;
}

}
