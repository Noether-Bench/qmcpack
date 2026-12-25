

#include "TrialWFdispatcher.h"
#include <cassert>
#include <stdexcept>
#include "TrialWF.h"

namespace simlib
{
TrialWFdispatcher::TrialWFdispatcher(bool batched_flag) : batched_flag_(batched_flag) {}

void TrialWFdispatcher::auto_computeLogPsi(const RefListWithHead<TrialWF>& wavefunction_batch,
                                     const RefListWithHead<ParticleSystem>& particle_sets) const
{
  assert(wavefunction_batch.size() == particle_sets.size());
  if (batched_flag_)
    TrialWF::batch_computeLogValue(wavefunction_batch, particle_sets);
  else
    for (size_t iw = 0; iw < wavefunction_batch.size(); iw++)
      wavefunction_batch[iw].computeLogValue(particle_sets[iw]);
}

void TrialWFdispatcher::auto_computeLogPsiAllParticles(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                 const std::vector<bool>& active_particle_mask) const
{
  if (!batched_flag_)
    throw std::runtime_error(
        "All-particle TrialWF transactions do not support walker serialization within a cohort.");
  TrialWF::batch_computeLogPsiAllParticles(wavefunction_batch, particle_sets, active_particle_mask);
}

void TrialWFdispatcher::auto_computeRatio(const RefListWithHead<TrialWF>& wavefunction_batch,
                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                   int iat,
                                   std::vector<WaveAmplitude>& ratio_values,
                                   ComponentFilter ct) const
{
  assert(wavefunction_batch.size() == particle_sets.size());
  if (batched_flag_)
    TrialWF::batch_calcRatio(wavefunction_batch, particle_sets, iat, ratio_values, ct);
  else
  {
    const int num_trial_wfs = wavefunction_batch.size();
    ratio_values.resize(num_trial_wfs);
    for (size_t iw = 0; iw < num_trial_wfs; iw++)
      ratio_values[iw] = wavefunction_batch[iw].computeRatio(particle_sets[iw], iat, ct);
  }
}

template<OffsetKind CT>
void TrialWFdispatcher::auto_evaluateGradient(const RefListWithHead<TrialWF>& wavefunction_batch,
                                  const RefListWithHead<ParticleSystem>& particle_sets,
                                  int iat,
                                  TrialWFGradients<CT>& particle_gradient) const
{
  assert(wavefunction_batch.size() == particle_sets.size());
  if (batched_flag_)
    TrialWF::batch_computeGradient(wavefunction_batch, particle_sets, iat, particle_gradient);
  else
  {
    const int num_trial_wfs = wavefunction_batch.size();
    assert(particle_gradient.position_gradient_list.size() == wavefunction_batch.size());
    for (size_t iw = 0; iw < num_trial_wfs; iw++)
      if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
        particle_gradient.position_gradient_list[iw] = wavefunction_batch[iw].computeGradientWithSpin(particle_sets[iw], iat, particle_gradient.spin_gradient_list[iw]);
      else
        particle_gradient.position_gradient_list[iw] = wavefunction_batch[iw].computeGradient(particle_sets[iw], iat);
  }
}

template<OffsetKind CT>
void TrialWFdispatcher::auto_computeRatioGrad(const RefListWithHead<TrialWF>& wavefunction_batch,
                                       const RefListWithHead<ParticleSystem>& particle_sets,
                                       int iat,
                                       std::vector<WaveAmplitude>& ratio_values,
                                       TrialWFGradients<CT>& particle_gradient) const
{
  assert(wavefunction_batch.size() == particle_sets.size());
  if (batched_flag_)
    TrialWF::batch_computeRatioGrad(wavefunction_batch, particle_sets, iat, ratio_values, particle_gradient);
  else
  {
    const int num_trial_wfs = wavefunction_batch.size();
    ratio_values.resize(num_trial_wfs);
    assert(wavefunction_batch.size() == particle_gradient.position_gradient_list.size());
    for (size_t iw = 0; iw < num_trial_wfs; iw++)
      if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
        ratio_values[iw] =
            wavefunction_batch[iw].computeRatioGradWithSpin(particle_sets[iw], iat, particle_gradient.position_gradient_list[iw], particle_gradient.spin_gradient_list[iw]);
      else
        ratio_values[iw] = wavefunction_batch[iw].computeRatioGrad(particle_sets[iw], iat, particle_gradient.position_gradient_list[iw]);
  }
}

void TrialWFdispatcher::auto_evaluateGradLaplacian(const RefListWithHead<TrialWF>& wavefunction_batch,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    bool fullrecompute) const
{
  assert(wavefunction_batch.size() == particle_sets.size());
  if (batched_flag_)
    TrialWF::batch_computeLogGradLap(wavefunction_batch, particle_sets, fullrecompute);
  else
    for (size_t iw = 0; iw < wavefunction_batch.size(); iw++)
      wavefunction_batch[iw].computeLogGradLap(particle_sets[iw], fullrecompute);
}

void TrialWFdispatcher::auto_virtualMoveRatios(const RefListWithHead<TrialWF>& wavefunction_batch,
                                        const RefListWithHead<const ProbeParticleSet>& vp_group,
                                        const RefList<std::vector<ValueType>>& ratio_vec_list,
                                        ComponentFilter ct) const
{
  assert(wavefunction_batch.size() == vp_group.size());
  assert(wavefunction_batch.size() == ratio_vec_list.size());
  if (batched_flag_)
    TrialWF::batch_computeRatios(wavefunction_batch, vp_group, ratio_vec_list, ct);
  else
    for (size_t iw = 0; iw < wavefunction_batch.size(); iw++)
      wavefunction_batch[iw].computeRatios(vp_group[iw], ratio_vec_list[iw], ct);
}

void TrialWFdispatcher::auto_accept_rejectMoveAllParticles(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                       const RefListWithHead<ParticleSystem>& particle_sets,
                                                       const std::vector<bool>& accept_flags) const
{
  if (!batched_flag_)
    throw std::runtime_error(
        "All-particle TrialWF transactions do not support walker serialization within a cohort.");
  TrialWF::batch_commitOrRevertFullMove(wavefunction_batch, particle_sets, accept_flags);
}

void TrialWFdispatcher::auto_recomputeMasked(const RefListWithHead<TrialWF>& wavefunction_batch,
                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                   const std::vector<bool>& rebuild_state) const
{
  assert(wavefunction_batch.size() == particle_sets.size());
  if (batched_flag_)
    TrialWF::batch_rebuildState(wavefunction_batch, particle_sets, rebuild_state);
  else
    for (size_t iw = 0; iw < wavefunction_batch.size(); iw++)
      if (rebuild_state[iw])
        wavefunction_batch[iw].rebuild_state(particle_sets[iw]);
}

void TrialWFdispatcher::auto_setupGroup(const RefListWithHead<TrialWF>& wavefunction_batch,
                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                      int ig) const
{
  assert(wavefunction_batch.size() == particle_sets.size());
  if (batched_flag_)
    TrialWF::batch_setupGroup(wavefunction_batch, particle_sets, ig);
  else
    for (size_t iw = 0; iw < wavefunction_batch.size(); iw++)
      wavefunction_batch[iw].setupGroup(particle_sets[iw], ig);
}

void TrialWFdispatcher::auto_accept_rejectMove(const RefListWithHead<TrialWF>& wavefunction_batch,
                                           const RefListWithHead<ParticleSystem>& particle_sets,
                                           int iat,
                                           const std::vector<bool>& accepted_flags,
                                           bool allow_delayed_update) const
{
  assert(wavefunction_batch.size() == particle_sets.size());
  if (batched_flag_)
    TrialWF::batch_commitOrRevertMove(wavefunction_batch, particle_sets, iat, accepted_flags, allow_delayed_update);
  else
    for (size_t iw = 0; iw < wavefunction_batch.size(); iw++)
      if (accepted_flags[iw])
        wavefunction_batch[iw].commitMove(particle_sets[iw], iat, allow_delayed_update);
      else
        wavefunction_batch[iw].discardMove(iat);
}

void TrialWFdispatcher::auto_finalizeUpdates(const RefListWithHead<TrialWF>& wavefunction_batch) const
{
  if (batched_flag_)
    TrialWF::batch_finishUpdates(wavefunction_batch);
  else
    for (TrialWF& wf : wavefunction_batch)
      wf.finishUpdates();
}

template void TrialWFdispatcher::auto_evaluateGradient<OffsetKind::POS>(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                            const RefListWithHead<ParticleSystem>& particle_sets,
                                                            int iat,
                                                            TrialWFGradients<OffsetKind::POS>& particle_gradient) const;
template void TrialWFdispatcher::auto_evaluateGradient<OffsetKind::SPIN_AUGMENTED>(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                                 int iat,
                                                                 TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& particle_gradient) const;
template void TrialWFdispatcher::auto_computeRatioGrad<OffsetKind::POS>(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                                 int iat,
                                                                 std::vector<WaveAmplitude>& ratio_values,
                                                                 TrialWFGradients<OffsetKind::POS>& particle_gradient) const;
template void TrialWFdispatcher::auto_computeRatioGrad<OffsetKind::SPIN_AUGMENTED>(
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets,
    int iat,
    std::vector<WaveAmplitude>& ratio_values,
    TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& particle_gradient) const;

}
