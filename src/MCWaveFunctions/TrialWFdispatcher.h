

#ifndef SIMLIB_TRIAL_WF_DISPATCHER_H
#define SIMLIB_TRIAL_WF_DISPATCHER_H

#include "TrialWF.h"
#include "TrialWFGradients.hpp"

namespace simlib
{
class TrialWFdispatcher
{
public:
  using WaveAmplitude    = TrialWF::WaveAmplitude;
  using ComponentFilter = TrialWF::ComponentFilter;
  using ValueType   = TrialWF::ValueType;
  using SpatialDeriv    = TrialWF::SpatialDeriv;
  using ComplexNumber     = TrialWF::ComplexNum;

  TrialWFdispatcher(bool batched_flag);

  void auto_computeLogPsi(const RefListWithHead<TrialWF>& wavefunction_batch,
                        const RefListWithHead<ParticleSystem>& particle_sets) const;

  void auto_computeLogPsiAllParticles(const RefListWithHead<TrialWF>& wavefunction_batch,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    const std::vector<bool>& active_particle_mask) const;

  void auto_accept_rejectMoveAllParticles(const RefListWithHead<TrialWF>& wavefunction_batch,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          const std::vector<bool>& accept_flags) const;

  void auto_recomputeMasked(const RefListWithHead<TrialWF>& wavefunction_batch,
                      const RefListWithHead<ParticleSystem>& particle_sets,
                      const std::vector<bool>& rebuild_state) const;

  void auto_computeRatio(const RefListWithHead<TrialWF>& wavefunction_batch,
                      const RefListWithHead<ParticleSystem>& particle_sets,
                      int iat,
                      std::vector<WaveAmplitude>& ratio_values,
                      ComponentFilter ct = ComponentFilter::ALL) const;

  void auto_setupGroup(const RefListWithHead<TrialWF>& wavefunction_batch,
                         const RefListWithHead<ParticleSystem>& particle_sets,
                         int ig) const;

  template<OffsetKind CT>
  void auto_evaluateGradient(const RefListWithHead<TrialWF>& wavefunction_batch,
                     const RefListWithHead<ParticleSystem>& particle_sets,
                     int iat,
                     TrialWFGradients<CT>& particle_gradient) const;

  template<OffsetKind CT>
  void auto_computeRatioGrad(const RefListWithHead<TrialWF>& wavefunction_batch,
                          const RefListWithHead<ParticleSystem>& particle_sets,
                          int iat,
                          std::vector<WaveAmplitude>& ratio_values,
                          TrialWFGradients<CT>& particle_gradient) const;

  void auto_accept_rejectMove(const RefListWithHead<TrialWF>& wavefunction_batch,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              int iat,
                              const std::vector<bool>& accepted_flags,
                              bool allow_delayed_update) const;

  void auto_finalizeUpdates(const RefListWithHead<TrialWF>& wavefunction_batch) const;

  void auto_evaluateGradLaplacian(const RefListWithHead<TrialWF>& wavefunction_batch,
                       const RefListWithHead<ParticleSystem>& particle_sets,
                       bool fullrecompute) const;

  void auto_virtualMoveRatios(const RefListWithHead<TrialWF>& wavefunction_batch,
                           const RefListWithHead<const ProbeParticleSet>& vp_group,
                           const RefList<std::vector<ValueType>>& ratio_vec_list,
                           ComponentFilter ct) const;

private:
  bool batched_flag_;
};
}

#endif
