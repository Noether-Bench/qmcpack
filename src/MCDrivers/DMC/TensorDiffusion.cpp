
#include "TensorDiffusion.h"

#include <algorithm>
#include <cassert>

#include "Collections/CoreContainers/FullTensorOps.h"
#include "MCDrivers/DriftScaling.h"

namespace simlib
{
void TensorDiffusion::MoveScratch::resize(size_t walker_population)
{
  if (proposal_ok.size() == walker_population)
  {
    assert(walker_reject_flags.size() == walker_population);
    assert(walker_tensors.size() == walker_population);
    assert(drift_shift.size() == walker_population);
    return;
  }

  walker_reject_flags.resize(walker_population, false);
  proposal_ok.resize(walker_population);
  walker_tensors.resize(walker_population);
  drift_shift.resize(walker_population);
}

TensorDiffusion::PointVec TensorDiffusion::computeCorrectedDrift(WorkFloatType timestep_over_mass,
                                                     const SpatialDeriv& log_psi_gradient,
                                                     const SpatialTensor& diffusion_matrix,
                                                     PointVec drift_offset)
{
  PointVec log_grad;
  computeTensorScaledDrift(diffusion_matrix, drift_offset, timestep_over_mass, log_psi_gradient, log_grad);
  return log_grad;
}

void TensorDiffusion::applyDiffusionStep(const SpatialTensor& diffusion_matrix,
                               PointVec& noise_draw,
                               PointVec& proposed_step)
{
  noise_draw = dot(lowerFactor(diffusion_matrix), noise_draw);
  proposed_step += noise_draw;
}

void TensorDiffusion::stageProposal(const TimeStepScales<WorkFloatType, OffsetKind::POS>& tau_params,
                              const TrialWFGradients<OffsetKind::POS>& grads_current,
                              int iat,
                              const CohortRefs& cohort_refs,
                              MoveOffsets<OffsetKind::POS>& noise_draws,
                              MoveOffsets<OffsetKind::POS>& proposed_steps,
                              std::vector<WorkFloatType>& log_green_fwd,
                              std::vector<bool>& move_valid_flags,
                              MoveScratch& workspace)
{
  const size_t walker_population = cohort_refs.walker_electron_sets.size();
  assert(cohort_refs.hamiltonian_per_walker.size() == walker_population);
  assert(noise_draws.position_keys.size() == walker_population);
  assert(proposed_steps.position_keys.size() == walker_population);
  assert(grads_current.position_gradient_list.size() == walker_population);
  assert(log_green_fwd.size() == walker_population);
  assert(move_valid_flags.size() == walker_population);

  workspace.resize(walker_population);

  for (auto& step_vector : noise_draws.position_keys)
    step_vector *= tau_params.sqrt_timestep;
  std::transform(noise_draws.position_keys.begin(), noise_draws.position_keys.end(), log_green_fwd.begin(),
                 [half_inv_tau = tau_params.inv_twice_timestep](const PointVec& step_vector) {
                   return -half_inv_tau * dot(step_vector, step_vector);
                 });

  cohort_refs.hamiltonian_batcher.auto_computeL2DK(cohort_refs.hamiltonian_per_walker, cohort_refs.walker_electron_sets, iat, workspace.walker_tensors,
                                  workspace.drift_shift);

  for (size_t iw = 0; iw < walker_population; ++iw)
    proposed_steps.position_keys[iw] =
        computeCorrectedDrift(tau_params.timestep_over_mass, grads_current.position_gradient_list[iw], workspace.walker_tensors[iw],
                           workspace.drift_shift[iw]);

  cohort_refs.particle_batcher.auto_makeMove(cohort_refs.walker_electron_sets, iat, proposed_steps, move_valid_flags);
  for (size_t iw = 0; iw < walker_population; ++iw)
    workspace.proposal_ok[iw] = move_valid_flags[iw];
  cohort_refs.hamiltonian_batcher.auto_computeL2D(cohort_refs.hamiltonian_per_walker, cohort_refs.walker_electron_sets, iat, workspace.walker_tensors);
  cohort_refs.particle_batcher.auto_accept_rejectMove<OffsetKind::POS>(cohort_refs.walker_electron_sets, iat, workspace.walker_reject_flags);

  for (size_t iw = 0; iw < walker_population; ++iw)
    applyDiffusionStep(workspace.walker_tensors[iw], noise_draws.position_keys[iw],
                 proposed_steps.position_keys[iw]);
}

void TensorDiffusion::maskInvalidMoves(std::vector<bool>& move_valid_flags, const MoveScratch& workspace)
{
  assert(move_valid_flags.size() == workspace.proposal_ok.size());
  for (size_t iw = 0; iw < move_valid_flags.size(); ++iw)
    move_valid_flags[iw] = move_valid_flags[iw] && workspace.proposal_ok[iw];
}
}
