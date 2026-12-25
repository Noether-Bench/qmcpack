
#include "EstimatorHubCohort.h"

namespace simlib
{
EstimatorHubCohort::EstimatorHubCohort(EstimatorHubBlocked& em)
{
  principal_estimator_ = OwnedPtr<ScalarTallyBase>(em.principal_estimator_->clone());
  for (const auto& est : em.single_ests_)
    single_estimators_.emplace_back(est->clone());
  for (const auto& src_op_est : em.general_ests_)
    general_ests_.emplace_back(src_op_est->cloneForCohort());
}

void EstimatorHubCohort::accumulate(const RefList<LatticeWalker>& walker_list,
                                       const RefList<ParticleSystem>& walker_particle_sets,
                                       const RefList<TrialWF>& trial_wf_refs,
                                       const RefList<MCHamiltonian>& hamiltonian_refs,
                                       RngInterface<FullReal>& rng)
{
  block_sample_count_ += walker_list.size();
  for (LatticeWalker& current_walker : walker_list)
    block_total_weight_ += current_walker.BranchWeight;
  principal_estimator_->accumulate(walker_list);
  int scalar_est_count = single_estimators_.size();
  for (int i = 0; i < scalar_est_count; ++i)
    single_estimators_[i]->accumulate(walker_list);
  for (int i = 0; i < general_ests_.size(); ++i)
    general_ests_[i]->accumulate(walker_list, walker_particle_sets, trial_wf_refs, hamiltonian_refs, rng);
}

void EstimatorHubCohort::attachListeners(const RefListWithHead<MCHamiltonian>& ham_batch)
{
  for (auto& built_est : general_ests_)
    if (built_est->needsListener())
      built_est->attachListeners(ham_batch.getHead());
}

void EstimatorHubCohort::beginBlock(int step_count)
{
  for (auto& estimator_entry : general_ests_)
    estimator_entry->beginBlock(step_count);
  block_sample_count_ = 0.0;
  block_total_weight_      = 0.0;
}

void EstimatorHubCohort::closeBlockAccumulation()
{
  for (auto& estimator_entry : general_ests_)
    estimator_entry->closeBlockAccumulation();
}


}
