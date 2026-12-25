
#include "Cohort.h"
#include "MCHamiltonians/MCHamiltonian.h"


namespace simlib
{
Cohort::Cohort(EstimatorHubBlocked& emb,
             const WalkerResourceSet& walker_resources,
             const ParticleSystem& particle_set,
             const TrialWF& twf,
             const MCHamiltonian& ham)
    : walker_resource_set_(walker_resources), estimator_manager_cohort_(emb)
{
  if (emb.anyListenerRequired())
  {
    ParticleSystem pset_scratch(particle_set);
    OwnedPtr<TrialWF> scratch_trial_wf(twf.makeReplica(pset_scratch));
    OwnedPtr<MCHamiltonian> scratch_hamiltonian(ham.makeReplica(pset_scratch, *scratch_trial_wf));
    RefListWithHead<MCHamiltonian> ham_batch{*scratch_hamiltonian, {*scratch_hamiltonian}};
    WorkspaceTeamLock<MCHamiltonian> scratch_hamiltonian_lock(walker_resource_set_.hamiltonian_shared, ham_batch);
    estimator_manager_cohort_.attachListeners(ham_batch);
  }
}

Cohort::~Cohort() = default;

void Cohort::reserve(int cohort_size)
{
  auto reserveCapacity = [cohort_size](auto& target_list) { target_list.reserve(cohort_size); };
  reserveCapacity(walker_handles_);
  reserveCapacity(walker_electron_refs_);
  reserveCapacity(walker_trial_wfs_);
  reserveCapacity(walker_hamiltonian_slots_);
}

void Cohort::emptyWalkerLists()
{
  walker_handles_.clear();
  walker_electron_refs_.clear();
  walker_trial_wfs_.clear();
  walker_hamiltonian_slots_.clear();
}

void Cohort::enrollWalker(LatticeWalker& walker, ParticleSystem& electron_particle_set, TrialWF& twf, MCHamiltonian& walker_hamiltonian)
{
  walker_handles_.push_back(walker);
  walker_electron_refs_.push_back(electron_particle_set);
  walker_trial_wfs_.push_back(twf);
  walker_hamiltonian_slots_.push_back(walker_hamiltonian);
};

void Cohort::attachLogRecorder(std::unique_ptr<WalkerTraceCollector>&& log_recorder)
{
  walker_log_recorder_ = std::move(log_recorder);
}

void Cohort::recordStepWalkerLog(int step_counter)
{
  if (!walker_log_recorder_)
    return;

  for (int iw = 0; iw < size(); ++iw)
    walker_log_recorder_->merge_tallies(walker_handles_[iw], walker_electron_refs_[iw], walker_trial_wfs_[iw], walker_hamiltonian_slots_[iw],
                             step_counter);
}

RefList<WalkerTraceCollector> Cohort::listWalkerLogRecorders(const OwnedPtrList<Cohort>& cohorts)
{
  RefList<WalkerTraceCollector> refs;
  for (auto& cohort : cohorts)
    if (cohort && cohort->walker_log_recorder_)
      refs.push_back(*cohort->walker_log_recorder_);
  return refs;
}

void Cohort::assignRandomGenerator(RngInterface<FullReal>& rng)
{
  for (MCHamiltonian& ham : walker_hamiltonian_slots_)
    ham.attachRandomSource(&rng);
}

void Cohort::beginBlock(int steps_in_block)
{
  accepted_count_ = 0;
  rejected_count_ = 0;
  nonlocal_accepted_count_ = 0;
  estimator_manager_cohort_.beginBlock(steps_in_block);
  if (walker_log_recorder_)
    walker_log_recorder_->beginBlock();
}

void Cohort::closeBlockAccumulation() { estimator_manager_cohort_.closeBlockAccumulation(); }

}
