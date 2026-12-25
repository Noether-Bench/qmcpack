
#ifndef SIMLIB_COHORT_H
#define SIMLIB_COHORT_H

#include <vector>
#include "MCDrivers/Population/WalkerPool.h"
#include "DefaultRng.h"
#include "WalkerResources.h"
#include "Measurements/EstimatorHubCohort.h"
#include "MCDrivers/Tracing/WalkerTraceCollector.h"

namespace simlib
{
class WorkspacePool;
class EstimatorHubBlocked;
class WalkerTraceCollector;

class Cohort
{
public:
  using LatticeWalker        = WalkerPool::LatticeWalker;
  using SpatialDeriv         = MCTraits::SpatialDeriv;
  using WorkFloatType         = MCTraits::WorkFloatType;
  using FullReal = MCTraits::FullReal;
  Cohort(EstimatorHubBlocked& emb,
        const WalkerResourceSet& walker_resources,
        const ParticleSystem& particle_set,
        const TrialWF& twf,
        const MCHamiltonian& prototype_hamiltonian);
  ~Cohort();
  void reserve(int cohort_size);
  void beginRun() {}
  void beginBlock(int step_count);
  void closeBlockAccumulation();

  EstimatorHubCohort& get_estimator_manager_cohort() { return estimator_manager_cohort_; }
  void enrollWalker(LatticeWalker& walker, ParticleSystem& electron_particle_set, TrialWF& twf, MCHamiltonian& walker_hamiltonian);

  void emptyWalkerLists();

  void accumulate(RngInterface<FullReal>& rng)
  {
    if (this->size() == 0)
      return;
    estimator_manager_cohort_.accumulate(walker_handles_, walker_electron_refs_, walker_trial_wfs_, walker_hamiltonian_slots_, rng);
  }

  void attachLogRecorder(std::unique_ptr<WalkerTraceCollector>&&);
  void recordStepWalkerLog(int step_counter);

  void assignRandomGenerator(RngInterface<FullReal>& rng);

  auto beginWalkerHandles() { return walker_handles_.begin(); }
  auto endWalkerHandles() { return walker_handles_.end(); }
  auto beginTrialWfs() { return walker_trial_wfs_.begin(); }
  auto endTrialWfs() { return walker_trial_wfs_.end(); }
  auto beginParticleSets() { return walker_electron_refs_.begin(); }
  auto endParticleSets() { return walker_electron_refs_.end(); }

  const RefList<LatticeWalker>& get_walker_handles() const { return walker_handles_; }
  const RefList<ParticleSystem>& get_walker_particle_sets() const { return walker_electron_refs_; }
  const RefList<TrialWF>& get_walker_trial_wfs() const { return walker_trial_wfs_; }
  const RefList<MCHamiltonian>& get_walker_hamiltonian_slots() const { return walker_hamiltonian_slots_; }
  const EstimatorHubCohort& get_estimator_manager_cohort() const { return estimator_manager_cohort_; }
  unsigned long get_nonlocal_accepted_count() { return nonlocal_accepted_count_; }
  unsigned long get_accepted_count() { return accepted_count_; }
  unsigned long get_rejected_count() { return rejected_count_; }
  WalkerResourceSet& sharedResourceSet() { return walker_resource_set_; }
  int size() const { return walker_handles_.size(); }
  void markRejected() { ++rejected_count_; }
  void markAccepted() { ++accepted_count_; }
  void markRejectedBatch(int particle_batch_size) { rejected_count_ += particle_batch_size; }
  void markAcceptedBatch(int particle_batch_size) { accepted_count_ += particle_batch_size; }
  void markNonlocalAccepted(int n = 1) { nonlocal_accepted_count_ += n; }

  static RefList<WalkerTraceCollector> listWalkerLogRecorders(const OwnedPtrList<Cohort>& cohorts);

private:
  RefList<LatticeWalker> walker_handles_;
  RefList<ParticleSystem> walker_electron_refs_;
  RefList<TrialWF> walker_trial_wfs_;
  RefList<MCHamiltonian> walker_hamiltonian_slots_;

  WalkerResourceSet walker_resource_set_;
  EstimatorHubCohort estimator_manager_cohort_;
  std::unique_ptr<WalkerTraceCollector> walker_log_recorder_;

  unsigned long rejected_count_          = 0;
  unsigned long accepted_count_          = 0;
  unsigned long nonlocal_accepted_count_ = 0;
};

}
#endif
