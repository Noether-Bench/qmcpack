
#ifndef SIMLIB_WALKERPOOL_H
#define SIMLIB_WALKERPOOL_H

#include <iterator>
#include <vector>
#include <memory>
#include <utility>

#include "ConfigDefs.h"
#include "SpatialSets/ParticleSystem.h"
#include "ParticleCommon/ParticleArray.h"
#include "SpatialSets/Walkers/Replica.h"
#include "SpatialSets/Walkers/ReplicaConfigurations.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCDrivers/Population/WalkerBundle.h"
#include "CoreContainers/CoreVector.h"
#include "MiscTools/SplitEvenly.h"

namespace optimize
{
struct OptimizableParams;
}

namespace simlib
{
class MCHamiltonian;
class WalkerPool
{
public:
  using LatticeWalker        = Replica<MCTraits, ParticleOnLatticeTraits>;
  using WorkFloatType         = MCTraits::WorkFloatType;
  using PropertyStore       = LatticeWalker::PropertyTable_t;
  using IndexInteger        = MCTraits::IndexInteger;
  using FullReal = MCTraits::FullReal;

private:
  EnsembleStatsData<MCTraits::FullReal> ensemble_averages_;

  IndexInteger global_walker_total_ = 0;
  IndexInteger local_walker_count_  = 0;
  IndexInteger sample_capacity_        = 0;
  IndexInteger population_goal_  = 0;
  IndexInteger sample_goal_     = 0;

  OwnedPtrList<LatticeWalker> live_walkers_;
  OwnedPtrList<LatticeWalker> retired_walkers_;

  TrialWF& trial_state_;
  ParticleSystem& primary_particle_set_;
  MCHamiltonian& primary_hamiltonian_;
  OwnedPtrList<ParticleSystem> walker_electron_sets_;
  OwnedPtrList<TrialWF> walker_trial_states_;
  OwnedPtrList<MCHamiltonian> walker_hamiltonian_slots_;

  OwnedPtrList<ParticleSystem> retired_walker_particle_sets_;
  OwnedPtrList<TrialWF> retired_walker_trial_states_;
  OwnedPtrList<MCHamiltonian> retired_walker_hamiltonians_;

  const int rank_count_;
  const int process_id_;
  int walker_creation_count_ = 0;

public:
  WalkerPool(int process_total,
               int local_rank_id,
               ParticleSystem& electron_particle_set,
               TrialWF& psi_model,
               MCHamiltonian& primary_hamiltonian_);

  ~WalkerPool();
  WalkerPool(WalkerPool&)            = delete;
  WalkerPool& operator=(WalkerPool&) = delete;
  WalkerPool(WalkerPool&&)           = default;

  WalkerBundle acquireWalkerSlot();
  void retireWalker(LatticeWalker&);
  void retireLastWalker();

  void populateWalkers(IndexInteger walker_population, const ReplicaConfigurations& walker_config_set, WorkFloatType reserve = 1.0);

  template<typename CONSUMER_T>
  void rebalanceWalkers(CONSUMER_T& walker_cohorts)
  {
    auto walkers_per_cohort = splitEvenly(live_walkers_.size(), walker_cohorts.size());

    auto walker_slot = 0;
    for (int i = 0; i < walker_cohorts.size(); ++i)
    {
      walker_cohorts[i]->emptyWalkerLists();
      for (int j = 0; j < walkers_per_cohort[i]; ++j)
      {
        walker_cohorts[i]->enrollWalker(*live_walkers_[walker_slot], *walker_electron_sets_[walker_slot],
                                       *walker_trial_states_[walker_slot], *walker_hamiltonian_slots_[walker_slot]);
        ++walker_slot;
      }
    }
  }

  void splitWalkersByMultiplicity();

  void exchangeWalkerCounts(MpiContext& comm);
  std::pair<FullReal, FullReal> estimateGlobalEnergyMoments(MpiContext& comm, bool verify_weights = false) const;


  void set_global_walker_count(IndexInteger global_population) { global_walker_total_ = global_population; }
  void set_local_walker_count(IndexInteger local_walker_total) { local_walker_count_ = local_walker_total; }
  void set_population_goal(IndexInteger pop) { population_goal_ = pop; }
  void set_sample_goal(IndexInteger draw_total) { sample_goal_ = draw_total; }
  int get_rank_count() const { return rank_count_; }
  int get_rank_id() const { return process_id_; }
  IndexInteger get_global_population() const { return global_walker_total_; }
  IndexInteger get_local_walker_count() const { return local_walker_count_; }
  IndexInteger get_sample_limit() const { return sample_capacity_; }
  IndexInteger get_population_goal() const { return population_goal_; }
  IndexInteger get_sample_goal() const { return sample_goal_; }
  const ParticleSystem& get_primary_electrons() const { return primary_particle_set_; }
  ParticleSystem& get_primary_electrons() { return primary_particle_set_; }
  const TrialWF& get_primary_trial_wf() const { return trial_state_; }
  TrialWF& get_primary_trial_wf() { return trial_state_; }
  MCHamiltonian& get_primary_hamiltonian() { return primary_hamiltonian_; }
  OwnedPtrList<LatticeWalker>& get_walker_handles() { return live_walkers_; }
  const OwnedPtrList<LatticeWalker>& get_walker_handles() const { return live_walkers_; }
  const OwnedPtrList<LatticeWalker>& get_retired_walkers() const { return retired_walkers_; }
  OwnedPtrList<ParticleSystem>& get_particle_sets() { return walker_electron_sets_; }
  OwnedPtrList<TrialWF>& get_trial_wfs() { return walker_trial_states_; }
  OwnedPtrList<TrialWF>& get_retired_trial_wfs() { return retired_walker_trial_states_; }
  OwnedPtrList<MCHamiltonian>& get_hamiltonian_list() { return walker_hamiltonian_slots_; }
  OwnedPtrList<MCHamiltonian>& get_retired_hamiltonians() { return retired_walker_hamiltonians_; }
  void store_ensemble_stats(const EnsembleStatsData<MCTraits::FullReal>& ensemble_averages)
  { ensemble_averages_ = ensemble_averages; }

  WalkerBundle walkerRefAt(size_t walker_slot);

  std::vector<WalkerBundle> list_walker_refs();


  void validateWalkerContainerSizes() const;

  void exportWalkerConfigurations(ReplicaConfigurations& walker_config_set);

private:
  long issueWalkerId();
};

}

#endif
