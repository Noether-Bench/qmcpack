
#include <cmath>
#include <numeric>

#include "WalkerPool.h"
#include "Transport/UniformAbortError.h"
#include "CPU/math.hpp"
#include "ConfigDefs.h"
#include "Threading/ParallelRunner.hpp"
#include "Transport/CollectiveOps.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCHamiltonians/MCHamiltonian.h"

namespace simlib
{
WalkerPool::WalkerPool(int process_total,
                           int local_rank_id,
                           ParticleSystem& electron_particle_set,
                           TrialWF& psi_model,
                           MCHamiltonian& walker_hamiltonian)
    : trial_state_(psi_model), primary_particle_set_(electron_particle_set), primary_hamiltonian_(walker_hamiltonian), rank_count_(process_total), process_id_(local_rank_id)
{}

WalkerPool::~WalkerPool() = default;

void WalkerPool::splitWalkersByMultiplicity()
{
  auto source_walkers = ownedAsRefList(live_walkers_);
  for (LatticeWalker& source_walker : source_walkers)
  {
    int replica_count = static_cast<int>(source_walker.CopyCount);
    while (replica_count > 1)
    {
      auto walker_bundle = acquireWalkerSlot();
      auto walker_serial         = walker_bundle.walker.fetchWalkerId();
      walker_bundle.walker = source_walker;
      walker_bundle.walker.setSourceSerial(walker_bundle.walker.fetchWalkerId());
      walker_bundle.walker.setReplicaSerial(walker_serial);
      walker_bundle.walker.CopyCount = 1.0;
      source_walker.CopyCount -= 1.0;
      replica_count--;
    }
  }
}

void WalkerPool::populateWalkers(IndexInteger walker_population, const ReplicaConfigurations& walker_config_set, WorkFloatType reserve)
{
  assert(reserve >= 1.0);
  IndexInteger reserved_capacity = static_cast<IndexInteger>(walker_population * reserve);

  primary_particle_set_.PropertyStore.resize(1, primary_particle_set_.PropertyTable.size());

  live_walkers_.resize(reserved_capacity);
  walker_electron_sets_.resize(reserved_capacity);
  walker_trial_states_.resize(reserved_capacity);
  walker_hamiltonian_slots_.resize(reserved_capacity);

  outputControl.pause();

  std::vector<long> walker_id_list(reserved_capacity, 0);
  for (size_t iw = 0; iw < walker_population; iw++)
    walker_id_list[iw] = issueWalkerId();

#pragma omp parallel for shared(walker_id_list)
  for (size_t iw = 0; iw < reserved_capacity; iw++)
  {
    if (const auto active_walker_count = walker_config_set.getLiveWalkerCount())
    {
      live_walkers_[iw] = std::make_unique<LatticeWalker>(*walker_config_set[iw % active_walker_count]);
      live_walkers_[iw]->setSourceSerial(-1 * walker_config_set[iw % active_walker_count]->fetchWalkerId());
      live_walkers_[iw]->setReplicaSerial(walker_id_list[iw]);
    }
    else
    {
      live_walkers_[iw] = std::make_unique<LatticeWalker>(walker_id_list[iw], 0  , primary_particle_set_.particleCount());
      live_walkers_[iw]->R     = primary_particle_set_.R;
      live_walkers_[iw]->spin_moves = primary_particle_set_.spin_moves;
    }

    live_walkers_[iw]->PropertyStore = primary_particle_set_.PropertyStore;
    live_walkers_[iw]->declareWalkerFields();
    live_walkers_[iw]->WfStorage.allocate();

    walker_electron_sets_[iw]  = std::make_unique<ParticleSystem>(primary_particle_set_);
    walker_trial_states_[iw] = trial_state_.makeReplica(*walker_electron_sets_[iw]);
    walker_hamiltonian_slots_[iw] =
        primary_hamiltonian_.makeReplica(*walker_electron_sets_[iw], *walker_trial_states_[iw]);
  };

  outputControl.unmute();

  local_walker_count_ = reserved_capacity;

  IndexInteger walkers_to_remove = reserved_capacity - walker_population;
  for (int i = 0; i < walkers_to_remove; ++i)
    retireLastWalker();
}

long WalkerPool::issueWalkerId() { return walker_creation_count_++ * rank_count_ + process_id_ + 1; }

WalkerBundle WalkerPool::walkerRefAt(const size_t index)
{ return {*live_walkers_[index], *walker_electron_sets_[index], *walker_trial_states_[index]}; }

std::vector<WalkerBundle> WalkerPool::list_walker_refs()
{
  std::vector<WalkerBundle> walker_bundle;
  for (int iw = 0; iw < live_walkers_.size(); ++iw)
  {
    walker_bundle.emplace_back(*live_walkers_[iw], *walker_electron_sets_[iw], *walker_trial_states_[iw]);
  }
  return walker_bundle;
}

WalkerBundle WalkerPool::acquireWalkerSlot()
{
  ++local_walker_count_;
  outputControl.pause();

  if (retired_walkers_.size() > 0)
  {
    live_walkers_.push_back(std::move(retired_walkers_.back()));
    retired_walkers_.pop_back();
    walker_electron_sets_.push_back(std::move(retired_walker_particle_sets_.back()));
    retired_walker_particle_sets_.pop_back();
    walker_trial_states_.push_back(std::move(retired_walker_trial_states_.back()));
    retired_walker_trial_states_.pop_back();
    walker_hamiltonian_slots_.push_back(std::move(retired_walker_hamiltonians_.back()));
    retired_walker_hamiltonians_.pop_back();
    live_walkers_.back()->LineageDepth   = 0;
    live_walkers_.back()->Age          = 0;
    live_walkers_.back()->CopyCount = 1.0;
    live_walkers_.back()->BranchWeight       = 1.0;
    live_walkers_.back()->setReplicaSerial(issueWalkerId());
  }
  else
  {
    outputControl.unmute();
    auto walker_serial = issueWalkerId();
    run_debug() << "Spawning a walker (ID " << walker_serial << ") triggers living walker ordinal " << live_walkers_.size()
                << " allocation. This happens when population starts to fluctuate at the begining of a run "
                << "but infrequently when the fluctuation stablizes." << std::endl;
    live_walkers_.push_back(std::make_unique<LatticeWalker>(*(live_walkers_.back()), walker_serial, 0));

    outputControl.pause();

    walker_electron_sets_.emplace_back(std::make_unique<ParticleSystem>(primary_particle_set_));
    walker_trial_states_.emplace_back(trial_state_.makeReplica(*walker_electron_sets_.back()));
    walker_hamiltonian_slots_.emplace_back(
        primary_hamiltonian_.makeReplica(*walker_electron_sets_.back(), *walker_trial_states_.back()));
    live_walkers_.back()->CopyCount = 1.0;
    live_walkers_.back()->BranchWeight       = 1.0;
  }
  outputControl.unmute();
  return {*live_walkers_.back().get(), *walker_electron_sets_.back().get(), *walker_trial_states_.back().get()};
}

void WalkerPool::retireLastWalker()
{
  --local_walker_count_;
  retired_walkers_.push_back(std::move(live_walkers_.back()));
  live_walkers_.pop_back();
  retired_walker_particle_sets_.push_back(std::move(walker_electron_sets_.back()));
  walker_electron_sets_.pop_back();
  retired_walker_trial_states_.push_back(std::move(walker_trial_states_.back()));
  walker_trial_states_.pop_back();
  retired_walker_hamiltonians_.push_back(std::move(walker_hamiltonian_slots_.back()));
  walker_hamiltonian_slots_.pop_back();
}
void WalkerPool::retireWalker(LatticeWalker& walker)
{
  auto it_walker = live_walkers_.begin();
  auto it_particle_set   = walker_electron_sets_.begin();
  auto it_trial_wf    = walker_trial_states_.begin();
  auto it_hamiltonian    = walker_hamiltonian_slots_.begin();
  while (it_walker != live_walkers_.end())
  {
    if (&walker == (*it_walker).get())
    {
      retired_walkers_.push_back(std::move(*it_walker));
      live_walkers_.erase(it_walker);
      retired_walker_particle_sets_.push_back(std::move(*it_particle_set));
      walker_electron_sets_.erase(it_particle_set);
      retired_walker_trial_states_.push_back(std::move(*it_trial_wf));
      walker_trial_states_.erase(it_trial_wf);
      retired_walker_hamiltonians_.push_back(std::move(*it_hamiltonian));
      walker_hamiltonian_slots_.erase(it_hamiltonian);
      --local_walker_count_;
      return;
    }
    ++it_walker;
    ++it_particle_set;
    ++it_trial_wf;
    ++it_hamiltonian;
  }
  throw std::runtime_error("Attempt to kill nonexistent walker in WalkerPool!");
}

void WalkerPool::exchangeWalkerCounts(MpiContext& comm)
{
  std::vector<IndexInteger> walker_counts_by_rank(comm.size(), 0);

  walker_counts_by_rank[comm.rank()] = local_walker_count_;
  comm.reduce_across_ranks(walker_counts_by_rank);

  global_walker_total_ = std::accumulate(walker_counts_by_rank.begin(), walker_counts_by_rank.end(), 0);
}

std::pair<WalkerPool::FullReal, WalkerPool::FullReal> WalkerPool::estimateGlobalEnergyMoments(MpiContext& comm, bool verify_weights) const
{
  std::vector<FullReal> weighted_moment_sums(verify_weights ? 4 : 3, 0.0);
  for (int iw = 0; iw < walker_electron_sets_.size(); iw++)
  {
    auto w = live_walkers_[iw]->BranchWeight;
    auto e = walker_hamiltonian_slots_[iw]->getCurrentEnergy();
    if (verify_weights && (!simlib::isfinite(w) || w < 0))
    {
      weighted_moment_sums[3] = 1;
      continue;
    }
    weighted_moment_sums[0] += w;
    weighted_moment_sums[1] += w * e;
    weighted_moment_sums[2] += w * e * e;
  }

  comm.reduce_across_ranks(weighted_moment_sums);
  if (verify_weights &&
      (weighted_moment_sums[3] != 0 ||
       !simlib::isfinite(weighted_moment_sums[0]) ||
       weighted_moment_sums[0] <= 0 ||
       !simlib::isfinite(weighted_moment_sums[1]) ||
       !simlib::isfinite(weighted_moment_sums[2])))
    throw UniformAbortError("WalkerPool: invalid fixed-walker_ensemble DMC weights or energy moments.");
  const FullReal population_energy = weighted_moment_sums[1] / weighted_moment_sums[0];
  const FullReal sample_variance   = weighted_moment_sums[2] / weighted_moment_sums[0] - population_energy * population_energy;
  return {population_energy, sample_variance};
}

void WalkerPool::validateWalkerContainerSizes() const
{
  const size_t expected_live_count = local_walker_count_;
  if (live_walkers_.size() != expected_live_count)
    throw std::runtime_error("live_walkers_ has inconsistent size");
  if (walker_electron_sets_.size() != expected_live_count)
    throw std::runtime_error("walker_electron_sets_ has inconsistent size");
  if (walker_trial_states_.size() != expected_live_count)
    throw std::runtime_error("walker_trial_states_ has inconsistent size");
  if (walker_trial_states_.size() != expected_live_count)
    throw std::runtime_error("walker_trial_states_ has inconsistent size");
  if (walker_hamiltonian_slots_.size() != expected_live_count)
    throw std::runtime_error("walker_hamiltonian_slots_ has inconsistent size");

  const size_t retired_walker_count = retired_walkers_.size();
  if (retired_walker_particle_sets_.size() != retired_walker_count)
    throw std::runtime_error("retired_walker_particle_sets_ has inconsistent size");
  if (retired_walker_trial_states_.size() != retired_walker_count)
    throw std::runtime_error("retired_walker_trial_states_ has inconsistent size");
  if (retired_walker_trial_states_.size() != retired_walker_count)
    throw std::runtime_error("retired_walker_trial_states_ has inconsistent size");
  if (retired_walker_hamiltonians_.size() != retired_walker_count)
    throw std::runtime_error("retired_walker_hamiltonians_ has inconsistent size");
}

void WalkerPool::exportWalkerConfigurations(ReplicaConfigurations& walker_config_set)
{
  walker_config_set.resize(walker_electron_sets_.size(), primary_particle_set_.particleCount());
  for (int iw = 0; iw < walker_electron_sets_.size(); iw++)
  {
    walker_config_set[iw]->R      = live_walkers_[iw]->R;
    walker_config_set[iw]->spin_moves  = live_walkers_[iw]->spin_moves;
    walker_config_set[iw]->G      = live_walkers_[iw]->G;
    walker_config_set[iw]->L      = live_walkers_[iw]->L;
    walker_config_set[iw]->BranchWeight = live_walkers_[iw]->BranchWeight;
    walker_config_set[iw]->setReplicaSerial(live_walkers_[iw]->fetchWalkerId());
    walker_config_set[iw]->setSourceSerial(live_walkers_[iw]->getSourceSerial());
  }
}
}
