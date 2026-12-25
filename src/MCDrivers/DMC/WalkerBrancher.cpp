

#include <array>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <numeric>
#include <sstream>

#include "WalkerBrancher.h"
#include "MCDrivers/Population/WalkerSlots.h"
#include "CoreData/XmlParamTable.h"
#include "type_traits/template_kinds.hpp"
#include "MCWaveFunctions/TrialWF.h"
#include "Transport/UniformAbortError.h"
#include "CPU/math.hpp"

namespace simlib
{
using WP = WalkerSlots::SlotIndex;

enum Brancher_Timers
{
  BRANCHER_resample,
  BRANCHER_skew,
  BRANCHER_pre_exchange,
  BRANCHER_clone,
  BRANCHER_refresh,
  BRANCHER_global_sum,
  BRANCHER_redistribute,
  BRANCHER_transmit,
  BRANCHER_receive,
};

TimerLabelList_t<Brancher_Timers> WalkerBrancherTimerNames = {{BRANCHER_resample, "WalkerBrancher::resample_population"},
                                                      {BRANCHER_skew, "WalkerBrancher::imbalance"},
                                                      {BRANCHER_pre_exchange, "WalkerBrancher::pre-loadbalance"},
                                                      {BRANCHER_clone, "WalkerBrancher::duplicateReplicas"},
                                                      {BRANCHER_refresh, "WalkerBrancher::recomputing"},
                                                      {BRANCHER_global_sum, "WalkerBrancher::reduce_across_ranks"},
                                                      {BRANCHER_redistribute, "WalkerBrancher::loadbalance"},
                                                      {BRANCHER_transmit, "WalkerBrancher::send"},
                                                      {BRANCHER_receive, "WalkerBrancher::recv"}};

WalkerBrancher::WalkerBrancher(MpiContext& c, RngInterface<FullReal>& rng, bool fixed_population_mode)
    : MpiContextHolder(c),
      rand_gen_(rng),
      fixed_population_mode_(fixed_population_mode),
      my_rank_(c.rank()),
      rank_count_(c.size()),
      ExchangeMode(0),
      async_exchange_(true),
      debug_disable_resample_(false),
      brancher_timers_(getGlobalRegistry(), WalkerBrancherTimerNames, timer_level_mid),
      num_walkers_shipped_(0)
{
  rank_walker_counts_.resize(rank_count_);
  target_offsets_.resize(rank_count_ + 1);
}

WalkerBrancher::~WalkerBrancher() = default;

void WalkerBrancher::writeDmcLog(int iter, const std::vector<FullReal>& stepStats)
{
  FullReal reciprocalWalkerWeight((!(fixed_population_mode_) ? (1.0 / stepStats[WEIGHT_SUM_INDEX]) : (0.0)));
  FullReal energy_average_value =
      fixed_population_mode_ ? stepStats[MEAN_ENERGY_SLOT] / stepStats[WEIGHT_SUM_INDEX] : stepStats[MEAN_ENERGY_SLOT] * reciprocalWalkerWeight;
  const FullReal mean_sq_energy =
      (!(fixed_population_mode_) ? (stepStats[ENERGY_SQUARED_SUM_INDEX] * reciprocalWalkerWeight) : (stepStats[ENERGY_SQUARED_SUM_INDEX] / stepStats[WEIGHT_SUM_INDEX]));
  ensemble_averages_.MeanEnergy     = energy_average_value;
  ensemble_averages_.BranchWeight     = stepStats[WEIGHT_SUM_INDEX];
  ensemble_averages_.EnergyVariance   = mean_sq_energy - energy_average_value * energy_average_value;
  ensemble_averages_.ReplicaCount = stepStats[WALKER_COUNT_INDEX];
  ensemble_averages_.SqDispAccepted = stepStats[ACCEPTED_DISP_SUM_INDEX];
  ensemble_averages_.SqDispProposed = stepStats[PROPOSED_DISP_SUM_INDEX];
  ensemble_averages_.AliveFraction =
      static_cast<FullReal>(stepStats[LIVING_WALKERS_INDEX]) / static_cast<FullReal>(stepStats[WALKER_COUNT_INDEX]);
  ensemble_averages_.SecondaryEnergy = FullReal(0);
  if (dmcLogStream)
  {
    (*dmcLogStream) << std::setw(10) << iter << std::setw(20) << ensemble_averages_.MeanEnergy << std::setw(20)
                 << ensemble_averages_.EnergyVariance << std::setw(20) << ensemble_averages_.BranchWeight << std::setw(20)
                 << ensemble_averages_.ReplicaCount << std::setw(20)
                 << stepStats[WALKERS_SHIPPED_INDEX] / static_cast<double>(rank_count_);
    (*dmcLogStream) << std::setw(20) << guiding_energy_ << std::setw(20)
                 << ensemble_averages_.SqDispAccepted / ensemble_averages_.SqDispProposed;
    (*dmcLogStream) << std::setw(20) << ensemble_averages_.AliveFraction;
    (*dmcLogStream)
        << std::endl;
  }
}

std::vector<WalkerBrancher::IndexInteger> WalkerBrancher::gatherWalkerCounts(MpiContext& comm, IndexInteger walker_budget)
{
  int comm_ranks = comm.size();
  std::vector<IndexInteger> walkers_by_rank(comm_ranks, 0);
  walkers_by_rank[comm.rank()] = walker_budget;
  comm.reduce_across_ranks(walkers_by_rank);
  return walkers_by_rank;
}

bool WalkerBrancher::put(xmlNodePtr cur)
{
  XmlParamTable params;
  params.add(async_exchange_, "use_nonblocking", {true});
  params.add(debug_disable_resample_, "debug_disable_branching", {false});

  try
  {
    bool result_ok = params.put(cur);
  }
  catch (const std::runtime_error& re)
  {
    throw UniformAbortError("WalkerBrancher::put parsing error. " + std::string(re.what()));
  }

  run_log() << "  WalkerBrancher parameters " << std::endl;
  run_log() << "    Using " << ((!(async_exchange_) ? ("") : ("non-"))) << "blocking send/recv" << std::endl;
  if (debug_disable_resample_)
    run_log() << "    Disable branching for debugging as the user input request." << std::endl;
  return true;
}

void WalkerBrancher::start(const std::string& root_name)
{
  if (my_rank_ == 0)
  {
    std::filesystem::path dmc_path(root_name);
    dmc_path.concat(".dmc.dat");
    if (dmc_path != dmcFilePath)
    {
      dmcLogStream = std::make_unique<std::ofstream>(dmc_path);
      if (!dmcLogStream->is_open())
        throw std::runtime_error("WalkerBrancher::start cannot open " + dmc_path.string());
      dmcLogStream->setf(std::ios::scientific, std::ios::floatfield);
      dmcLogStream->precision(10);
      (*dmcLogStream) << "# ActiveSlots " << std::setw(20) << "LocalEnergy" << std::setw(20) << "EnergyVariance" << std::setw(20)
                   << "BranchWeight" << std::setw(20) << "NumOfWalkers" << std::setw(20)
                   << "AvgSentWalkers";
      (*dmcLogStream) << std::setw(20) << "TrialEnergy" << std::setw(20) << "DiffEff";
      (*dmcLogStream) << std::setw(20) << "AliveFraction";
      (*dmcLogStream) << std::endl;
      dmcFilePath = std::move(dmc_path);
    }
  }
}

void WalkerBrancher::resample_population(int iter, WalkerPool& pop, bool skip_resample)
{
  if (debug_disable_resample_)
    skip_resample = true;

  ScopedWallTimer resample_timer(brancher_timers_[BRANCHER_resample]);
  auto& walker_list = pop.get_walker_handles();
  FullReal child_weight = 1.0;

  {
    ScopedWallTimer pre_exchange_timer(brancher_timers_[BRANCHER_pre_exchange]);
    std::vector<FullReal> stepStats(ESTIMATOR_SLOTS + rank_count_ + ((!(fixed_population_mode_) ? (0) : (2))), 0.0);

    if (fixed_population_mode_)
    {
      fillReduceBuffer(walker_list, stepStats, skip_resample);
      const int walker_ensemble = pop.get_global_population();
      if (walker_ensemble <= 0 || stepStats[WALKER_COUNT_INDEX] != walker_ensemble)
        throw UniformAbortError("WalkerBrancher: unexpected inconsistent fixed population. BUG.");
      if (stepStats[WEIGHT_SUM_INDEX] / walker_ensemble == 0)
        throw UniformAbortError("WalkerBrancher: fixed population descendant weight underflow.");
      if (!skip_resample)
      {
        const std::vector<FullReal> per_rank_weights(stepStats.begin() + ESTIMATOR_SLOTS,
                                                         stepStats.begin() + ESTIMATOR_SLOTS + rank_count_);
        assignCombTeeth(walker_list, per_rank_weights, my_rank_, walker_ensemble, stepStats[ESTIMATOR_SLOTS + rank_count_], rank_walker_counts_);
        child_weight = stepStats[WEIGHT_SUM_INDEX] / walker_ensemble;
      }
    }
    else
    {
      if (skip_resample)
        for (auto& walker : walker_list)
          walker->CopyCount = 1.0;
      else
        for (auto& walker : walker_list)
          walker->CopyCount = static_cast<int>(walker->BranchWeight + rand_gen_());
      fillReduceBuffer(walker_list, stepStats, skip_resample);
      for (int i = 0, j = ESTIMATOR_SLOTS; i < rank_count_; i++, j++)
        rank_walker_counts_[i] = static_cast<int>(stepStats[j]);

      if (std::accumulate(rank_walker_counts_.begin(), rank_walker_counts_.end(), 0) == 0)
        throw UniformAbortError("WalkerBrancher::resample_population: All walkers were killed in DMC at iteration " +
                                      std::to_string(iter) + ".");
    }

    writeDmcLog(iter, stepStats);
    pop.store_ensemble_stats(ensemble_averages_);
  }

  if (fixed_population_mode_ && skip_resample)
    return;

  auto unchanged_count = walker_list.size();

  purgeEmptyWalkersOnRank(pop);
  unchanged_count = std::min(unchanged_count, walker_list.size());

  {
    ScopedWallTimer clone_timer(brancher_timers_[BRANCHER_clone]);
    pop.splitWalkersByMultiplicity();
  }

  const int global_walker_total = std::accumulate(rank_walker_counts_.begin(), rank_walker_counts_.end(), 0);
  pop.set_global_walker_count(global_walker_total);
#ifndef NDEBUG
  pop.validateWalkerContainerSizes();
  pop.exchangeWalkerCounts(mpiContext);
  if (global_walker_total != pop.get_global_population())
    throw std::runtime_error("Potential bug! Population global_population mismatched!");
#endif

  if (!skip_resample)
    for (OwnedPtr<LatticeWalker>& walker : pop.get_walker_handles())
    {
      walker->BranchWeight       = child_weight;
      walker->CopyCount = 1.0;
    }

  for (int iw = 0; iw < unchanged_count; iw++)
    pop.get_walker_handles()[iw]->isModified = false;

  for (int iw = unchanged_count; iw < pop.get_local_walker_count(); iw++)
    pop.get_walker_handles()[iw]->isModified = true;
}

void WalkerBrancher::fillReduceBuffer(const OwnedPtrList<LatticeWalker>& walker_list,
                                   std::vector<FullReal>& stepStats,
                                   bool skip_resample)
{
  FullReal energy_sum = 0.0, energy_sq_sum = 0.0, walker_weight_accum = 0.0;
  FullReal accepted_disp_sum = 0.0, proposed_disp_sum = 0.0;
  int living_walker_count(0), total_copies(0);
  auto has_invalid_weight = false;
  for (const auto& walker : walker_list)
  {
    const int replica_count = fixed_population_mode_ ? 0 : static_cast<int>(walker->CopyCount);
    living_walker_count += (!((fixed_population_mode_ ? walker->BranchWeight > 0 : replica_count > 0)) ? (0) : (1));
    total_copies += replica_count;
    accepted_disp_sum += walker->PropertyStore(WP::SQ_DISP_ACCEPTED);
    proposed_disp_sum += walker->PropertyStore(WP::SQ_DISP_PROPOSED);
    FullReal e   = walker->PropertyStore(WP::LOCAL_ENERGY_PROP);
    FullReal wgt = walker->BranchWeight;
    if (fixed_population_mode_ && (!simlib::isfinite(wgt) || wgt < 0))
    {
      has_invalid_weight = true;
      continue;
    }
    energy_sum += wgt * e;
    energy_sq_sum += wgt * e * e;
    walker_weight_accum += wgt;
  }
  std::fill(stepStats.begin(), stepStats.end(), 0.0);
  stepStats[MEAN_ENERGY_SLOT]      = energy_sum;
  stepStats[ENERGY_SQUARED_SUM_INDEX]   = energy_sq_sum;
  stepStats[WALKER_COUNT_INDEX]  = walker_list.size();
  stepStats[WEIGHT_SUM_INDEX]      = walker_weight_accum;
  stepStats[ACCEPTED_DISP_SUM_INDEX]  = accepted_disp_sum;
  stepStats[PROPOSED_DISP_SUM_INDEX]  = proposed_disp_sum;
  stepStats[LIVING_WALKERS_INDEX]      = living_walker_count;
  stepStats[WALKERS_SHIPPED_INDEX] = num_walkers_shipped_;
  if (fixed_population_mode_)
  {
    stepStats[ESTIMATOR_SLOTS + my_rank_] = walker_weight_accum;
    stepStats[ESTIMATOR_SLOTS + rank_count_]     = my_rank_ == 0 && !skip_resample ? rand_gen_() : 0.0;
    stepStats[ESTIMATOR_SLOTS + rank_count_ + 1] = has_invalid_weight ? 1.0 : 0.0;
  }
  else
    stepStats[ESTIMATOR_SLOTS + my_rank_] = total_copies;

  {
    ScopedWallTimer global_sum_timer(brancher_timers_[BRANCHER_global_sum]);
    mpiContext.reduce_across_ranks(stepStats);
  }

  if (fixed_population_mode_)
  {
    stepStats[WEIGHT_SUM_INDEX] =
        std::accumulate(stepStats.begin() + ESTIMATOR_SLOTS, stepStats.begin() + ESTIMATOR_SLOTS + rank_count_, FullReal(0));
    if (stepStats[ESTIMATOR_SLOTS + rank_count_ + 1] != 0 || !simlib::isfinite(stepStats[WEIGHT_SUM_INDEX]) ||
        stepStats[WEIGHT_SUM_INDEX] <= 0 || !simlib::isfinite(stepStats[MEAN_ENERGY_SLOT]) ||
        !simlib::isfinite(stepStats[ENERGY_SQUARED_SUM_INDEX]))
      throw UniformAbortError("WalkerBrancher: fixed population found erroneous weights.");
  }
}

void WalkerBrancher::assignCombTeeth(const OwnedPtrList<LatticeWalker>& walker_list,
                                         const std::vector<FullReal>& per_rank_weights,
                                         int rank,
                                         int walker_ensemble,
                                         FullReal offset,
                                         std::vector<int>& rank_walker_counts)
{

  const FullReal total = std::accumulate(per_rank_weights.begin(), per_rank_weights.end(), FullReal(0));
  if (walker_ensemble <= 0 || !simlib::isfinite(total) || total <= 0 || total / walker_ensemble == 0 ||
      !simlib::isfinite(offset) || offset < 0 || offset >= 1 ||
      std::any_of(
          per_rank_weights.begin(), per_rank_weights.end(),
          [](FullReal walker_weight) { return !simlib::isfinite(walker_weight) || walker_weight < 0; }))
    throw UniformAbortError("WalkerBrancher: invalid stochastic comb input.");

  int exponent;
  const FullReal comb_spacing = std::frexp(total, &exponent) / walker_ensemble;

  const auto combIndexOf = [comb_spacing, exponent, walker_ensemble, offset](FullReal running_total) {
    const FullReal scaled_weight = std::ldexp(running_total, -exponent) / comb_spacing;
    if (scaled_weight == 0 && running_total > 0 && offset == 0)
      return 1;
    const FullReal floor_part = std::floor(scaled_weight);
    return static_cast<int>(
        std::clamp(floor_part + (scaled_weight - floor_part > offset ? 1 : 0), FullReal(0), FullReal(walker_ensemble)));
  };

  std::vector<int> tooth_bounds(per_rank_weights.size() + 1, 0);
  FullReal prefix      = 0;
  FullReal rank_weight_offset = 0;
  for (int ir = 0; ir < per_rank_weights.size(); ++ir)
  {
    if (ir == rank)
      rank_weight_offset = prefix;
    prefix += per_rank_weights[ir];
    tooth_bounds[ir + 1] = combIndexOf(prefix);
  }
  tooth_bounds.back() = walker_ensemble;

  rank_walker_counts.resize(per_rank_weights.size());
  for (int ir = 0; ir < per_rank_weights.size(); ++ir)
    rank_walker_counts[ir] = tooth_bounds[ir + 1] - tooth_bounds[ir];

  auto last_live = walker_list.end();
  for (auto it = walker_list.begin(); it != walker_list.end(); ++it)
    if ((*it)->BranchWeight > 0)
      last_live = it;

  FullReal running_total = 0;
  int prev_index                = tooth_bounds[rank];
  for (auto it = walker_list.begin(); it != walker_list.end(); ++it)
  {
    const auto walker_weight = (*it)->BranchWeight;
    running_total += walker_weight;

    const int next = walker_weight == 0 ? prev_index
        : it == last_live    ? tooth_bounds[rank + 1]
                                 : std::clamp(combIndexOf(rank_weight_offset + running_total), prev_index, tooth_bounds[rank + 1]);
    (*it)->CopyCount = next - prev_index;
    prev_index            = next;
  }
}

void WalkerBrancher::planRankTargets(const std::vector<int>& rank_walker_counts,
                                                 std::vector<int>& target_offsets,
                                                 std::vector<int>& minus,
                                                 std::vector<int>& plus)
{
  const int rank_total       = rank_walker_counts.size();
  const int population_total = std::accumulate(rank_walker_counts.begin(), rank_walker_counts.end(), 0);
  SplitEvenlyLow(population_total, rank_total, target_offsets);
  for (int ip = 0; ip < rank_total; ip++)
  {
    int dn = rank_walker_counts[ip] - (target_offsets[ip + 1] - target_offsets[ip]);
    if (dn > 0)
      plus.insert(plus.end(), dn, ip);
    else if (dn < 0)
      minus.insert(minus.end(), -dn, ip);
  }
#ifndef NDEBUG
  if (plus.size() != minus.size())
  {
    run_error_stream() << "Replica send/recv pattern doesn't match. "
                << "The send size " << plus.size() << " is not equal to the recv size " << minus.size() << " ."
                << std::endl;
    throw std::runtime_error("Trying to swap in WalkerBrancher::swapWalkersSimple with mismatched queues");
  }
#endif
}

void WalkerBrancher::purgeEmptyWalkersOnRank(WalkerPool& pop)
{
  RefList<LatticeWalker> empty_walkers;
  auto& walker_list = pop.get_walker_handles();
  empty_walkers.reserve(walker_list.size());
  for (auto& walker : walker_list)
    if (static_cast<int>(walker->CopyCount) == 0)
      empty_walkers.push_back(*walker);
  for (LatticeWalker& empty_walker : empty_walkers)
    pop.retireWalker(empty_walker);
#ifndef NDEBUG
  pop.validateWalkerContainerSizes();
#endif
}

}
