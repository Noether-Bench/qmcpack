

#ifndef SIMLIB_WALKER_BRANCHER_BASE_H
#define SIMLIB_WALKER_BRANCHER_BASE_H

#include "ConfigDefs.h"
#include "SpatialSets/Walkers/WalkerPopulation.h"
#include "MCDrivers/Population/WalkerPool.h"
#include "Transport/MpiContextHolder.h"
#include "Transport/CollectiveOps.h"
#include "MiscTools/DefaultRng.h"

#include <filesystem>

namespace simlib
{
namespace test_hooks
{
class UnifiedDriverWalkerBrancherMPITest;
}

class WalkerBrancher : public MpiContextHolder
{
public:
  using SampleConfig_t = WalkerPopulation::SampleConfig_t;
  using LatticeWalker = WalkerPool::LatticeWalker;
  using FullReal = MCTraits::FullReal;
  using IndexInteger = MCTraits::IndexInteger;

  WalkerBrancher(MpiContext& c, RngInterface<FullReal>& rng, bool fixed_population_mode = false);

  ~WalkerBrancher();

  void start(const std::string& root_name);

  void writeDmcLog(int iter, const std::vector<FullReal>& stepStats);

  inline void setReferenceEnergy(FullReal et) { guiding_energy_ = et; }

  void resample_population(int iter, WalkerPool& pop, bool skip_resample);

  bool put(xmlNodePtr cur);

  EnsembleStatsData<FullReal>& get_population_stats() { return ensemble_averages_; }
  void store_ensemble_stats(EnsembleStatsData<FullReal>& ensemble_averages)
  { ensemble_averages_ = ensemble_averages; }
  IndexInteger get_comm_size() const { return rank_count_; }
  const std::vector<int>& getRankWalkerCounts() { return rank_walker_counts_; }

private:
  void setRankWalkerCounts(const std::vector<int>& rank_walker_counts) { rank_walker_counts_ = rank_walker_counts; }

  static void purgeEmptyWalkersOnRank(WalkerPool& pop);

  static std::vector<IndexInteger> gatherWalkerCounts(MpiContext& comm, IndexInteger walker_budget);

  void fillReduceBuffer(const OwnedPtrList<LatticeWalker>& walker_list, std::vector<FullReal>& stepStats, bool skip_resample);

  static void assignCombTeeth(const OwnedPtrList<LatticeWalker>& walker_list,
                                   const std::vector<FullReal>& per_rank_weights,
                                   int rank,
                                   int walker_ensemble,
                                   FullReal offset,
                                   std::vector<int>& rank_walker_counts);

  static void planRankTargets(const std::vector<int>& rank_walker_counts,
                                           std::vector<int>& target_offsets,
                                           std::vector<int>& minus,
                                           std::vector<int>& plus);


  enum
  {
    MEAN_ENERGY_SLOT = 0,
    ENERGY_SQUARED_SUM_INDEX,
    WALKER_COUNT_INDEX,
    WEIGHT_SUM_INDEX,
    ACCEPTED_DISP_SUM_INDEX,
    PROPOSED_DISP_SUM_INDEX,
    LIVING_WALKERS_INDEX,
    WALKERS_SHIPPED_INDEX,
    ESTIMATOR_SLOTS
  };

  RngInterface<FullReal>& rand_gen_;
  bool fixed_population_mode_;
  FullReal guiding_energy_;
  std::vector<int> rank_walker_counts_;
  std::vector<int> target_offsets_;
  std::filesystem::path dmcFilePath;
  std::unique_ptr<std::ofstream> dmcLogStream;
  const IndexInteger my_rank_;
  const IndexInteger rank_count_;
  IndexInteger ExchangeMode;
  std::vector<FullReal> stepStats;
  bool async_exchange_;
  bool debug_disable_resample_;
  EnsembleStatsData<FullReal> ensemble_averages_;
  TimerGroup_t brancher_timers_;
  IndexInteger num_walkers_shipped_;

  friend test_hooks::UnifiedDriverWalkerBrancherMPITest;
};

}
#endif
