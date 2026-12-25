


#ifndef SIMLIB_MCDRIVERNEW_H
#define SIMLIB_MCDRIVERNEW_H

#include <type_traits>

#include "ConfigDefs.h"
#include "SpatialSets/Walkers/WalkerFileIO.h"
#include "Arenas/PackedBuffer.h"
#include "MiscTools/TimerRegistry.h"
#include "MiscTools/ProfileScopeGuard.h"
#include "MCDrivers/Population/WalkerPool.h"
#include "MCDrivers/MCDriverInterface.h"
#include "MCDrivers/DriftAdjusterBase.h"
#include "MCDrivers/MCDriverInput.h"
#include "ProjectInfo.h"
#include "Population/WalkerResources.h"
#include "TimeStepScales.hpp"
#include "SpatialSets/MoveOffsets.hpp"
#include "Tracing/WalkerTraceInput.h"
#include <algorithm>

class MpiContext;

namespace simlib
{
class TraceRecorder;
class EstimatorHubBlocked;
class TrialWF;
class MCHamiltonian;

namespace test_hooks
{
class DiffusionBatchTester;
class VariationalBatchTester;
class MCDriverNewTestWrapper;
}

class MCDriverNew : public MCDriverInterface, public MpiContextHolder
{
public:
  using WorkFloatType         = MCTraits::WorkFloatType;
  using IndexInteger        = MCTraits::IndexInteger;
  using FullReal = MCTraits::FullReal;
  enum
  {
    MC_UPDATE_MODE,
    MC_MULTIPLE,
    MC_OPTIMIZE,
    MC_WARMUP
  };

  using LatticeWalker = WalkerPool::LatticeWalker;
  using ParticleSetCatalog = ParticleSystemPool::SystemMap;

  using NonLocalMoveCallback = std::function<void(MCHamiltonian&)>;
  std::bitset<MC_MODE_MAX> mc_driver_mode_;

  bool walker_log_enabled{false};
  WalkerTraceInput walker_log_settings;

protected:
  class StepRngHolder
  {
  public:
    StepRngHolder(RngInterface<FullReal>& rng_source) : rng_source_(rng_source) {}
    RngInterface<FullReal>& access_rng_source() { return rng_source_; }

  protected:
    RngInterface<FullReal>& rng_source_;
  };

  struct WalkerAllocation
  {
    IndexInteger total_walker_count;
    std::vector<IndexInteger> walkers_per_process;
    std::vector<IndexInteger> walkers_per_cohort;
    WorkFloatType spare_walker_capacity;
  };
  void initPopulationAndCohorts(const WalkerAllocation& awc);

  void reportRankImbalance(const std::string& tag) const;
  void close_block_stats();

public:
  MCDriverNew(const ProjectInfo& project_info,
               MCDriverInput&& input,
               OwnedPtr<EstimatorHubBlocked>&& constructed_estimators,
               ReplicaConfigurations& wc,
               WalkerPool&& walker_ensemble,
               const RefList<RngInterface<FullReal>>& rng_handles,
               const std::string timer_label,
               MpiContext& comm,
               const std::string& MC_driver_kind);

  MCDriverNew(MCDriverNew&&) = default;
  MCDriverNew(const MCDriverNew&) = delete;
  MCDriverNew& operator=(const MCDriverNew&) = delete;

  ~MCDriverNew() override;

  bool putMCInfo(xmlNodePtr cur);

  void populateLocalWalkers(int walker_target_count, WorkFloatType reserve);

  DriftAdjusterBase& get_drift_damping_kind() const { return *drift_damping_kind_; }

  void saveBlockRecord(int block) override;

  void closeOutBlock(int block, bool persist_walkers = true);

  inline IndexInteger current() const { return step_index_; }

  void beginRunRecord(const std::string& attribute_name, const std::string& hdf_file_path, bool append) override;

  void attachWalkers(std::vector<xmlNodePtr>& walker_xml_nodes) override;

  std::string getEngineLabel() override { return MCEngineType; }

  unsigned long getDriverFlags() override { return mc_driver_mode_.to_ulong(); }

  const MCDriverInput& getMCDriverInput() const { return mc_driver_input_; }

  bool put(xmlNodePtr cur) override { return false; }

  IndexInteger count_live_walkers() const { return walker_pool_.get_walker_handles().size(); }

  IndexInteger count_dead_walkers() const { return walker_pool_.get_retired_walkers().size(); };

  void configureFromXml(xmlNodePtr cur) override = 0;

  enum class WalkerWeights
  {
    Reset,
    Keep
  };

  static void bootstrapLogEvaluation(int cohort_id,
                                   OwnedPtrList<Cohort>& cohorts,
                                   const RefList<StepRngHolder>& step_workspace,
                                   const bool serialized_cohort_mode,
                                   const WalkerWeights initial_weights);


  inline void setMoveScheme(bool single_move) override { mc_driver_mode_[MC_UPDATE_MODE] = single_move; }

  void attachTraces(xmlNodePtr traces_element) override {}
  void enableTraces(bool traces_enabled) override {}

  void attachWalkerLogs(xmlNodePtr walker_log_element) override;

  void enableWalkerLogs(bool walker_log_enabled_) override { walker_log_enabled = walker_log_enabled_; }

  template<typename RT, OffsetKind CT>
  static void computeLogProposalDensity(const TimeStepScales<RT, CT>& tau_params,
                                       const MoveOffsets<CT>& pos_store,
                                       std::vector<MCTraits::WorkFloatType>& log_backward_kernel)
  {
    assert(pos_store.position_keys.size() == log_backward_kernel.size());
    std::transform(pos_store.position_keys.begin(), pos_store.position_keys.end(), log_backward_kernel.begin(),
                   [half_inv_tau = tau_params.inv_twice_timestep](const MCTraits::PointVec& pos) {
                     return -half_inv_tau * dot(pos, pos);
                   });
    if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
      std::transform(pos_store.spin_moves.begin(), pos_store.spin_moves.end(), log_backward_kernel.begin(), log_backward_kernel.begin(),
                     [half_inv_tau = tau_params.spin_inv_twice_timestep](const MCTraits::FullReal& spin_component,
                                                           const MCTraits::WorkFloatType& log_backward_value) {
                       return log_backward_value - half_inv_tau * spin_component * spin_component;
                     });
  }

  template<typename RT, OffsetKind CT>
  static void scaleByRootTau(const TimeStepScales<RT, CT>& tau_params, MoveOffsets<CT>& pos_store)
  {
    for (auto& pos : pos_store.position_keys)
      pos *= tau_params.sqrt_timestep;
    if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
      for (auto& spin_component : pos_store.spin_moves)
        spin_component *= tau_params.spin_sqrt_timestep;
  }


protected:
  static int determineNumCohorts(const int requested_num_cohorts, const int rng_source_count);

  static MCDriverNew::WalkerAllocation computeWalkerAllocation(MpiContext& comm,
                                                                    const IndexInteger existing_configs,
                                                                    const IndexInteger requested_walker_total,
                                                                    const IndexInteger requested_walkers_per_process,
                                                                    const WorkFloatType spare_walker_capacity,
                                                                    int num_cohorts);

  static size_t derivePerBlockStepCount(IndexInteger total_walker_count,
                                       IndexInteger requested_sample_count,
                                       IndexInteger requested_step_count,
                                       IndexInteger block_count_target);

  static void validateLogAndDerivs(Cohort& cohort, const std::string_view location, const bool serialized_cohort_mode);

  const std::string& get_output_stem() const override { return project_info_.activeMainRoot(); }

  struct DriverClockSet
  {
    WallTimer& snapshot_timer;
    WallTimer& step_loop_timer;
    WallTimer& walker_alloc_timer;
    WallTimer& walker_setup_timer;
    WallTimer& gradient_eval_timer;
    WallTimer& single_move_timer;
    WallTimer& full_move_timer;
    WallTimer& energy_eval_timer;
    WallTimer& observable_timer;
    WallTimer& measurement_timer;
    WallTimer& skew_timer;
    WallTimer& block_close_timer;
    WallTimer& init_phase_timer;
    WallTimer& sampling_timer;
    WallTimer& team_lock_timer;
    DriverClockSet(const std::string& prefix)
        : snapshot_timer(allocGlobalTimer(prefix + "CheckPoint", timer_level_mid)),
          step_loop_timer(allocGlobalTimer(prefix + "RunSteps", timer_level_mid)),
          walker_alloc_timer(allocGlobalTimer(prefix + "CreateWalkers", timer_level_mid)),
          walker_setup_timer(allocGlobalTimer(prefix + "InitWalkers", timer_level_mid)),
          gradient_eval_timer(allocGlobalTimer(prefix + "Buffer", timer_level_mid)),
          single_move_timer(allocGlobalTimer(prefix + "MovePbyP", timer_level_mid)),
          full_move_timer(allocGlobalTimer(prefix + "MoveAllP", timer_level_mid)),
          energy_eval_timer(allocGlobalTimer(prefix + "Hamiltonian", timer_level_mid)),
          observable_timer(allocGlobalTimer(prefix + "CollectedValues", timer_level_mid)),
          measurement_timer(allocGlobalTimer(prefix + "Measurements", timer_level_mid)),
          skew_timer(allocGlobalTimer(prefix + "Imbalance", timer_level_mid)),
          block_close_timer(allocGlobalTimer(prefix + "BlockEndDataAggregation", timer_level_mid)),
          init_phase_timer(allocGlobalTimer(prefix + "Startup", timer_level_mid)),
          sampling_timer(allocGlobalTimer(prefix + "Production", timer_level_mid)),
          team_lock_timer(allocGlobalTimer(prefix + "Resources", timer_level_mid))
    {}
  };

  MCDriverInput mc_driver_input_;

  IndexInteger sample_goal_;

  IndexInteger recomputeBlockInterval;


  OwnedPtrList<Cohort> cohorts_;

  std::string hdf_file_root_;

  std::unique_ptr<DriftAdjusterBase> drift_damping_kind_;

  IndexInteger step_index_;
  size_t block_step_count_ = 0;

  IndexInteger acceptedMoveCount;

  IndexInteger rejectedMoveCount;

  WorkFloatType m_half_inv_tau;
  WorkFloatType m_sqrt_tau;

  const std::string MCEngineType;

  WalkerPool walker_pool_;

  struct WalkerResourceSet master_resource_;

  const bool serialized_cohort_mode_;

  std::unique_ptr<EstimatorHubBlocked> measurement_manager_;

  std::unique_ptr<HDFWalkerWriter> walkerWriter;

  const RefList<RngInterface<FullReal>> rng_handles_;

  std::vector<xmlNodePtr> walkerXmlNodes;




  DriverClockSet stage_timers_;

  ProfileScopeGuard driver_profile_guard_;

  const ProjectInfo& project_info_;

  ReplicaConfigurations& walker_store_ref_;

  static void assignWalkerOffsets(ReplicaConfigurations&, MpiContext& comm);

private:
  friend std::ostream& operator<<(std::ostream& out_stream, const MCDriverNew& mc_driver_view);

  friend class simlib::test_hooks::VariationalBatchTester;
  friend class simlib::test_hooks::DiffusionBatchTester;
  friend class simlib::test_hooks::MCDriverNewTestWrapper;
};
}

#endif
