

#ifndef SIMLIB_DIFFUSIONBATCHED_H
#define SIMLIB_DIFFUSIONBATCHED_H

#include "MCDrivers/MCDriverNew.h"
#include "MCDrivers/DMC/DiffusionDriverInput.h"
#include "MCDrivers/Population/WalkerPool.h"
#include "SpatialSets/MoveOffsets.hpp"
#include "Tracing/WalkerTraceManager.h"
#include "ClockTracker.h"

namespace simlib
{
class DriverHookBase;
class WalkerBrancher;
class FixedNodeBranch;

namespace test_hooks
{
class DiffusionBatchTester;
}
class DiffusionBatched : public MCDriverNew
{
public:
  using FullReal  = MCTraits::FullReal;
  using PointVec           = MCTraits::PointVec;
  using ParticleCoordinates = ParticleOnLatticeTraits::ParticleCoordList;
  struct PerThreadState
  {
    const MCDriverInput& mc_run_input;
    const DriftAdjusterBase& drift_adjuster;
    const WalkerPool& walker_ensemble;
    FixedNodeBranch& reweighting_model;
    IndexInteger properties_refresh_period;
    const size_t block_step_count;
    IndexInteger sample_step            = -1;
    IndexInteger cumulative_step     = -1;
    bool in_refresh_block = false;
    const bool serialized_cohort_mode;

    PerThreadState(const MCDriverInput& mc_input_ref,
                   DriftAdjusterBase& drift_adjuster_in,
                   FixedNodeBranch& reweighting_model_in,
                   WalkerPool& pop,
                   const size_t block_step_count,
                   const bool serialized_cohort_mode)
        : mc_run_input(mc_input_ref),
          drift_adjuster(drift_adjuster_in),
          walker_ensemble(pop),
          reweighting_model(reweighting_model_in),
          block_step_count(block_step_count),
          serialized_cohort_mode(serialized_cohort_mode)
    {}
  };

  class DiffusionTimers
  {
  public:
    WallTimer& nonlocal_move_timer;
    WallTimer& step_begin_refresh_timer;
    DiffusionTimers(const std::string& prefix)
        : nonlocal_move_timer(allocGlobalTimer(prefix + "Tmove", timer_level_mid)),
          step_begin_refresh_timer(allocGlobalTimer(prefix + "Step_begin_recompute", timer_level_mid))
    {}
  };

  DiffusionBatched(const ProjectInfo& project_info,
             MCDriverInput&& mc_driver_input,
             OwnedPtr<EstimatorHubBlocked>&& constructed_estimators,
             DiffusionDriverInput&& input,
             ReplicaConfigurations& wc,
             WalkerPool&& pop,
             const RefList<RngInterface<FullReal>>& rng_handles,
             MpiContext& comm);

  DiffusionBatched(const DiffusionBatched&) = delete;
  DiffusionBatched& operator=(const DiffusionBatched&) = delete;

  DiffusionBatched(DiffusionBatched&&) = default;

  ~DiffusionBatched() override;

  void configureFromXml(xmlNodePtr cur) override;

  void run() override;

  MCRunType getRunKind() override { return MCRunType::DIFFUSION_BATCH; }

private:
  class DiffusionStepContext;

  const DiffusionDriverInput diffusion_input_;
  const bool use_second_order_move_;
  OwnedPtrList<DiffusionStepContext> step_context_pool_;
  RefList<StepRngHolder> collectStepContextRefs() const;
  DiffusionTimers diffusion_timers_;
  IndexInteger reweight_period_;
  std::unique_ptr<FixedNodeBranch> reweighting_model_;
  std::unique_ptr<WalkerBrancher> population_controller_;

  void buildStepContexts(int num_cohorts);

  static void runDiffusionStep(int cohort_id,
                         const PerThreadState& sft,
                         DriverClockSet& driver_timers,
                         DiffusionTimers& diffusion_timers,
                         OwnedPtrList<DiffusionStepContext>& motion_context_list,
                         OwnedPtrList<Cohort>& cohorts);

  template<OffsetKind CT>
  static void propagateWalkers(const PerThreadState& sft,
                             Cohort& cohort,
                             DriverClockSet& driver_timers,
                             DiffusionTimers& diffusion_timers,
                             DiffusionStepContext& motion_context_list,
                             bool rebuild_state,
                             bool collect_estimates_now);

  friend class simlib::test_hooks::DiffusionBatchTester;
};

}

#endif
