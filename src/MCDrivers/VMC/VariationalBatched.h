

#ifndef SIMLIB_VARIATIONAL_BATCHED_H
#define SIMLIB_VARIATIONAL_BATCHED_H

#include "MCDrivers/MCDriverNew.h"
#include "MCDrivers/VMC/VariationalDriverInput.h"
#include "MCDrivers/Population/WalkerPool.h"
#include "MCDrivers/DriftAdjusterBase.h"

#include "MiscTools/StopWatch.h"

namespace simlib
{
namespace test_hooks
{
class VariationalBatchTester;
}

class VariationalBatched : public MCDriverNew
{
public:
  using FullReal  = MCTraits::FullReal;
  using PointVec           = MCTraits::PointVec;
  using ParticleCoordinates = ParticleOnLatticeTraits::ParticleCoordList;

  struct PerThreadState
  {
    const MCDriverInput& mc_run_input;
    const VariationalDriverInput& variational_input;
    const DriftAdjusterBase& drift_adjuster;
    const WalkerPool& walker_ensemble;
    IndexInteger properties_refresh_period;
    const size_t block_step_count;
    IndexInteger sample_step            = -1;
    IndexInteger cumulative_step     = -1;
    bool in_refresh_block = false;
    const bool serialized_cohort_mode;

    PerThreadState(const MCDriverInput& mc_input_ref,
                   const VariationalDriverInput& printable_input,
                   DriftAdjusterBase& drift_adjuster_in,
                   WalkerPool& pop,
                   const size_t block_step_count,
                   const bool serialized_cohort_mode)
        : mc_run_input(mc_input_ref),
          variational_input(printable_input),
          drift_adjuster(drift_adjuster_in),
          walker_ensemble(pop),
          block_step_count(block_step_count),
          serialized_cohort_mode(serialized_cohort_mode)
    {}
  };

public:
  VariationalBatched(const ProjectInfo& project_info,
             MCDriverInput&& mc_driver_input,
             OwnedPtr<EstimatorHubBlocked>&& constructed_estimators,
             VariationalDriverInput&& input,
             ReplicaConfigurations& wc,
             WalkerPool&& pop,
             const RefList<RngInterface<FullReal>>& rng_handles,
             SampleStore& draw_count_,
             MpiContext& comm);
  VariationalBatched(const VariationalBatched&) = delete;
  VariationalBatched& operator=(const VariationalBatched&) = delete;

  void configureFromXml(xmlNodePtr node) override;

  void run() override;

  auto getCrowdBundle();

  void enable_sampling();

private:
  VariationalDriverInput variational_driver_input_;
  OwnedPtrList<StepRngHolder> step_context_pool_;

  RefList<StepRngHolder> collectStepContextRefs() const;

  MCRunType getRunKind() override { return MCRunType::VARIATIONAL_BATCH; }
  SampleStore& draw_count_;
  bool sampling_active_;

  template<OffsetKind CT>
  static void propagateWalkers(const PerThreadState& sft,
                             Cohort& cohort,
                             DriverClockSet& driver_timers,
                             StepRngHolder& motion_context_list,
                             bool rebuild_state,
                             bool collect_estimates_now);

  static void runVariationalStep(int cohort_id,
                         const PerThreadState& sft,
                         DriverClockSet& driver_timers,
                         OwnedPtrList<StepRngHolder>& step_rng_holders,
                         OwnedPtrList<Cohort>& cohorts);

  void buildStepContexts(int num_cohorts);

  static size_t rank_sample_budget(const size_t total_block_count,
                                         const size_t block_sample_size,
                                         const size_t walkers_on_rank);

  friend class simlib::test_hooks::VariationalBatchTester;
};

extern std::ostream& operator<<(std::ostream& out_stream, const VariationalBatched& variational_batched);
}

#endif
