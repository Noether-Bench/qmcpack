
#include "VariationalBatched.h"
#include "EstimatorInputBundle.h"
#include "Threading/ParallelRunner.hpp"
#include "Threading/ThreadQuery.hpp"
#include "Transport/UniformAbortError.h"
#include "Transport/CollectiveOps.h"
#include "TrialWF.h"
#include "MiscTools/ClockTracker.h"
#include "ParticleCommon/RandomFiller.h"
#include "SpatialSets/Walkers/WalkerSnapshot.h"
#include "MemoryReport.h"
#include "MCWaveFunctions/TrialWFGradients.hpp"
#include <ParticleSetDispatcher.h>
#include <TrialWFdispatcher.h>
#include <HamiltonianRouter.h>
#include "TimeStepScales.hpp"
#include "Tracing/WalkerTraceManager.h"

namespace simlib
{
VariationalBatched::VariationalBatched(const ProjectInfo& project_info,
                       MCDriverInput&& mc_driver_input,
                       OwnedPtr<EstimatorHubBlocked>&& constructed_estimators,
                       VariationalDriverInput&& input,
                       ReplicaConfigurations& wc,
                       WalkerPool&& pop,
                       const RefList<RngInterface<FullReal>>& rng_handles,
                       SampleStore& draw_total,
                       MpiContext& comm)
    : MCDriverNew(project_info,
                   std::move(mc_driver_input),
                   std::move(constructed_estimators),
                   wc,
                   std::move(pop),
                   rng_handles,
                   "VariationalBatched::",
                   comm,
                   "VariationalBatched"),
      variational_driver_input_(input),
      draw_count_(draw_total),
      sampling_active_(false)
{}

namespace
{
void acceptAllParticleMoves(const RefListWithHead<TrialWF>& walker_trial_wfs,
                            const std::vector<MCTraits::WorkFloatType>& prev_log_psi,
                            const std::vector<bool>& move_valid_flags,
                            const int particle_population,
                            RngInterface<MCTraits::FullReal>& rng,
                            std::vector<bool>& walker_accepted,
                            Cohort& cohort)
{
  const int walker_population = walker_accepted.size();
  for (int iw = 0; iw < walker_population; ++iw)
  {
    bool walker_moves_valid = true;
    for (int iat = 0; iat < particle_population; ++iat)
      if (!move_valid_flags[iat * walker_population + iw])
      {
        walker_accepted[iw] = false;
        walker_moves_valid  = false;
        break;
      }

    if (walker_moves_valid)
    {
      const MCTraits::WorkFloatType accept_prob = std::exp(2.0 * (walker_trial_wfs[iw].readLogAmplitude() - prev_log_psi[iw]));
      walker_accepted[iw]                       = rng() < accept_prob;
    }
  }

  for (int iw = 0; iw < walker_population; ++iw)
    if (walker_accepted[iw])
      cohort.markAcceptedBatch(particle_population);
    else
      cohort.markRejectedBatch(particle_population);
}
} // namespace

template<OffsetKind CT>
void VariationalBatched::propagateWalkers(const PerThreadState& sft,
                                Cohort& cohort,
                                MCDriverNew::DriverClockSet& driver_timers,
                                StepRngHolder& step_workspace,
                                bool rebuild_state,
                                bool collect_estimates_now)
{
  if (cohort.size() == 0)
    return;
  const ParticleSetDispatcher particle_batcher(!sft.serialized_cohort_mode);
  const TrialWFdispatcher trial_wf_dispatcher(!sft.serialized_cohort_mode);
  const HamiltonianRouter hamiltonian_batcher(!sft.serialized_cohort_mode);
  auto& walker_list = cohort.get_walker_handles();
  const RefListWithHead<ParticleSystem> walker_electron_sets(cohort.get_walker_particle_sets()[0], cohort.get_walker_particle_sets());
  const RefListWithHead<TrialWF> walker_trial_wfs(cohort.get_walker_trial_wfs()[0], cohort.get_walker_trial_wfs());

  driver_timers.team_lock_timer.start();
  WorkspaceTeamLock<ParticleSystem> particle_resource_guard(cohort.sharedResourceSet().particle_shared, walker_electron_sets);
  WorkspaceTeamLock<TrialWF> trial_wf_resource_guard(cohort.sharedResourceSet().trial_wf_shared, walker_trial_wfs);
  driver_timers.team_lock_timer.grid_end_value();
  if (sft.mc_run_input.get_debug_check_mask() & DebugCheckFlags::VERIFY_LOGGRAD_AFTER_LOAD)
    validateLogAndDerivs(cohort, "checkGL_after_load", sft.serialized_cohort_mode);

  if (sft.mc_run_input.get_move_scheme() == "allp")
  {
    if constexpr (CT == OffsetKind::POS)
    {
      ScopedWallTimer all_particle_move_timer(driver_timers.full_move_timer);
      const int walker_population   = cohort.size();
      auto& walker_head     = walker_electron_sets.getHead();
      const int particle_population = walker_head.particleCount();

      std::vector<bool> move_valid_flags(walker_population * particle_population);
      std::vector<bool> walker_accepted(walker_population);
      const std::vector<bool> walker_eval_mask(walker_population, true);
      std::vector<WorkFloatType> prev_log_psi(walker_population);
      MoveOffsets<CT> all_gaussian_moves(walker_population * particle_population);

      for (int inner_step = 0; inner_step < sft.mc_run_input.get_inner_steps(); ++inner_step)
      {
        fillGaussianWithEngine(all_gaussian_moves, step_workspace.access_rng_source());
        for (int ig = 0; ig < walker_head.species_total(); ++ig)
        {
          TimeStepScales<WorkFloatType, CT> tau_params(sft.mc_run_input.get_time_step(), 1.0 / walker_head.get_group_masses()[ig],
                                       sft.mc_run_input.get_spin_step_mass());
          for (int iat = walker_head.first(ig); iat < walker_head.last(ig); ++iat)
            for (int iw = 0; iw < walker_population; ++iw)
              all_gaussian_moves.position_keys[iat * walker_population + iw] *= tau_params.sqrt_timestep;
        }

        for (int iw = 0; iw < walker_population; ++iw)
          prev_log_psi[iw] = walker_trial_wfs[iw].readLogAmplitude();

        particle_batcher.auto_makeMoveAllParticles(walker_electron_sets, all_gaussian_moves, move_valid_flags);
        trial_wf_dispatcher.auto_computeLogPsiAllParticles(walker_trial_wfs, walker_electron_sets, walker_eval_mask);

        acceptAllParticleMoves(walker_trial_wfs, prev_log_psi, move_valid_flags, particle_population,
                               step_workspace.access_rng_source(), walker_accepted, cohort);

        particle_batcher.auto_accept_rejectMoveAllParticles(walker_electron_sets, walker_accepted);
        trial_wf_dispatcher.auto_accept_rejectMoveAllParticles(walker_trial_wfs, walker_electron_sets, walker_accepted);
      }
    }
    else
    {
      throw std::runtime_error("VariationalBatched only supports OffsetKind::POS for allp moves!");
    }
  }
  else
  {
    ScopedWallTimer particle_move_timer_scope(driver_timers.single_move_timer);
    const int walker_population   = cohort.size();
    auto& walker_head     = walker_electron_sets.getHead();
    const int particle_population = walker_head.particleCount();
    const bool drift_enabled    = sft.variational_input.get_use_log_grad();
    auto& step_rng              = step_workspace.access_rng_source();

    std::vector<bool> move_valid_flags(walker_population);
    std::vector<TrialWF::WaveAmplitude> ratio_values(walker_population);
    std::vector<WorkFloatType> log_green_fwd(walker_population);
    std::vector<WorkFloatType> log_backward_kernel(walker_population);
    std::vector<WorkFloatType> rand_draw(walker_population);

    std::vector<bool> accepted_flags;
    std::vector<std::reference_wrapper<TrialWF>> trial_wf_accept_list, trial_wf_reject_list;
    accepted_flags.reserve(walker_population);

    MoveOffsets<CT> drift_vectors(walker_population), backward_drifts(walker_population);
    MoveOffsets<CT> all_gaussian_moves(walker_population * particle_population), particle_displacements(walker_population);
    TrialWFGradients<CT> grads_current(walker_population), grads_proposed(walker_population);

    auto recordMoveOutcome = [&cohort, &accepted_flags](bool move_taken) {
      if (move_taken)
        cohort.markAccepted();
      else
        cohort.markRejected();
      accepted_flags.push_back(move_taken);
    };

    for (int inner_step = 0; inner_step < sft.mc_run_input.get_inner_steps(); inner_step++)
    {
      fillGaussianWithEngine(all_gaussian_moves, step_rng);

      for (int ig = 0; ig < walker_head.species_total(); ++ig)
      {
        TimeStepScales<WorkFloatType, CT> tau_params(sft.mc_run_input.get_time_step(), 1.0 / walker_head.get_group_masses()[ig],
                                     sft.mc_run_input.get_spin_step_mass());

        trial_wf_dispatcher.auto_setupGroup(walker_trial_wfs, walker_electron_sets, ig);

        for (int iat = walker_head.first(ig); iat < walker_head.last(ig); ++iat)
        {
          all_gaussian_moves.takeSlice(iat * walker_population, walker_population, particle_displacements);
          scaleByRootTau(tau_params, particle_displacements);

          if (drift_enabled)
          {
            trial_wf_dispatcher.auto_evaluateGradient(walker_trial_wfs, walker_electron_sets, iat, grads_current);
            sft.drift_adjuster.computeDrifts(tau_params, grads_current, drift_vectors);
            drift_vectors += particle_displacements;
          }
          else
            drift_vectors = particle_displacements;

          particle_batcher.auto_makeMove(walker_electron_sets, iat, drift_vectors, move_valid_flags);

          if (drift_enabled)
          {
            trial_wf_dispatcher.auto_computeRatioGrad(walker_trial_wfs, walker_electron_sets, iat, ratio_values, grads_proposed);

            computeLogProposalDensity(tau_params, particle_displacements, log_green_fwd);

            sft.drift_adjuster.computeDrifts(tau_params, grads_proposed, backward_drifts);

            backward_drifts += drift_vectors;

            computeLogProposalDensity(tau_params, backward_drifts, log_backward_kernel);
          }
          else
            trial_wf_dispatcher.auto_computeRatio(walker_trial_wfs, walker_electron_sets, iat, ratio_values);

          std::transform(ratio_values.begin(), ratio_values.end(), rand_draw.begin(), [](auto ratio) { return std::norm(ratio); });

          accepted_flags.clear();

          for (int accept_idx = 0; accept_idx < walker_population; ++accept_idx)
            recordMoveOutcome(move_valid_flags[accept_idx] &&
                              rand_draw[accept_idx] >= std::numeric_limits<WorkFloatType>::epsilon() &&
                              step_rng() < rand_draw[accept_idx] * std::exp(log_backward_kernel[accept_idx] - log_green_fwd[accept_idx]));

          trial_wf_dispatcher.auto_accept_rejectMove(walker_trial_wfs, walker_electron_sets, iat, accepted_flags, true);

          particle_batcher.auto_accept_rejectMove<CT>(walker_electron_sets, iat, accepted_flags);
        }
      }
      trial_wf_dispatcher.auto_finalizeUpdates(walker_trial_wfs);
    }

    particle_batcher.auto_donePbyP(walker_electron_sets);
  }

  {
    ScopedWallTimer buffer_update_timer(driver_timers.gradient_eval_timer);
    trial_wf_dispatcher.auto_evaluateGradLaplacian(walker_trial_wfs, walker_electron_sets, rebuild_state);
    if (sft.mc_run_input.get_debug_check_mask() & DebugCheckFlags::VERIFY_LOGGRAD_AFTER_MOVES)
      validateLogAndDerivs(cohort, "checkGL_after_moves", sft.serialized_cohort_mode);
    particle_batcher.auto_saveWalker(walker_electron_sets, walker_list);
  }

  const RefListWithHead<MCHamiltonian> hamiltonian_per_walker(cohort.get_walker_hamiltonian_slots()[0],
                                                                cohort.get_walker_hamiltonian_slots());
  {
    ScopedWallTimer hamiltonian_eval_timer(driver_timers.energy_eval_timer);
    WorkspaceTeamLock<MCHamiltonian> hamiltonian_resource_guard(cohort.sharedResourceSet().hamiltonian_shared, hamiltonian_per_walker);
    std::vector<MCHamiltonian::FullReal> walker_energy_values(
        hamiltonian_batcher.auto_evaluate(hamiltonian_per_walker, walker_trial_wfs, walker_electron_sets));

    auto storeEnergyInWalker = [](LatticeWalker& walker, TrialWF& twf, auto& energy_sample) {
      walker.refreshObservables(twf.readLogAmplitude(), twf.readPhaseAngle(), energy_sample);
    };
    for (int iw = 0; iw < cohort.size(); ++iw)
      storeEnergyInWalker(walker_list[iw], walker_trial_wfs[iw], walker_energy_values[iw]);
  }

  {
    ScopedWallTimer observable_eval_timer(driver_timers.observable_timer);
    auto evaluateAuxiliaryTerms = [](MCHamiltonian& ham, TrialWF& psi, ParticleSystem& particle_set,
                                                     LatticeWalker& walker) { ham.evaluateExtraOps(psi, particle_set, walker); };
    for (int iw = 0; iw < cohort.size(); ++iw)
      evaluateAuxiliaryTerms(hamiltonian_per_walker[iw], walker_trial_wfs[iw], walker_electron_sets[iw], walker_list[iw]);

    auto recordHamProperties = [](MCHamiltonian& ham, LatticeWalker& walker) {
      ham.storeProperty(walker.getPropertyData());
    };
    for (int iw = 0; iw < cohort.size(); ++iw)
      recordHamProperties(hamiltonian_per_walker[iw], walker_list[iw]);
  }

  if (collect_estimates_now)
  {
    ScopedWallTimer estimator_timing_scope(driver_timers.measurement_timer);
    cohort.accumulate(step_workspace.access_rng_source());
  }

  cohort.recordStepWalkerLog(sft.cumulative_step);

}

template void VariationalBatched::propagateWalkers<OffsetKind::POS>(const PerThreadState& sft,
                                                          Cohort& cohort,
                                                          MCDriverNew::DriverClockSet& driver_timers,
                                                          StepRngHolder& step_workspace,
                                                          bool rebuild_state,
                                                          bool collect_estimates_now);

template void VariationalBatched::propagateWalkers<OffsetKind::SPIN_AUGMENTED>(const PerThreadState& sft,
                                                               Cohort& cohort,
                                                               MCDriverNew::DriverClockSet& driver_timers,
                                                               StepRngHolder& step_workspace,
                                                               bool rebuild_state,
                                                               bool collect_estimates_now);

void VariationalBatched::buildStepContexts(int num_cohorts)
{
  assert(num_cohorts <= rng_handles_.size());
  step_context_pool_.resize(num_cohorts);
  for (int i = 0; i < num_cohorts; ++i)
    step_context_pool_[i] = std::make_unique<StepRngHolder>(rng_handles_[i]);
}

void VariationalBatched::runVariationalStep(int cohort_id,
                            const PerThreadState& sft,
                            DriverClockSet& driver_timers,
                            OwnedPtrList<StepRngHolder>& step_rng_holders,
                            OwnedPtrList<Cohort>& cohorts)
{
  Cohort& cohort = *(cohorts[cohort_id]);
  cohort.assignRandomGenerator(step_rng_holders[cohort_id]->access_rng_source());
  const IndexInteger sample_step = sft.sample_step;
  const bool refresh_this_step = (sft.in_refresh_block && (sample_step + 1) == sft.block_step_count);
  const bool collect_estimates_now = (sample_step % sft.mc_run_input.get_estimator_sampling_period() == 0);
  const bool use_spinor_path            = sft.walker_ensemble.get_primary_electrons().usesSpinor();
  if (use_spinor_path)
    propagateWalkers<OffsetKind::SPIN_AUGMENTED>(sft, cohort, driver_timers, *step_rng_holders[cohort_id], refresh_this_step,
                                         collect_estimates_now);
  else
    propagateWalkers<OffsetKind::POS>(sft, cohort, driver_timers, *step_rng_holders[cohort_id], refresh_this_step,
                                    collect_estimates_now);
}

void VariationalBatched::configureFromXml(xmlNodePtr node)
{
  ScopedWallTimer timer_scope_guard(stage_timers_.init_phase_timer);
  write_memory_report("VariationalBatched before initialization", run_log());

  MCDriverNew::WalkerAllocation awc =
      computeWalkerAllocation(mpiContext, walker_store_ref_.getLiveWalkerCount(), mc_driver_input_.get_walker_budget(),
                              mc_driver_input_.get_rank_walker_count(), 1.0,
                              determineNumCohorts(mc_driver_input_.get_num_cohorts(), rng_handles_.size()));

  block_step_count_ = derivePerBlockStepCount(awc.total_walker_count, mc_driver_input_.get_sample_request(),
                                            mc_driver_input_.get_target_steps(), mc_driver_input_.get_block_limit());

  initPopulationAndCohorts(awc);
  buildStepContexts(cohorts_.size());

  if (mc_driver_input_.get_imbalance_tracking())
    reportRankImbalance("Startup");
}

size_t VariationalBatched::rank_sample_budget(const size_t total_block_count,
                                            const size_t block_sample_size,
                                            const size_t walkers_on_rank)
{ return total_block_count * block_sample_size * walkers_on_rank; }

void VariationalBatched::run()
{
  IndexInteger total_block_count = mc_driver_input_.get_block_limit();
  measurement_manager_->beginDriverRun(get_output_stem());

  WalkerTraceManager walker_log_hub(walker_log_settings, walker_log_enabled, get_output_stem(), mpiContext);
  for (auto& cohort : cohorts_)
    cohort->attachLogRecorder(walker_log_hub.newTraceCollector());
  walker_log_hub.beginRun(Cohort::listWalkerLogRecorders(cohorts_));

  PerThreadState variational_state(mc_driver_input_, variational_driver_input_, *drift_damping_kind_, walker_pool_, block_step_count_,
                           serialized_cohort_mode_);

  LoopClock<> variational_loop;
  LoopGuard<> runtimeMonitor(clock_tracker, project_info_, "VariationalBatched driver", "block", mpiContext);

  {
    ScopedWallTimer timer_scope_guard(stage_timers_.walker_setup_timer);
    ParallelRunner<> section_start_runner;
    auto step_context_pool_refs = collectStepContextRefs();
    section_start_runner(cohorts_.size(), bootstrapLogEvaluation, cohorts_, step_context_pool_refs, serialized_cohort_mode_,
                       WalkerWeights::Reset);
    write_memory_report("VariationalBatched after bootstrapLogEvaluation", run_summary());
    if (mc_driver_input_.get_imbalance_tracking())
      reportRankImbalance("InitialLogEvaluation");
  }

  ScopedWallTimer timer_scope_guard(stage_timers_.sampling_timer);
  ParallelRunner<> cohort_task;

  if (mc_driver_input_.get_burn_in_steps() > 0)
  {
    StopWatch equilibration_timer;
    auto runEquilibrationStep = [](int cohort_id, PerThreadState& sft, DriverClockSet& driver_timers,
                            OwnedPtrList<StepRngHolder>& step_rng_holders, OwnedPtrList<Cohort>& cohorts) {
      Cohort& cohort                    = *(cohorts[cohort_id]);
      const bool rebuild_state            = false;
      const bool collect_estimates_now = false;
      const bool use_spinor_path            = sft.walker_ensemble.get_primary_electrons().usesSpinor();
      if (use_spinor_path)
        propagateWalkers<OffsetKind::SPIN_AUGMENTED>(sft, cohort, driver_timers, *step_rng_holders[cohort_id], rebuild_state,
                                             collect_estimates_now);
      else
        propagateWalkers<OffsetKind::POS>(sft, cohort, driver_timers, *step_rng_holders[cohort_id], rebuild_state,
                                        collect_estimates_now);
    };

    for (int sample_step = 0; sample_step < mc_driver_input_.get_burn_in_steps(); ++sample_step)
    {
      ScopedWallTimer timer_scope_guard(stage_timers_.step_loop_timer);
      cohort_task(cohorts_.size(), runEquilibrationStep, variational_state, stage_timers_, step_context_pool_, cohorts_);
    }

    write_memory_report("VariationalBatched after Warmup", run_log());
    if (mc_driver_input_.get_imbalance_tracking())
      reportRankImbalance("Warmup");

    run_log() << "VMC Warmup completed in " << std::setprecision(4) << equilibration_timer.elapsed() << " secs" << std::endl;
  }

  mpiContext.syncRanks();

  int cumulative_step = 0;
  for (int block = 0; block < total_block_count; ++block)
  {
    if (runtimeMonitor.pollStopRequest(variational_loop, block))
      break;

    {
      TimedScope<LoopClock<>> variational_step_timer(variational_loop);
      variational_state.properties_refresh_period =
          (mc_driver_mode_[MC_UPDATE_MODE]) ? mc_driver_input_.get_property_refresh_period() : 0;
      variational_state.in_refresh_block = mc_driver_input_.get_recompute_block_gap()
          ? (1 + block) % mc_driver_input_.get_recompute_block_gap() == 0
          : false;

      measurement_manager_->beginBlock(block_step_count_);

      for (auto& cohort : cohorts_)
        cohort->beginBlock(block_step_count_);

      for (int sample_step = 0; sample_step < block_step_count_; ++sample_step, ++cumulative_step)
      {
        ScopedWallTimer timer_scope_guard(stage_timers_.step_loop_timer);
        variational_state.sample_step        = sample_step;
        variational_state.cumulative_step = cumulative_step;
        cohort_task(cohorts_.size(), runVariationalStep, variational_state, stage_timers_, step_context_pool_, cohorts_);

        if (sampling_active_)
        {
          const auto& electron_sets = walker_pool_.get_particle_sets();
          for (const auto& walker : electron_sets)
          {
            draw_count_.pushSample(WalkerSnapshot(*walker));
          }
        }
      }

      write_memory_report("VariationalBatched after a block", run_debug_stream());
      if (mc_driver_input_.get_imbalance_tracking())
        reportRankImbalance("Block " + std::to_string(block));
      close_block_stats();
      walker_log_hub.saveBuffers();
      saveBlockRecord(block);
    }

    run_log() << runtimeMonitor.buildProgressReport(variational_loop, block, total_block_count);
  }

  {
    std::ostringstream o;
    const auto closing_estimate = measurement_manager_->estimateEnergyVariance();
    o << "====================================================";
    o << "\n  End of a VMC section";
    o << "\n    WalkerMC counter        = " << project_info_.getSeriesOrdinal();
    o << "\n    time sample_step          = " << mc_driver_input_.get_time_step();
    o << "\n    reference energy_unit_set   = " << closing_estimate.mean;
    o << "\n    reference sample_variance = " << closing_estimate.sample_variance;
    o << "\n====================================================";
    run_log() << o.str() << std::endl;
  }

  write_memory_report("VariationalBatched ends", run_log());

  walker_log_hub.endRun();
  measurement_manager_->endDriverRun();

  closeOutBlock(total_block_count, true);
}

RefList<MCDriverNew::StepRngHolder> VariationalBatched::collectStepContextRefs() const
{
  RefList<StepRngHolder> refs;
  refs.reserve(step_context_pool_.size());
  for (auto& step_context_item : step_context_pool_)
    refs.push_back(*step_context_item);
  return refs;
}

void VariationalBatched::enable_sampling()
{
  assert(block_step_count_ > 0 && "VariationalBatched::enable_sampling block_step_count_ must be positive!");
  auto draw_total = rank_sample_budget(mc_driver_input_.get_block_limit(), block_step_count_,
                                          walker_pool_.get_local_walker_count());
  draw_count_.setSampleCapacity(draw_total);
  sampling_active_ = true;

  auto global_sample_count = draw_total * walker_pool_.get_rank_count();
  run_log() << "VariationalBatched Driver collecting samples, samples per rank = " << draw_total << std::endl
            << "                                      total draw_total    = " << global_sample_count << std::endl
            << std::endl;
}

}
