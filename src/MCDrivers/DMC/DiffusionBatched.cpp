
#include <functional>
#include <cassert>
#include <cmath>

#include "DiffusionBatched.h"
#include "TensorDiffusion.h"
#include "MCDrivers/DriftAdjusterBase.h"
#include "Threading/ParallelRunner.hpp"
#include "Threading/ThreadQuery.hpp"
#include "Transport/UniformAbortError.h"
#include "Transport/CollectiveOps.h"
#include "ParticleCommon/RandomFiller.h"
#include "MiscTools/ClockTracker.h"
#include "MiscTools/TraceScopeLog.h"
#include "MCDrivers/DMC/WalkerBrancher.h"
#include "MCDrivers/FixedNodeBranch.h"
#include <ParticleSetDispatcher.h>
#include <TrialWFdispatcher.h>
#include <HamiltonianRouter.h>
#include "EstimatorInputBundle.h"
#include "MemoryReport.h"
#include "MCWaveFunctions/TrialWFGradients.hpp"
#include "TimeStepScales.hpp"
#include "Tracing/WalkerTraceManager.h"
#include "CPU/math.hpp"
#include "DiffusionStepContext.h"

namespace simlib
{
using std::placeholders::_1;
using WP       = WalkerSlots::SlotIndex;
using WaveAmplitude = TrialWF::WaveAmplitude;

DiffusionBatched::DiffusionBatched(const ProjectInfo& project_info,
                       MCDriverInput&& mc_driver_input,
                       OwnedPtr<EstimatorHubBlocked>&& constructed_estimators,
                       DiffusionDriverInput&& input,
                       ReplicaConfigurations& wc,
                       WalkerPool&& pop,
                       const RefList<RngInterface<FullReal>>& rng_handles,
                       MpiContext& comm)
    : MCDriverNew(project_info,
                   std::move(mc_driver_input),
                   std::move(constructed_estimators),
                   wc,
                   std::move(pop),
                   rng_handles,
                   "DiffusionBatched::",
                   comm,
                   "DiffusionBatched"),
      diffusion_input_(input),
      use_second_order_move_(diffusion_input_.get_potential_diffusion_enabled()),
      diffusion_timers_("DiffusionBatched::")
{
  if (use_second_order_move_)
  {
    assert(!walker_pool_.get_primary_electrons().usesSpinor() && "L2 diffusion is not supported for spinor particle sets.");
    assert(walker_pool_.get_primary_hamiltonian().has_potential_diffusion() &&
           "L2 diffusion was requested, but the Hamiltonian has no L2 potential.");
  }
}

DiffusionBatched::~DiffusionBatched() = default;

namespace
{
void loadCohortWalkers(const ParticleSetDispatcher& particle_batcher,
                       const TrialWFdispatcher& trial_wf_dispatcher,
                       const RefList<LatticeWalker>& walker_list,
                       const RefListWithHead<ParticleSystem>& walker_electron_sets,
                       const RefListWithHead<TrialWF>& walker_trial_wfs)
{
  std::vector<bool> refresh_mask;
  refresh_mask.reserve(walker_list.size());
  for (LatticeWalker& current_walker : walker_list)
  {
    refresh_mask.push_back(current_walker.isModified);
    current_walker.isModified = false;
  }
  particle_batcher.auto_loadWalker(walker_electron_sets, walker_list, refresh_mask, true);
  trial_wf_dispatcher.auto_recomputeMasked(walker_trial_wfs, walker_electron_sets, refresh_mask);
}
} // namespace

template<OffsetKind CT>
void DiffusionBatched::propagateWalkers(const PerThreadState& sft,
                                Cohort& cohort,
                                DriverClockSet& driver_timers,
                                DiffusionTimers& diffusion_timers,
                                DiffusionStepContext& step_workspace,
                                bool rebuild_state,
                                bool collect_estimates_now)
{
  const ParticleSetDispatcher particle_batcher(!sft.serialized_cohort_mode);
  const TrialWFdispatcher trial_wf_dispatcher(!sft.serialized_cohort_mode);
  const HamiltonianRouter hamiltonian_batcher(!sft.serialized_cohort_mode);

  auto& walker_list = cohort.get_walker_handles();
  const RefListWithHead<ParticleSystem> walker_electron_sets(cohort.get_walker_particle_sets()[0], cohort.get_walker_particle_sets());
  const RefListWithHead<TrialWF> walker_trial_wfs(cohort.get_walker_trial_wfs()[0], cohort.get_walker_trial_wfs());
  const RefListWithHead<MCHamiltonian> hamiltonian_per_walker(cohort.get_walker_hamiltonian_slots()[0],
                                                                cohort.get_walker_hamiltonian_slots());

  driver_timers.team_lock_timer.start();
  WorkspaceTeamLock<ParticleSystem> particle_resource_guard(cohort.sharedResourceSet().particle_shared, walker_electron_sets);
  WorkspaceTeamLock<TrialWF> trial_wf_resource_guard(cohort.sharedResourceSet().trial_wf_shared, walker_trial_wfs);
  WorkspaceTeamLock<MCHamiltonian> hamiltonian_resource_guard(cohort.sharedResourceSet().hamiltonian_shared, hamiltonian_per_walker);
  driver_timers.team_lock_timer.grid_end_value();

  {
    ScopedWallTimer refresh_timer(diffusion_timers.step_begin_refresh_timer);
    loadCohortWalkers(particle_batcher, trial_wf_dispatcher, walker_list, walker_electron_sets, walker_trial_wfs);
  }

  const int walker_population   = cohort.size();
  auto& pset_head       = walker_electron_sets.getHead();
  const int particle_population = pset_head.particleCount();

  std::vector<bool> move_valid_flags(walker_population);
  MoveOffsets<CT> drift_vectors(walker_population), backward_drifts(walker_population);
  MoveOffsets<CT> all_gaussian_moves(walker_population * particle_population), particle_displacements(walker_population);
  TrialWFGradients<CT> grads_current(walker_population), grads_proposed(walker_population);

  fillGaussianWithEngine(all_gaussian_moves, step_workspace.access_rng_source());

  std::vector<WaveAmplitude> ratio_values(walker_population, WaveAmplitude(0.0));
  std::vector<WorkFloatType> log_green_fwd(walker_population, 0.0);
  std::vector<WorkFloatType> log_backward_kernel(walker_population, 0.0);
  std::vector<WorkFloatType> rand_draw(walker_population, 0.0);

  std::vector<bool> accepted_flags;
  accepted_flags.reserve(walker_population);
  const WorkFloatType min_acceptance_ratio = std::numeric_limits<WorkFloatType>::epsilon();

  std::vector<FullReal> previous_energies(walker_population);
  std::transform(walker_list.begin(), walker_list.begin() + walker_population, previous_energies.begin(),
                 [](LatticeWalker& walker) { return walker.PropertyStore(WP::LOCAL_ENERGY_PROP); });

  std::vector<WorkFloatType> proposed_disp_sq(walker_population, 0.0);
  std::vector<WorkFloatType> accepted_disp_sq(walker_population, 0.0);

  {
    ScopedWallTimer particle_move_timer_scope(driver_timers.single_move_timer);
    for (int ig = 0; ig < pset_head.species_total(); ++ig)
    {
      TimeStepScales<WorkFloatType, CT> tau_params(sft.mc_run_input.get_time_step(), 1.0 / pset_head.get_group_masses()[ig],
                                   sft.mc_run_input.get_spin_step_mass());

      trial_wf_dispatcher.auto_setupGroup(walker_trial_wfs, walker_electron_sets, ig);

      for (int iat = pset_head.first(ig); iat < pset_head.last(ig); ++iat)
      {
#ifndef NDEBUG
        std::vector<int> wire_touched_flags(walker_population, 0);
        for (int iw = 0; iw < walker_list.size(); ++iw)
        {
          walker_list[iw].get().get_was_transferred() ? wire_touched_flags[iw] = 1
                                                   : wire_touched_flags[iw] = 0;
        }
#endif
        all_gaussian_moves.takeSlice(iat * walker_population, walker_population, particle_displacements);

        std::vector<WorkFloatType> rr(walker_population, 0.0);
        assert(rr.size() == particle_displacements.position_keys.size());
        std::transform(particle_displacements.position_keys.begin(), particle_displacements.position_keys.end(), rr.begin(),
                       [t = tau_params.timestep_over_mass](auto& step_displacement) { return t * dot(step_displacement, step_displacement); });

        trial_wf_dispatcher.auto_evaluateGradient(walker_trial_wfs, walker_electron_sets, iat, grads_current);
        if (step_workspace.second_order_workspace)
        {
          if constexpr (CT == OffsetKind::POS)
          {
            const TensorDiffusion::CohortRefs cohort_refs{particle_batcher, hamiltonian_batcher, walker_electron_sets,
                                                          hamiltonian_per_walker};
            TensorDiffusion::stageProposal(tau_params, grads_current, iat, cohort_refs, particle_displacements, drift_vectors,
                                     log_green_fwd, move_valid_flags, *step_workspace.second_order_workspace);
          }
          else
            throw std::runtime_error("L2 diffusion is not supported for spinor particle sets.");
        }
        else
        {
          sft.drift_adjuster.computeDrifts(tau_params, grads_current, drift_vectors);

          scaleByRootTau(tau_params, particle_displacements);
          drift_vectors += particle_displacements;
        }

#ifndef NDEBUG
        for (int i = 0; i < rr.size(); ++i)
          assert(simlib::isfinite(rr[i]));
#endif

        particle_batcher.auto_makeMove(walker_electron_sets, iat, drift_vectors, move_valid_flags);
        if (step_workspace.second_order_workspace)
          TensorDiffusion::maskInvalidMoves(move_valid_flags, *step_workspace.second_order_workspace);

        trial_wf_dispatcher.auto_computeRatioGrad(walker_trial_wfs, walker_electron_sets, iat, ratio_values, grads_proposed);

        if (!step_workspace.second_order_workspace)
          computeLogProposalDensity(tau_params, particle_displacements, log_green_fwd);

        sft.drift_adjuster.computeDrifts(tau_params, grads_proposed, backward_drifts);

        backward_drifts += drift_vectors;

        computeLogProposalDensity(tau_params, backward_drifts, log_backward_kernel);

        auto rejectOnPhaseJump = [&sft](const WaveAmplitude& ratio, int& rejected_flag) {
          if (ratio == WaveAmplitude(0) || sft.reweighting_model.phaseJumped(std::arg(ratio)))
            rejected_flag = 1;
          else
            rejected_flag = 0;
        };

        std::vector<int> local_rejected_moves(walker_population);
        for (int iw = 0; iw < walker_population; ++iw)
        {
          rejectOnPhaseJump(ratio_values[iw], local_rejected_moves[iw]);
          rand_draw[iw] = std::norm(ratio_values[iw]) * std::exp(log_backward_kernel[iw] - log_green_fwd[iw]);
          proposed_disp_sq[iw] += rr[iw];
        }

        accepted_flags.clear();

        for (int iw = 0; iw < walker_population; ++iw)
          if (move_valid_flags[iw] && !local_rejected_moves[iw] && rand_draw[iw] >= min_acceptance_ratio &&
              step_workspace.access_rng_source()() < rand_draw[iw])
          {
            cohort.markAccepted();
            accepted_flags.push_back(true);
            accepted_disp_sq[iw] += rr[iw];
          }
          else
          {
            cohort.markRejected();
            accepted_flags.push_back(false);
          }

        trial_wf_dispatcher.auto_accept_rejectMove(walker_trial_wfs, walker_electron_sets, iat, accepted_flags, true);

        particle_batcher.auto_accept_rejectMove<CT>(walker_electron_sets, iat, accepted_flags);
      }
    }

    trial_wf_dispatcher.auto_finalizeUpdates(walker_trial_wfs);
    particle_batcher.auto_donePbyP(walker_electron_sets);
  }

  {
    ScopedWallTimer buffer_timer_scope(driver_timers.gradient_eval_timer);
    trial_wf_dispatcher.auto_evaluateGradLaplacian(walker_trial_wfs, walker_electron_sets, rebuild_state);
    if (sft.mc_run_input.get_debug_check_mask() & DebugCheckFlags::VERIFY_LOGGRAD_AFTER_MOVES)
      validateLogAndDerivs(cohort, "checkGL_after_moves", sft.serialized_cohort_mode);
    particle_batcher.auto_saveWalker(walker_electron_sets, walker_list);
  }

  {
    ScopedWallTimer hamiltonian_timing_scope(driver_timers.energy_eval_timer);

    std::vector<MCHamiltonian::FullReal> fresh_local_energies(
        step_workspace.nonlocal_operator.nonlocalMoveMode() == NonlocalMoveMode::OFF
            ? hamiltonian_batcher.auto_evaluate(hamiltonian_per_walker, walker_trial_wfs, walker_electron_sets)
            : hamiltonian_batcher.auto_evaluateWithNonLocalMove(hamiltonian_per_walker, walker_trial_wfs, walker_electron_sets));

    auto storeEnergyInWalker = [](LatticeWalker& walker, TrialWF& twf, auto energy_sample, auto accepted_disp_arg,
                                   auto proposed_disp_arg) {
      walker.refreshObservables(twf.readLogAmplitude(), twf.readPhaseAngle(), energy_sample, accepted_disp_arg, proposed_disp_arg, 1.0);
    };

    for (int iw = 0; iw < walker_list.size(); ++iw)
    {
      storeEnergyInWalker(walker_list[iw], walker_trial_wfs[iw], fresh_local_energies[iw], accepted_disp_sq[iw], proposed_disp_sq[iw]);
      FullReal weight_multiplier = sft.reweighting_model.branchFactor(fresh_local_energies[iw], previous_energies[iw]);
      walker_list[iw].get().BranchWeight *= weight_multiplier;
      if (proposed_disp_sq[iw] > 0)
        walker_list[iw].get().Age = 0;
      else
        walker_list[iw].get().Age++;
    }
  }

  {
    ScopedWallTimer observables_timing_scope(driver_timers.observable_timer);

    for (int iw = 0; iw < walker_list.size(); ++iw)
      hamiltonian_per_walker[iw].evaluateExtraOps(walker_trial_wfs[iw], walker_electron_sets[iw], walker_list[iw]);

    for (int iw = 0; iw < walker_list.size(); ++iw)
      hamiltonian_per_walker[iw].storeProperty(walker_list[iw].get().getPropertyData());
  }

  if (collect_estimates_now)
  {
    ScopedWallTimer estimator_timing_scope(driver_timers.measurement_timer);
    cohort.accumulate(step_workspace.access_rng_source());
  }

  cohort.recordStepWalkerLog(sft.cumulative_step);

  {
    ScopedWallTimer nonlocal_move_timer(diffusion_timers.nonlocal_move_timer);

    const auto walker_population = walker_list.size();
    std::vector<int> walker_nonlocal_accept_counts(walker_population, 0);
    RefList<LatticeWalker> relocated_walkers;
    RefListWithHead<ParticleSystem> relocated_walker_elecs(cohort.get_walker_particle_sets()[0]);
    RefListWithHead<TrialWF> relocated_walker_twfs(cohort.get_walker_trial_wfs()[0]);
    relocated_walkers.reserve(walker_population);
    relocated_walker_elecs.reserve(walker_population);
    relocated_walker_twfs.reserve(walker_population);

    walker_nonlocal_accept_counts = hamiltonian_batcher.auto_applyNonLocalMoves(hamiltonian_per_walker, walker_trial_wfs,
                                                                            walker_electron_sets, step_workspace.nonlocal_operator);

    for (int iw = 0; iw < walker_list.size(); ++iw)
      if (walker_nonlocal_accept_counts[iw] > 0)
      {
        cohort.markNonlocalAccepted(walker_nonlocal_accept_counts[iw]);
        relocated_walkers.push_back(walker_list[iw]);
        relocated_walker_elecs.push_back(walker_electron_sets[iw]);
        relocated_walker_twfs.push_back(walker_trial_wfs[iw]);
      }

    if (relocated_walkers.size())
    {
      trial_wf_dispatcher.auto_evaluateGradLaplacian(relocated_walker_twfs, relocated_walker_elecs, false);
      if (sft.mc_run_input.get_debug_check_mask() & DebugCheckFlags::VERIFY_LOGGRAD_AFTER_TMOVE)
        validateLogAndDerivs(cohort, "checkGL_after_tmove", sft.serialized_cohort_mode);
      particle_batcher.auto_saveWalker(relocated_walker_elecs, relocated_walkers);
    }
  }
}

template void DiffusionBatched::propagateWalkers<OffsetKind::POS>(const PerThreadState& sft,
                                                          Cohort& cohort,
                                                          DriverClockSet& driver_timers,
                                                          DiffusionTimers& diffusion_timers,
                                                          DiffusionStepContext& step_workspace,
                                                          bool rebuild_state,
                                                          bool collect_estimates_now);

template void DiffusionBatched::propagateWalkers<OffsetKind::SPIN_AUGMENTED>(const PerThreadState& sft,
                                                               Cohort& cohort,
                                                               DriverClockSet& driver_timers,
                                                               DiffusionTimers& diffusion_timers,
                                                               DiffusionStepContext& step_workspace,
                                                               bool rebuild_state,
                                                               bool collect_estimates_now);

void DiffusionBatched::buildStepContexts(int num_cohorts)
{
  assert(num_cohorts <= rng_handles_.size());
  step_context_pool_.resize(num_cohorts);
  for (int i = 0; i < num_cohorts; ++i)
    step_context_pool_[i] =
        std::make_unique<DiffusionStepContext>(rng_handles_[i],
                                             TmoveOperator((!(walker_pool_.get_primary_hamiltonian().hasNonlocalPotential()) ? (NonlocalMoveMode::OFF) : (diffusion_input_.get_nonlocal_move())),
                                                               mc_driver_input_.get_time_step(), diffusion_input_.get_damping_coef(),
                                                               diffusion_input_.get_limit_coef()),
                                             use_second_order_move_);
}

void DiffusionBatched::runDiffusionStep(int cohort_id,
                            const PerThreadState& sft,
                            DriverClockSet& driver_timers,
                            DiffusionTimers& diffusion_timers,
                            OwnedPtrList<DiffusionStepContext>& step_rng_holders,
                            OwnedPtrList<Cohort>& cohorts)
{
  Cohort& cohort = *(cohorts[cohort_id]);

  if (cohort.size() == 0)
    return;

  auto& rng = step_rng_holders[cohort_id]->access_rng_source();
  cohort.assignRandomGenerator(rng);

  const IndexInteger sample_step = sft.sample_step;
  const bool refresh_this_step  = (sft.in_refresh_block && (sample_step + 1) == sft.block_step_count);
  const bool collect_estimates_now = (sample_step % sft.mc_run_input.get_estimator_sampling_period() == 0);
  const bool use_spinor_path            = sft.walker_ensemble.get_primary_electrons().usesSpinor();
  if (use_spinor_path)
    propagateWalkers<OffsetKind::SPIN_AUGMENTED>(sft, cohort, driver_timers, diffusion_timers, *step_rng_holders[cohort_id],
                                         refresh_this_step, collect_estimates_now);
  else
    propagateWalkers<OffsetKind::POS>(sft, cohort, driver_timers, diffusion_timers, *step_rng_holders[cohort_id], refresh_this_step,
                                    collect_estimates_now);
}

void DiffusionBatched::configureFromXml(xmlNodePtr node)
{
  ScopedWallTimer timer_scope_guard(stage_timers_.init_phase_timer);
  write_memory_report("DiffusionBatched before initialization", run_log());

  MCDriverNew::WalkerAllocation awc =
      computeWalkerAllocation(mpiContext, walker_store_ref_.getLiveWalkerCount(), mc_driver_input_.get_walker_budget(),
                              mc_driver_input_.get_rank_walker_count(), diffusion_input_.get_walker_headroom(),
                              determineNumCohorts(mc_driver_input_.get_num_cohorts(), rng_handles_.size()));

  block_step_count_ = derivePerBlockStepCount(awc.total_walker_count, mc_driver_input_.get_sample_request(),
                                            mc_driver_input_.get_target_steps(), mc_driver_input_.get_block_limit());

  initPopulationAndCohorts(awc);
  buildStepContexts(cohorts_.size());

  {
    ScopeTracer PRE("DMC", "resetUpdateEngines");
    StopWatch engine_setup_stopwatch;

    run_log() << "  Creating the branching engine and walker controler" << std::endl;
    const auto ref_energy_policy = diffusion_input_.get_ref_energy_policy();
    run_log() << "    Reference energy is updated using the "
              << (ref_energy_policy == DiffusionRefEnergyScheme::FULL_HISTORY ? "unlimited_history" : "limited_history")
              << " scheme" << std::endl;
    reweighting_model_ =
        std::make_unique<FixedNodeBranch>(mc_driver_input_.get_time_step(), diffusion_input_.get_feedback_gain(), ref_energy_policy);
    reweighting_model_->put(node);

    population_controller_ = std::make_unique<WalkerBrancher>(mpiContext, GlobalRng, diffusion_input_.get_population_reconfig());
    population_controller_->start(get_output_stem());
    population_controller_->put(node);

    std::ostringstream o;
    if (diffusion_input_.get_population_reconfig())
      o << "  Fixed population using population_resample method\n";
    else
      o << "  Fluctuating population\n";

    o << "  Steps per block = " << block_step_count_ << "\n";
    o << "  Number of block_count_target = " << mc_driver_input_.get_block_limit() << "\n";
    run_log() << o.str() << std::endl;

    run_log() << "  DMC RowUpdater Initialization = " << engine_setup_stopwatch.elapsed() << " secs" << std::endl;
  }

  if (mc_driver_input_.get_imbalance_tracking())
    reportRankImbalance("Startup");
}

void DiffusionBatched::run()
{
  IndexInteger total_block_count = mc_driver_input_.get_block_limit();

  measurement_manager_->beginDriverRun(get_output_stem());

  WalkerTraceManager walker_log_hub(walker_log_settings, walker_log_enabled, get_output_stem(), mpiContext);
  for (auto& cohort : cohorts_)
    cohort->attachLogRecorder(walker_log_hub.newTraceCollector());
  walker_log_hub.beginRun(Cohort::listWalkerLogRecorders(cohorts_));

  PerThreadState propagation_state(mc_driver_input_, *drift_damping_kind_, *reweighting_model_, walker_pool_, block_step_count_,
                           serialized_cohort_mode_);

  LoopClock<> run_loop_timer;
  LoopGuard<> runtimeMonitor(clock_tracker, project_info_, "DiffusionBatched driver", "block", mpiContext);

  {
    ScopedWallTimer timer_scope_guard(stage_timers_.walker_setup_timer);
    ParallelRunner<> section_start_runner;
    auto step_context_pool_refs = collectStepContextRefs();
    section_start_runner(cohorts_.size(), bootstrapLogEvaluation, cohorts_, step_context_pool_refs, serialized_cohort_mode_,
                       diffusion_input_.get_population_reconfig() ? WalkerWeights::Keep : WalkerWeights::Reset);

    const auto [energy_unit_set, sample_variance] =
        walker_pool_.estimateGlobalEnergyMoments(mpiContext, diffusion_input_.get_population_reconfig());
    const auto population_mode = diffusion_input_.get_population_reconfig() ? FixedNodeBranch::PopulationMode::Fixed
                                                                            : FixedNodeBranch::PopulationMode::Branching;
    reweighting_model_->initBranchState(walker_pool_, energy_unit_set, sample_variance, population_mode, false);
    population_controller_->setReferenceEnergy(reweighting_model_->getTrialEnergy());

    write_memory_report("DiffusionBatched after bootstrapLogEvaluation", run_summary());
    if (mc_driver_input_.get_imbalance_tracking())
      reportRankImbalance("InitialLogEvaluation");
  }

  mpiContext.syncRanks();

  ScopedWallTimer timer_scope_guard(stage_timers_.sampling_timer);
  ParallelRunner<> cohort_task;

  int cumulative_step = 0;
  for (int block = 0; block < total_block_count; ++block)
  {
    if (runtimeMonitor.pollStopRequest(run_loop_timer, block))
      break;

    {
      TimedScope<LoopClock<>> block_timing_guard(run_loop_timer);
      measurement_manager_->beginBlock(block_step_count_);

      propagation_state.properties_refresh_period = (mc_driver_mode_[MC_UPDATE_MODE])
          ? mc_driver_input_.get_property_refresh_period()
          : (mc_driver_input_.get_block_limit() + 1) * block_step_count_;
      propagation_state.in_refresh_block          = mc_driver_input_.get_recompute_block_gap()
          ? (1 + block) % mc_driver_input_.get_recompute_block_gap() == 0
          : false;

      for (OwnedPtr<Cohort>& cohort : cohorts_)
        cohort->beginBlock(block_step_count_);

      for (int sample_step = 0; sample_step < block_step_count_; ++sample_step, ++cumulative_step)
      {
        ScopedWallTimer timer_scope_guard(stage_timers_.step_loop_timer);

        propagation_state.sample_step        = sample_step;
        propagation_state.cumulative_step = cumulative_step;
        cohort_task(cohorts_.size(), runDiffusionStep, propagation_state, stage_timers_, diffusion_timers_, step_context_pool_, cohorts_);

        {
          const int iter = block * block_step_count_ + sample_step;
          population_controller_->resample_population(iter, walker_pool_, iter == 0);
          reweighting_model_->refreshAfterBranching(population_controller_->get_population_stats(),
                                                     walker_pool_.get_primary_electrons().particleCount());
          population_controller_->setReferenceEnergy(reweighting_model_->getTrialEnergy());
        }

        walker_pool_.rebalanceWalkers(cohorts_);
      }
      write_memory_report("DiffusionBatched after a block", run_debug_stream());
      if (mc_driver_input_.get_imbalance_tracking())
        reportRankImbalance("Block " + std::to_string(block));
      close_block_stats();
      walker_log_hub.saveBuffers();
      saveBlockRecord(block);
    }

    run_log() << runtimeMonitor.buildProgressReport(run_loop_timer, block, total_block_count);
  }

  reweighting_model_->reportBranchState();

  write_memory_report("DiffusionBatched ends", run_log());

  walker_log_hub.endRun();
  measurement_manager_->endDriverRun();

  closeOutBlock(total_block_count, true);
}

RefList<MCDriverNew::StepRngHolder> DiffusionBatched::collectStepContextRefs() const
{
  RefList<StepRngHolder> refs;
  refs.reserve(step_context_pool_.size());
  for (auto& step_context_item : step_context_pool_)
    refs.push_back(*step_context_item);
  return refs;
}

}
