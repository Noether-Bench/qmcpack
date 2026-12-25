
#include <limits>
#include <typeinfo>
#include <cmath>
#include <sstream>
#include <numeric>

#include "MCDriverNew.h"
#include "Threading/ParallelRunner.hpp"
#include "ParticleCommon/ParticleCoordTools.h"
#include "ParticleCommon/RandomFiller.h"
#include "TrialWF.h"
#include "MiscTools/SplitEvenly.h"
#include "CoreData/AttributeCollection.h"
#include "Transport/MpiContext.h"
#include "Transport/CollectiveOps.h"
#include "Measurements/EstimatorHubBlocked.h"
#include "hdf/WalkerFileFormat.h"
#include "MiscTools/mc_run_state.h"
#include "Threading/ThreadQuery.hpp"
#include "MCDrivers/DriftAdjusterBuilder.h"
#include <ParticleSetDispatcher.h>
#include <TrialWFdispatcher.h>
#include <HamiltonianRouter.h>
#include "MiscTools/ContainerFormat.hpp"
#include "MiscTools/StopWatch.h"
#include "Transport/UniformAbortError.h"
#include "EstimatorInputBundle.h"
#include "Tracing/WalkerTraceManager.h"
#include "RngManager.h"

namespace simlib
{
MCDriverNew::MCDriverNew(const ProjectInfo& project_info,
                           MCDriverInput&& input,
                           OwnedPtr<EstimatorHubBlocked>&& constructed_estimators,
                           ReplicaConfigurations& wc,
                           WalkerPool&& walker_ensemble,
                           const RefList<RngInterface<FullReal>>& rng_handles,
                           const std::string timer_label,
                           MpiContext& comm,
                           const std::string& MC_driver_kind)
    : MpiContextHolder(comm),
      mc_driver_input_(std::move(input)),
      MCEngineType(MC_driver_kind),
      walker_pool_(std::move(walker_ensemble)),
      serialized_cohort_mode_(mc_driver_input_.hasSerializedWalkers()),
      rng_handles_(rng_handles),
      stage_timers_(timer_label),
      driver_profile_guard_(mc_driver_input_.get_scope_profiling()),
      project_info_(project_info),
      walker_store_ref_(wc)
{
  if (constructed_estimators)
    measurement_manager_ = std::move(constructed_estimators);
  else
    measurement_manager_ = std::make_unique<EstimatorHubBlocked>(walker_pool_.get_primary_hamiltonian(), comm);

  drift_damping_kind_.reset(
      createDriftAdjuster(mc_driver_input_.get_drift_damping_kind(), mc_driver_input_.get_drift_damping_coeff()));

  walkerWriter = std::make_unique<HDFWalkerWriter>(walker_pool_.get_primary_electrons().particleCount(), mpiContext);
}

MCDriverNew::~MCDriverNew() = default;

void MCDriverNew::initPopulationAndCohorts(const WalkerAllocation& awc)
{
  run_summary() << MCEngineType << " Driver running with" << std::endl
                << "             population_size     = " << awc.total_walker_count << std::endl
                << "             walkers_per_process  = " << awc.walkers_per_process << std::endl
                << "             num_cohorts        = " << awc.walkers_per_cohort.size() << std::endl
                << "  on rank 0, walkers_per_cohort = " << awc.walkers_per_cohort << std::endl
                << std::endl
                << "                         step_count = " << block_step_count_
                << (block_step_count_ == mc_driver_input_.get_target_steps() ? ""
                                                                               : " (different from input value " +
                            std::to_string(mc_driver_input_.get_target_steps()) + ")")
                << std::endl
                << "                        block_count_target = " << mc_driver_input_.get_block_limit() << std::endl
                << std::endl;

  walker_pool_.set_global_walker_count(awc.total_walker_count);

  if (mc_driver_input_.hasSerializedWalkers())
  {
    if (measurement_manager_->anyListenerRequired())
      throw UniformAbortError("Serialized walkers ignore multiwalker API's and multiwalker resources and are "
                                    "incompatible with measurements requiring per particle observers");
  }
  else
  {
    if (measurement_manager_->anyListenerRequired())
      walker_pool_.get_primary_hamiltonian().notifyOperatorsOfProbe();

    run_debug() << "Creating multi walker shared resources" << std::endl;
    walker_pool_.get_primary_electrons().registerResources(master_resource_.particle_shared);
    walker_pool_.get_primary_trial_wf().registerResources(master_resource_.trial_wf_shared);
    walker_pool_.get_primary_hamiltonian().registerResources(master_resource_.hamiltonian_shared);
    run_debug() << "Multi walker shared resources creation completed" << std::endl;
  }

  populateLocalWalkers(awc.walkers_per_process[mpiContext.rank()], awc.spare_walker_capacity);

  cohorts_.resize(awc.walkers_per_cohort.size());

  for (int i = 0; i < cohorts_.size(); ++i)
  {
    cohorts_[i] = std::make_unique<Cohort>(*measurement_manager_, master_resource_, walker_pool_.get_primary_electrons(),
                                         walker_pool_.get_primary_trial_wf(), walker_pool_.get_primary_hamiltonian());
  }

  walker_pool_.rebalanceWalkers(cohorts_);
}

void MCDriverNew::attachWalkers(std::vector<xmlNodePtr>& walker_xml_nodes)
{
  if (walker_xml_nodes.empty())
    return;
  const int file_count = walker_xml_nodes.size();

  WalkerFileLoader Walker_input_reader(walker_store_ref_, walker_pool_.get_primary_electrons().particleCount(), mpiContext);
  for (int i = 0; i < walker_xml_nodes.size(); i++)
    if (Walker_input_reader.put(walker_xml_nodes[i]))
      hdf_file_root_ = Walker_input_reader.getLoadedRoot();
  walker_xml_nodes.clear();
  int total_active_walkers = walker_store_ref_.getLiveWalkerCount();
  mpiContext.broadcastFromRoot(total_active_walkers);
  if (total_active_walkers)
    assignWalkerOffsets(walker_store_ref_, mpiContext);
}

void MCDriverNew::attachWalkerLogs(xmlNodePtr walker_log_element)
{
  walker_log_settings.present = false;
  if (walker_log_element)
  {
    walker_log_settings.loadFromXmlNode(walker_log_element);
    walker_log_settings.present = true;
  }
}

void MCDriverNew::saveBlockRecord(int block)
{
  if (mc_driver_input_.get_checkpoint_interval() > 0 && (block + 1) % mc_driver_input_.get_checkpoint_interval() == 0 &&
      (block + 1) < mc_driver_input_.get_block_limit())
  {
    walker_pool_.exportWalkerConfigurations(walker_store_ref_);
    assignWalkerOffsets(walker_store_ref_, mpiContext);
    {
      ScopedWallTimer timer_scope_guard(stage_timers_.snapshot_timer);
      walkerWriter->write_walkers(walker_store_ref_, get_output_stem(), block);
      RngManager::write(rng_handles_, get_output_stem(), mpiContext);
    }
  }
}

void MCDriverNew::bootstrapLogEvaluation(int cohort_id,
                                        OwnedPtrList<Cohort>& cohorts,
                                        const RefList<StepRngHolder>& step_rng_holders,
                                        const bool serialized_cohort_mode,
                                        const WalkerWeights initial_weights)
{
  Cohort& cohort = *(cohorts[cohort_id]);
  if (cohort.size() == 0)
    return;

  StepRngHolder& my_rng_holder(step_rng_holders[cohort_id]);
  cohort.assignRandomGenerator(my_rng_holder.access_rng_source());
  const ParticleSetDispatcher particle_batcher(!serialized_cohort_mode);
  const TrialWFdispatcher trial_wf_dispatcher(!serialized_cohort_mode);
  const HamiltonianRouter hamiltonian_batcher(!serialized_cohort_mode);

  const RefListWithHead<ParticleSystem> walker_electron_sets(cohort.get_walker_particle_sets()[0], cohort.get_walker_particle_sets());
  const RefListWithHead<TrialWF> walker_trial_wfs(cohort.get_walker_trial_wfs()[0], cohort.get_walker_trial_wfs());
  const RefListWithHead<MCHamiltonian> hamiltonian_per_walker(cohort.get_walker_hamiltonian_slots()[0],
                                                                cohort.get_walker_hamiltonian_slots());

  WorkspaceTeamLock<ParticleSystem> particle_resource_guard(cohort.sharedResourceSet().particle_shared, walker_electron_sets);
  WorkspaceTeamLock<TrialWF> trial_wf_resource_guard(cohort.sharedResourceSet().trial_wf_shared, walker_trial_wfs);
  WorkspaceTeamLock<MCHamiltonian> hamiltonian_resource_guard(cohort.sharedResourceSet().hamiltonian_shared, hamiltonian_per_walker);

  auto& walker_list = cohort.get_walker_handles();
  std::vector<bool> refresh_mask(walker_list.size(), true);
  particle_batcher.auto_loadWalker(walker_electron_sets, walker_list, refresh_mask, true);
  particle_batcher.auto_donePbyP(walker_electron_sets);
  trial_wf_dispatcher.auto_computeLogPsi(walker_trial_wfs, walker_electron_sets);

  auto persistParticleState = [](ParticleSystem& particle_set, ParticleSystem::SampleConfig_t& walker) { particle_set.storeWalker(walker); };
  for (int iw = 0; iw < cohort.size(); ++iw)
    persistParticleState(walker_electron_sets[iw], walker_list[iw]);

  std::vector<MCHamiltonian::FullReal> walker_energy_values(
      hamiltonian_batcher.auto_evaluate(hamiltonian_per_walker, walker_trial_wfs, walker_electron_sets));

  auto storeEnergyInWalker = [](LatticeWalker& walker, TrialWF& twf, auto energy_sample) {
    walker.refreshObservables(twf.readLogAmplitude(), twf.readPhaseAngle(), energy_sample);
  };
  for (int iw = 0; iw < cohort.size(); ++iw)
    storeEnergyInWalker(walker_list[iw], walker_trial_wfs[iw], walker_energy_values[iw]);

  auto evaluateAuxiliaryTerms = [](MCHamiltonian& ham, TrialWF& psi, ParticleSystem& particle_set,
                                                   LatticeWalker& walker) { ham.evaluateExtraOps(psi, particle_set, walker); };
  for (int iw = 0; iw < cohort.size(); ++iw)
    evaluateAuxiliaryTerms(hamiltonian_per_walker[iw], walker_trial_wfs[iw], walker_electron_sets[iw], walker_list[iw]);

  auto recordHamProperties = [](MCHamiltonian& ham, LatticeWalker& walker) {
    ham.storeProperty(walker.getPropertyData());
  };
  for (int iw = 0; iw < cohort.size(); ++iw)
    recordHamProperties(hamiltonian_per_walker[iw], walker_list[iw]);

  for (LatticeWalker& walker : walker_list)
  {
    if (initial_weights == WalkerWeights::Reset)
      walker.BranchWeight = 1.;
    walker.isModified = false;
  }
}

int MCDriverNew::determineNumCohorts(const int requested_num_cohorts, const int rng_source_count)
{
  int num_cohorts = requested_num_cohorts;
  if (requested_num_cohorts == 0)
    num_cohorts = rng_source_count;
  else if (requested_num_cohorts > rng_source_count)
  {
    run_warning() << "Capping the number of cohorts to the count of driver-captured RNGs : " << rng_source_count
                  << ". This warning can be silenced by choosing 'cohorts' in the range of [1, cap] or leaving it unset."
                  << std::endl;
    num_cohorts = rng_source_count;
  }
  return num_cohorts;
}

void MCDriverNew::beginRunRecord(const std::string& attribute_name, const std::string& hdf_file_path, bool append)
{
  run_log() << "\n========================================================="
            << "\n  Start " << MCEngineType << "\n  File Root " << get_output_stem();
  run_log() << "\n=========================================================" << std::endl;

  if (hdf_file_path.size())
    hdf_file_root_ = hdf_file_path;
}

void MCDriverNew::closeOutBlock(int block, bool persist_walkers)
{
  summaryChannel.flush();
  logChannel.flush();

  walker_pool_.exportWalkerConfigurations(walker_store_ref_);
  assignWalkerOffsets(walker_store_ref_, mpiContext);
  run_log() << "  Carry over " << walker_store_ref_.getGlobalNumReplicas()
            << " walker configurations to the next WalkerMC driver." << std::endl;

  if (const bool checkpoint_enabled = mc_driver_input_.get_checkpoint_interval() >= 0; checkpoint_enabled)
  {
    ScopedWallTimer timer_scope_guard(stage_timers_.snapshot_timer);
    if (persist_walkers)
      walkerWriter->write_walkers(walker_store_ref_, get_output_stem(), block);
    RngManager::write(rng_handles_, get_output_stem(), mpiContext);
  }
}

void MCDriverNew::populateLocalWalkers(IndexInteger walker_target_count, WorkFloatType reserve)
{
  ScopedWallTimer timer_scope_guard(stage_timers_.walker_alloc_timer);
  if (walker_pool_.get_walker_handles().size() == 0)
    walker_pool_.populateWalkers(walker_target_count, walker_store_ref_, reserve);
  else if (!(walker_pool_.get_walker_handles().size() < walker_target_count)) {
    IndexInteger walkers_to_drop = walker_pool_.get_walker_handles().size() - walker_target_count;
    for (int i = 0; i < walkers_to_drop; ++i)
      walker_pool_.retireLastWalker();
  } else {
    throw std::runtime_error("Unexpected walker count resulting in dangerous spawning");
    IndexInteger extra_walker_count = walker_target_count - walker_pool_.get_walker_handles().size();
    for (int i = 0; i < extra_walker_count; ++i)
      walker_pool_.acquireWalkerSlot();
  }
}


std::ostream& operator<<(std::ostream& out_stream, const MCDriverNew& mc_driver_view)
{
  out_stream << "  time sample_step      = " << mc_driver_view.mc_driver_input_.get_time_step() << '\n';
  out_stream << "  block_count_target         = " << mc_driver_view.mc_driver_input_.get_block_limit() << '\n';
  out_stream << "  step_count          = " << mc_driver_view.block_step_count_ << '\n';
  out_stream << "  inner_steps       = " << mc_driver_view.mc_driver_input_.get_inner_steps() << '\n';
  out_stream << "  current        = " << mc_driver_view.step_index_ << '\n';
  out_stream << "  target draw_total = " << mc_driver_view.sample_goal_ << '\n';
  out_stream << "  walker_list/mpi    = " << mc_driver_view.walker_pool_.get_local_walker_count() << std::endl;
  run_log().flush();

  return out_stream;
}

void MCDriverNew::reportRankImbalance(const std::string& tag) const
{
  ScopedWallTimer timer_scope_guard(stage_timers_.skew_timer);
  StopWatch barrier_timer;
  mpiContext.syncRanks();
  std::vector<double> local_barrier_time(1, barrier_timer.elapsed());
  std::vector<double> rank_wait_times(mpiContext.size(), 0.0);
  mpiContext.collectToRoot(local_barrier_time, rank_wait_times, 0);
  if (!mpiContext.rank())
  {
    auto const count  = static_cast<double>(rank_wait_times.size());
    const auto longest_wait_iter = std::max_element(rank_wait_times.begin(), rank_wait_times.end());
    const auto shortest_wait_iter = std::min_element(rank_wait_times.begin(), rank_wait_times.end());
    run_log() << std::endl
              << tag << " MPI imbalance measured by an additional barrier (slow ranks wait less):" << std::endl
              << "    mean wait seconds = "
              << std::accumulate(rank_wait_times.begin(), rank_wait_times.end(), 0.0) / count << std::endl
              << "    min wait at rank " << std::distance(rank_wait_times.begin(), shortest_wait_iter)
              << ", seconds = " << *shortest_wait_iter << std::endl
              << "    max wait at rank " << std::distance(rank_wait_times.begin(), longest_wait_iter)
              << ", seconds = " << *longest_wait_iter << std::endl;
  }
}

MCDriverNew::WalkerAllocation MCDriverNew::computeWalkerAllocation(MpiContext& comm,
                                                                         const IndexInteger existing_configs,
                                                                         const IndexInteger requested_walker_total,
                                                                         const IndexInteger requested_walkers_per_process,
                                                                         const WorkFloatType spare_walker_capacity,
                                                                         const int num_cohorts)
{
  assert(num_cohorts > 0);

  const int process_total = comm.size();
  const int rank_index   = comm.rank();

  WalkerAllocation awc{0, {}, {}, spare_walker_capacity};
  awc.walkers_per_process.resize(process_total, 0);

  if (!(requested_walker_total != 0)) {
    if (requested_walkers_per_process != 0)
      awc.walkers_per_process[rank_index] = requested_walkers_per_process;
    else if (existing_configs)
      awc.walkers_per_process[rank_index] = existing_configs;
    else
      awc.walkers_per_process[rank_index] = num_cohorts;
    comm.reduce_across_ranks(awc.walkers_per_process);
    awc.total_walker_count = std::accumulate(awc.walkers_per_process.begin(), awc.walkers_per_process.end(), 0);
  } else {
    if (requested_walker_total < process_total)
    {
      std::ostringstream error;
      error << "Running on " << process_total << " MPI ranks.  The request of " << requested_walker_total
            << " global walkers cannot be satisfied! Need at least one walker per MPI rank.";
      throw UniformAbortError(error.str());
    }
    if (requested_walkers_per_process != 0 && requested_walker_total != requested_walkers_per_process * process_total)
    {
      std::ostringstream error;
      error << "Running on " << process_total << " MPI ranks, The request of " << requested_walker_total
            << " global walkers and " << requested_walkers_per_process << " walkers per rank cannot be satisfied!";
      throw UniformAbortError(error.str());
    }
    awc.total_walker_count   = requested_walker_total;
    awc.walkers_per_process = splitEvenly(requested_walker_total, process_total);
  }

  if (awc.total_walker_count % process_total)
    run_warning() << "Total walkers (" << awc.total_walker_count << ") is not divisible by number of ranks (" << process_total
                  << "). This will result in a loss of efficiency.\n";

  awc.walkers_per_cohort = splitEvenly(awc.walkers_per_process[rank_index], num_cohorts);

  if (awc.walkers_per_process[rank_index] % num_cohorts)
    run_warning() << "Walkers per rank (" << awc.walkers_per_process[rank_index] << ") not divisible by number of cohorts ("
                  << num_cohorts << "). This will result in a loss of efficiency.\n";

  if (awc.total_walker_count % process_total || awc.walkers_per_process[rank_index] % num_cohorts)
    run_warning() << "Using "
                  << int(std::max(awc.total_walker_count / (process_total * num_cohorts), 1)) * (process_total * num_cohorts)
                  << " total walkers will divide evenly over both ranks and cohorts.\n";


  return awc;
}

size_t MCDriverNew::derivePerBlockStepCount(IndexInteger total_walker_count,
                                            IndexInteger requested_sample_count,
                                            IndexInteger requested_step_count,
                                            IndexInteger block_count_target)
{
  assert(total_walker_count > 0 && "MCDriverNew::derivePerBlockStepCount total_walker_count must be positive!");

  if (block_count_target <= 0)
    throw UniformAbortError("MCDriverNew::derivePerBlockStepCount blocks must be positive!");

  if (requested_sample_count > 0 && requested_step_count > 0)
  {
    if (requested_sample_count <= total_walker_count * requested_step_count * block_count_target)
      return requested_step_count;
    else
      throw UniformAbortError("The requested number of samples is more than the total number of walkers "
                                    "multiplies the requested number of steps and blocks");
  }
  else if (requested_sample_count > 0)
  {
    IndexInteger min_samples_per_step = total_walker_count * block_count_target;
    return (requested_sample_count + min_samples_per_step - 1) / min_samples_per_step;
  }
  else if (requested_step_count > 0)
    return requested_step_count;
  else
    return 1;
}

void MCDriverNew::validateLogAndDerivs(Cohort& cohort, const std::string_view location, const bool serialized_cohort_mode)
{
  auto result_ok = true;
  const ParticleSetDispatcher particle_batcher(!serialized_cohort_mode);
  const TrialWFdispatcher trial_wf_dispatcher(!serialized_cohort_mode);

  const RefListWithHead<ParticleSystem> walker_electron_sets(cohort.get_walker_particle_sets()[0], cohort.get_walker_particle_sets());
  const RefListWithHead<TrialWF> walker_trial_wfs(cohort.get_walker_trial_wfs()[0], cohort.get_walker_trial_wfs());
  std::vector<TrialWF::LogPsiValue> log_det_vec(walker_trial_wfs.size());
  std::vector<ParticleSystem::ParticleDerivVec> Gs;
  std::vector<ParticleSystem::ParticleSecondDeriv> Ls;
  Gs.reserve(log_det_vec.size());
  Ls.reserve(log_det_vec.size());

  for (int iw = 0; iw < log_det_vec.size(); iw++)
  {
    log_det_vec[iw] = {walker_trial_wfs[iw].readLogAmplitude(), walker_trial_wfs[iw].readPhaseAngle()};
    Gs.push_back(walker_trial_wfs[iw].G);
    Ls.push_back(walker_trial_wfs[iw].L);
  }

  particle_batcher.auto_update(walker_electron_sets);
  trial_wf_dispatcher.auto_computeLogPsi(walker_trial_wfs, walker_electron_sets);

  WorkFloatType threshold;
  if constexpr (std::is_same<WorkFloatType, FullReal>::value)
    threshold = 100 * std::numeric_limits<float>::epsilon();
  else
    threshold = 500 * std::numeric_limits<float>::epsilon();

  std::ostringstream msg;
  for (int iw = 0; iw < log_det_vec.size(); iw++)
  {
    auto& reference_gradients = walker_trial_wfs[iw].G;
    auto& reference_laplacians = walker_trial_wfs[iw].L;
    TrialWF::LogPsiValue reference_log{walker_trial_wfs[iw].readLogAmplitude(), walker_trial_wfs[iw].readPhaseAngle()};
    if (std::abs(std::exp(log_det_vec[iw]) - std::exp(reference_log)) > std::abs(std::exp(reference_log)) * threshold)
    {
      result_ok = false;
      msg << "Logpsi walker[" << iw << "] " << log_det_vec[iw] << " ref " << reference_log << std::endl;
    }

    for (int iel = 0; iel < reference_gradients.size(); iel++)
    {
      auto gradient_delta = reference_gradients[iel] - Gs[iw][iel];
      if (std::sqrt(std::abs(dot(gradient_delta, gradient_delta))) > std::sqrt(std::abs(dot(reference_gradients[iel], reference_gradients[iel]))) * threshold)
      {
        result_ok = false;
        msg << "walker[" << iw << "] GradientVec[" << iel << "] ref = " << reference_gradients[iel] << " wrong = " << Gs[iw][iel]
            << " NodeSpacing " << gradient_delta << std::endl;
      }

      auto laplacian_delta = reference_laplacians[iel] - Ls[iw][iel];
      if (std::abs(laplacian_delta) > std::abs(reference_laplacians[iel]) * threshold)
      {
        if (std::is_same<WorkFloatType, FullReal>::value)
          result_ok = false;
        msg << "walker[" << iw << "] lap[" << iel << "] ref = " << reference_laplacians[iel] << " wrong = " << Ls[iw][iel] << " NodeSpacing "
            << laplacian_delta << std::endl;
      }
    }
  }

  std::cerr << msg.str();
  if (!result_ok)
    throw std::runtime_error(std::string("validateLogAndDerivs failed at ") + std::string(location) + std::string("\n"));
}

void MCDriverNew::close_block_stats()
{
  ScopedWallTimer timer_scope_guard(stage_timers_.block_close_timer);
  RefList<ScalarTallyBase> primary_scalar_estimators;

  FullReal block_weight_sum = 0.0;
  unsigned long block_accepted_moves = 0;
  unsigned long block_rejected_moves = 0;

  std::vector<RefList<MeasureBase>> cohort_operator_estimators;
  std::vector<RefList<ScalarTallyBase>> cohort_scalar_estimators;

  for (const OwnedPtr<Cohort>& cohort : cohorts_)
  {
    cohort->closeBlockAccumulation();
    primary_scalar_estimators.push_back(cohort->get_estimator_manager_cohort().get_principal_estimator());
    cohort_scalar_estimators.emplace_back(cohort->get_estimator_manager_cohort().get_single_estimators());
    block_weight_sum += cohort->get_estimator_manager_cohort().get_block_total_weight();
    block_accepted_moves += cohort->get_accepted_count();
    block_rejected_moves += cohort->get_rejected_count();

    cohort_operator_estimators.emplace_back(cohort->get_estimator_manager_cohort().get_general_estimators());
  }

  measurement_manager_->collectPrincipalEstimators(primary_scalar_estimators);
  measurement_manager_->collectSingleEstimators(cohort_scalar_estimators);
  measurement_manager_->collectGeneralEstimators(cohort_operator_estimators);


  measurement_manager_->closeBlockAccumulation(block_accepted_moves, block_rejected_moves, block_weight_sum);
}

void MCDriverNew::assignWalkerOffsets(ReplicaConfigurations& walker_config_set, MpiContext& comm)
{
  std::vector<int> nw(comm.size(), 0);
  std::vector<int> walker_prefix_sum(comm.size() + 1, 0);
  nw[comm.rank()] = walker_config_set.getLiveWalkerCount();
  comm.reduce_across_ranks(nw);
  for (int ip = 0; ip < comm.size(); ip++)
    walker_prefix_sum[ip + 1] = walker_prefix_sum[ip] + nw[ip];

  walker_config_set.assignWalkerOffsets(walker_prefix_sum);
}

}
