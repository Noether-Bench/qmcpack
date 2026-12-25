

#include "ParamObjective.h"
#include "CoreContainers/CoreVectorOperators.h"
#include "SpatialSets/Walkers/WalkerPopulation.h"
#include "CoreData/AttributeCollection.h"
#include "CoreData/XmlParamTable.h"
#include "CoreData/XmlTextAccess.h"
#include "Transport/CollectiveOps.h"
#include "Transport/UniformAbortError.h"
#include "CoreData/XmlDocWrapper.h"
#include <array>

#include "SpatialSets/Walkers/WalkerSnapshot.h"
#include "SpatialSets/Walkers/SampleStore.h"
#include "MCDrivers/WaveFnTuning/ParamObjectiveCohortData.h"
#include "Threading/ParallelRunner.hpp"
#include "MiscTools/SplitEvenly.h"
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace simlib
{
using CohortDataList = OwnedPtrList<ParamObjectiveCohortData>;

ParamObjective::ParamObjective(ParticleSystem& w,
                                               TrialWF& psi,
                                               MCHamiltonian& h,
                                               SampleStore& draw_total,
                                               const std::vector<int>& walkers_per_cohort,
                                               MpiContext& comm)
    : MpiContextHolder(comm),
      h5DumpEnabled(false),
      CI_CoeffsSaved(false),
      W(w),
      Psi(psi),
      H(h),
      ErrPower(2),
      ReplicaCount(0),
      energy_term_wt(0.9),
      variance_cost_weight(0.1),
      abs_cost_weight(0.0),
      w_w(0.0),
      WeightCap(1e6),
      weight_mix(0.0),
      sampler_scale(2.0),
      wantGradients(true),
      excitedStateStr("no"),
      isExcitedState(false),
      level_shift(0.0),
      log_stream(nullptr),
      m_wfRoot(nullptr),
      m_out_doc(nullptr),
      draw_count_(draw_total),
      walkers_per_cohort_(walkers_per_cohort),
      config_validate_timer_(allocGlobalTimer("ParamObjective::evaluateSampleStatistics", timer_level_mid)),
      reweight_timer_(allocGlobalTimer("ParamObjective::reweightSamples", timer_level_mid)),
      overlap_build_timer_(allocGlobalTimer("ParamObjective::fillOverlapEnergyMatrices", timer_level_mid)),
      overwrite_vp_out(true)

{
  if (std::any_of(walkers_per_cohort_.begin(), walkers_per_cohort_.end(), [](int count) { return count < 0; }))
    throw std::runtime_error("ParamObjective cohort capacities must not be negative.");

  walkers_per_cohort_.erase(std::remove(walkers_per_cohort_.begin(), walkers_per_cohort_.end(), 0),
                           walkers_per_cohort_.end());
  if (walkers_per_cohort_.empty())
    throw std::runtime_error("ParamObjective requires at least one active cohort.");

  MinWalkerFrac = 0.3;
  SlotSums.resize(SUM_SLOT_COUNT, 0.0);

  run_log() << " Using ParamObjective::ParamObjective" << std::endl;
}

ParamObjective::~ParamObjective()
{
  release_pointers(paramLogDeriv.begin(), paramLogDeriv.end());
  release_pointers(logPsiLaplacians.begin(), logPsiLaplacians.end());
  if (m_out_doc != nullptr)
    xmlFreeDoc(m_out_doc);
}

void ParamObjective::EvalCostGrad(std::vector<ResultReal>& ParamGradient,
                                      const std::vector<ResultReal>& PM,
                                      ResultReal FiniteDiffStep)
{
  const auto num_tunable_params = tunable_params.size();
  for (int j = 0; j < num_tunable_params; j++)
    tunable_params[j] = PM[j];
  if (FiniteDiffStep > 0)
  {
    MCTraits::WorkFloatType dh = 1.0 / (2.0 * FiniteDiffStep);
    for (int i = 0; i < num_tunable_params; i++)
    {
      tunable_params[i] = PM[i] + FiniteDiffStep;
      reweightSamples(false);
      auto CostAtPlusStep = evaluateTotalCost();
      tunable_params[i] = PM[i] - FiniteDiffStep;
      reweightSamples(false);
      auto CostAtMinusStep = evaluateTotalCost();
      ParamGradient[i] = (CostAtPlusStep - CostAtMinusStep) * dh;
      tunable_params[i]  = PM[i];
    }
  }
  else
  {
    ReweightSum effective_sample_fraction = reweightSamples(true);
    mean_energy_weighted = SlotSums[SUM_ENERGY_WEIGHTED] / SlotSums[SUM_WEIGHT];
    variance_weighted = SlotSums[SUM_ENERGY_SQ_WEIGHTED] / SlotSums[SUM_WEIGHT] - mean_energy_weighted * mean_energy_weighted;
    std::vector<ResultReal> EnergyDerivTotals(num_tunable_params, 0.0);
    std::vector<ResultReal> EnergyDerivTotals_w(num_tunable_params, 0.0);
    std::vector<ResultReal> EnergySqDerivTotals_w(num_tunable_params, 0.0);
    std::vector<ResultReal> URV(num_tunable_params, 0.0);
    std::vector<ResultReal> ham_deriv_mean(num_tunable_params, 0.0);
    ResultReal inv_weight_total   = 1.0 / SlotSums[SUM_WEIGHT];
    ResultReal abs_power_mean = 0;
    {
      for (int iw = 0; iw < rank_sample_count_; iw++)
      {
        const ResultReal* restrict sample_record = RecordTableLocal_[iw];
        ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
        ResultReal local_energy_current              = sample_record[ENERGY_CURRENT];
        abs_power_mean += walker_weight * std::pow(std::abs(local_energy_current - EnergyTargetEff), ErrPower);
        const ResultReal* SavedHamDeriv = HDerivTable_[iw];
        for (int pm = 0; pm < num_tunable_params; pm++)
          ham_deriv_mean[pm] += SavedHamDeriv[pm];
      }
    }
    mpiContext.reduce_across_ranks(ham_deriv_mean);
    mpiContext.reduce_across_ranks(abs_power_mean);
    for (int pm = 0; pm < num_tunable_params; pm++)
      ham_deriv_mean[pm] *= 1.0 / static_cast<ResultReal>(ReplicaCount);
    {
      for (int iw = 0; iw < rank_sample_count_; iw++)
      {
        const ResultReal* restrict sample_record = RecordTableLocal_[iw];
        ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
        ResultReal local_energy_current              = sample_record[ENERGY_CURRENT];
        ResultReal energy_deviation               = (local_energy_current - mean_energy_weighted);
        auto ltz(true);
        if (local_energy_current - EnergyTargetEff < 0)
          ltz = false;
        ResultReal absPowerTerm           = std::pow(std::abs(local_energy_current - EnergyTargetEff), ErrPower);
        ResultReal absPowerSlope          = ErrPower * std::pow(std::abs(local_energy_current - EnergyTargetEff), ErrPower - 1);
        const Result_t* SavedLogDeriv   = DerivTable_[iw];
        const ResultReal* SavedHamDeriv = HDerivTable_[iw];
        for (int pm = 0; pm < num_tunable_params; pm++)
        {
          EnergyDerivTotals_w[pm] += walker_weight * (SavedHamDeriv[pm] + 2.0 * std::real(SavedLogDeriv[pm]) * energy_deviation);
          URV[pm] += 2.0 * (local_energy_current * SavedHamDeriv[pm] - meanEnergyRaw * ham_deriv_mean[pm]);
          if (ltz)
            EnergyDerivTotals[pm] += walker_weight * (2.0 * std::real(SavedLogDeriv[pm]) * (absPowerTerm - abs_power_mean) + absPowerSlope * SavedHamDeriv[pm]);
          else
            EnergyDerivTotals[pm] += walker_weight * (2.0 * std::real(SavedLogDeriv[pm]) * (absPowerTerm - abs_power_mean) - absPowerSlope * SavedHamDeriv[pm]);
        }
      }
    }
    mpiContext.reduce_across_ranks(EnergyDerivTotals);
    mpiContext.reduce_across_ranks(EnergyDerivTotals_w);
    mpiContext.reduce_across_ranks(URV);
    ResultReal inv_sample_count = 1.0 / static_cast<ResultReal>(ReplicaCount);
    {
      for (int iw = 0; iw < rank_sample_count_; iw++)
      {
        const ResultReal* restrict sample_record = RecordTableLocal_[iw];
        ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
        ResultReal local_energy_current              = sample_record[ENERGY_CURRENT];
        ResultReal energy_deviation               = (local_energy_current - mean_energy_weighted);
        ResultReal energy_deviation_sq               = energy_deviation * energy_deviation;
        const Result_t* SavedLogDeriv          = DerivTable_[iw];
        const ResultReal* SavedHamDeriv        = HDerivTable_[iw];
        for (int pm = 0; pm < num_tunable_params; pm++)
        {
          EnergySqDerivTotals_w[pm] +=
              walker_weight * 2.0 * (std::real(SavedLogDeriv[pm]) * (energy_deviation_sq - variance_weighted) + energy_deviation * (SavedHamDeriv[pm] - EnergyDerivTotals_w[pm]));
        }
      }
    }
    mpiContext.reduce_across_ranks(EnergySqDerivTotals_w);
    for (int pm = 0; pm < num_tunable_params; pm++)
      URV[pm] *= inv_sample_count;
    for (int j = 0; j < num_tunable_params; j++)
    {
      ParamGradient[j] = 0.0;
      if (std::abs(variance_cost_weight) > 1.0e-10)
        ParamGradient[j] += variance_cost_weight * EnergySqDerivTotals_w[j];
      if (std::abs(energy_term_wt) > 1.0e-10)
        ParamGradient[j] += energy_term_wt * EnergyDerivTotals_w[j];
      if (std::abs(w_w) > 1.0e-10)
        ParamGradient[j] += w_w * URV[j];
      if (std::abs(abs_cost_weight) > 1.0e-10)
        ParamGradient[j] += abs_cost_weight * EnergyDerivTotals[j];
    }
  }
}

void ParamObjective::loadSampleConfigs(const std::string& fileRootName)
{
  auto wf_dependent_operators = H.gatherTrialWFDependentOps();
  run_log() << " Found " << wf_dependent_operators.size() << " wavefunction dependent terms in the Hamiltonian";
  if (wf_dependent_operators.size())
    for (const HamiltonianTerm& axis_coord : wf_dependent_operators)
      run_log() << " '" << axis_coord.displayName() << "'";
  run_log() << "." << std::endl;

  rank_sample_count_ = draw_count_.getSampleCount();

  if (paramLogDeriv.size() != rank_sample_count_)
  {
    release_pointers(paramLogDeriv.begin(), paramLogDeriv.end());
    release_pointers(logPsiLaplacians.begin(), logPsiLaplacians.end());
    int particle_tally = W.particleCount();
    paramLogDeriv.resize(rank_sample_count_);
    logPsiLaplacians.resize(rank_sample_count_);
    for (int i = 0; i < rank_sample_count_; ++i)
      paramLogDeriv[i] = new ParticleDerivVec(particle_tally);
    for (int i = 0; i < rank_sample_count_; ++i)
      logPsiLaplacians[i] = new ParticleSecondDeriv(particle_tally);
  }
}

void split_into_batches(int available_samples, int items_per_batch, int& batch_total, int& last_batch_items)
{
  if (items_per_batch == 0)
    batch_total = 0;
  else
    batch_total = available_samples / items_per_batch;

  last_batch_items = items_per_batch;
  if (items_per_batch != 0 && available_samples % items_per_batch != 0)
  {
    batch_total += 1;
    last_batch_items = available_samples % items_per_batch;
  }
}

void ParamObjective::evaluateSampleStatistics(BackendHandle& handle)
{
  ScopedWallTimer scoped_timer(config_validate_timer_);

  WorkFloatType energy_total_sum = 0.0;
  WorkFloatType energy_sq_total_sum = 0.0;

  assert(rank_sample_count_ == draw_count_.getSampleCount());

  const auto num_tunable_params = tunable_params.size();
  if (RecordTableLocal_.first_dim_size() == 0)
  {
    RecordTableLocal_.resize(rank_sample_count_, SUM_SLOT_COUNT);
    if (wantGradients)
    {
      DerivTable_.resize(rank_sample_count_, num_tunable_params);
      HDerivTable_.resize(rank_sample_count_, num_tunable_params);
    }
  }
  else if (RecordTableLocal_.first_dim_size() != rank_sample_count_)
  {
    RecordTableLocal_.resize(rank_sample_count_, SUM_SLOT_COUNT);
    if (wantGradients)
    {
      DerivTable_.resize(rank_sample_count_, num_tunable_params);
      HDerivTable_.resize(rank_sample_count_, num_tunable_params);
    }
  }
  (*MoverRandomGens[0]) = (*RngBackup[0]);
  H.attachRandomSource(MoverRandomGens[0]);

  outputControl.pause();
  const size_t opt_num_cohorts = walkers_per_cohort_.size();
  CohortDataList cohort_evals(opt_num_cohorts);
  for (int i = 0; i < opt_num_cohorts; i++)
    cohort_evals[i] = std::make_unique<ParamObjectiveCohortData>(walkers_per_cohort_[i], W, Psi, H, *MoverRandomGens[0]);
  outputControl.unmute();

  std::vector<int> samples_per_cohort_offsets(opt_num_cohorts + 1);
  SplitEvenly(rank_sample_count_, opt_num_cohorts, samples_per_cohort_offsets);

  handle.setUpSampling(num_tunable_params, rank_sample_count_);
  auto evaluateCohortSamples = [](int cohort_id, CohortDataList& opt_cohorts,
                          const std::vector<int>& samples_per_cohort_offsets, const std::vector<int>& walkers_per_cohort,
                          std::vector<ParticleDerivVec*>& wfGradient, std::vector<ParticleSecondDeriv*>& laplacianPtrs,
                          Table2D<ResultReal>& LocalSampleRecords, Table2D<Result_t>& LogDerivRecords,
                          Table2D<ResultReal>& HamDerivRecords, const SampleStore& draw_total, TunableParamSet& tunableParams,
                          bool wantGradients, BackendHandle& handle) {
    ParamObjectiveCohortData& cohort_data = *opt_cohorts[cohort_id];

    const int local_sample_count = samples_per_cohort_offsets[cohort_id + 1] - samples_per_cohort_offsets[cohort_id];
    int batch_total;
    int last_batch_items;

    split_into_batches(local_sample_count, walkers_per_cohort[cohort_id], batch_total, last_batch_items);

    for (int inb = 0; inb < batch_total; inb++)
    {
      const int current_batch_items = inb == batch_total - 1 ? last_batch_items : walkers_per_cohort[cohort_id];

      const int first_sample_index = inb * walkers_per_cohort[cohort_id] + samples_per_cohort_offsets[cohort_id];

      auto wf_list_no_head = cohort_data.get_wfn_list(current_batch_items);
      auto particle_list_no_head  = cohort_data.get_particle_list(current_batch_items);
      auto ham_list_no_head  = cohort_data.get_ham_list(current_batch_items);
      const RefListWithHead<ParticleSystem> particle_sets(particle_list_no_head[0], particle_list_no_head);
      const RefListWithHead<TrialWF> wavefunction_batch(wf_list_no_head[0], wf_list_no_head);
      const RefListWithHead<MCHamiltonian> hamiltonian_team_refs(ham_list_no_head[0], ham_list_no_head);

      WorkspaceTeamLock<ParticleSystem> batch_pset_lock(cohort_data.sharedResourceSet().particle_shared, particle_sets);
      WorkspaceTeamLock<TrialWF> trial_wf_resource_guard(cohort_data.sharedResourceSet().trial_wf_shared, wavefunction_batch);
      WorkspaceTeamLock<MCHamiltonian> hamiltonian_resource_guard(cohort_data.sharedResourceSet().hamiltonian_shared, hamiltonian_team_refs);

      auto ref_grad_list  = ptrsAsRefListSubset(wfGradient, first_sample_index, current_batch_items);
      auto ref_laplacian_list = ptrsAsRefListSubset(laplacianPtrs, first_sample_index, current_batch_items);

      for (int ib = 0; ib < current_batch_items; ib++)
      {
        draw_total.readSampleInto(particle_sets[ib], first_sample_index + ib);

        *cohort_data.get_random_gen_ptrs()[ib] = cohort_data.get_saved_random_gen();
        hamiltonian_team_refs[ib].attachRandomSource(cohort_data.get_random_gen_ptrs()[ib].get());
      }

      ParticleSystem::batch_refresh(particle_sets);

      cohort_data.reset_log_psi();

      TrialWF::batch_computeLogChangeSetup(wavefunction_batch, particle_sets, cohort_data.get_log_psi_baseline(),
                                                  cohort_data.get_log_psi_optimized(), ref_grad_list, ref_laplacian_list);

      std::vector<MCHamiltonian::FullReal> sample_energies;
      if (wantGradients)
      {
        const size_t record_width = tunableParams.size();
        ParamTable<Result_t> log_deriv_array(current_batch_items, record_width);
        ParamTable<Result_t> ham_deriv_ratio_array(current_batch_items, record_width);

        sample_energies = MCHamiltonian::batch_evalEnergyAndParamDerivs(hamiltonian_team_refs, wavefunction_batch, particle_sets, tunableParams, log_deriv_array,
                                                                     ham_deriv_ratio_array);

        handle.addSample(sample_energies, log_deriv_array, ham_deriv_ratio_array, first_sample_index);

        for (int ib = 0; ib < current_batch_items; ib++)
        {
          const int is = first_sample_index + ib;
          for (int j = 0; j < record_width; j++)
          {
            LogDerivRecords[is][j] = log_deriv_array[ib][j];
            HamDerivRecords[is][j] = std::real(ham_deriv_ratio_array[ib][j]);
          }
          LocalSampleRecords[is][LOGPSI_BASELINE] = cohort_data.get_log_psi_baseline()[ib];
          LocalSampleRecords[is][LOGPSI_OPTIMIZED]  = cohort_data.get_log_psi_optimized()[ib];
        }
      }
      else
      {
        sample_energies = MCHamiltonian::batch_evaluate(hamiltonian_team_refs, wavefunction_batch, particle_sets);
      }
      for (int ib = 0; ib < current_batch_items; ib++)
      {
        const int is = first_sample_index + ib;
        auto sample_energy    = sample_energies[ib];
        cohort_data.get_energy_sum() += sample_energy;
        cohort_data.get_energy_sq_sum() += sample_energy * sample_energy;

        LocalSampleRecords[is][ENERGY_CURRENT]   = sample_energy;
        LocalSampleRecords[is][ENERGY_FULL]   = sample_energy;
        LocalSampleRecords[is][SAMPLE_WEIGHT]     = 1.0;
        LocalSampleRecords[is][ENERGY_BASELINE] = sample_energy;

        const auto trial_wf_dependent_operators = hamiltonian_team_refs[ib].gatherTrialWFDependentOps();
        for (const HamiltonianTerm& axis_coord : trial_wf_dependent_operators)
          LocalSampleRecords[is][ENERGY_BASELINE] -= axis_coord.valueAt();
      }
    }
  };

  ParallelRunner<> cohort_tasks;
  cohort_tasks(opt_num_cohorts, evaluateCohortSamples, cohort_evals, samples_per_cohort_offsets, walkers_per_cohort_, paramLogDeriv, logPsiLaplacians,
              RecordTableLocal_, DerivTable_, HDerivTable_, draw_count_, tunable_params, wantGradients, handle);
  for (int i = 0; i < cohort_evals.size(); i++)
  {
    energy_total_sum += cohort_evals[i]->get_energy_sum();
    energy_sq_total_sum += cohort_evals[i]->get_energy_sq_sum();
  }

  std::vector<ResultReal> scratch_buf(3);
  scratch_buf[0] = energy_total_sum;
  scratch_buf[1] = static_cast<ResultReal>(rank_sample_count_);
  scratch_buf[2] = energy_sq_total_sum;
  mpiContext.reduce_across_ranks(scratch_buf);
  EnergyTarget    = static_cast<ResultReal>(scratch_buf[0] / scratch_buf[1]);
  ReplicaCount = static_cast<int>(scratch_buf[1]);
  run_log() << "  VMC Eavg = " << EnergyTarget << std::endl;
  run_log() << "  VMC Evar = " << scratch_buf[2] / scratch_buf[1] - EnergyTarget * EnergyTarget << std::endl;
  run_log() << "  Total weight_values = " << scratch_buf[1] << std::endl;

  handle.endSampling();

  run_log().flush();
  assignEnergyTarget(EnergyTarget);

  SlotSums[SUM_WEIGHT]       = scratch_buf[1];
  SlotSums[SUM_WEIGHT_SQ]     = scratch_buf[1];
  SlotSums[SUM_ENERGY_WEIGHTED]     = scratch_buf[0];
  SlotSums[SUM_ENERGY_SQ_WEIGHTED]   = scratch_buf[2];
  SlotSums[SUM_ENERGY_RAW]    = scratch_buf[0];
  SlotSums[SUM_ENERGY_SQ_RAW]  = scratch_buf[2];
  SlotSums[SUM_ABS_ENERGY_RAW] = 0.0;
}

void ParamObjective::evaluateSampleStatisticsSR(BackendHandle& handle)
{
  ScopedWallTimer scoped_timer(config_validate_timer_);

  WorkFloatType energy_total_sum = 0.0;
  WorkFloatType energy_sq_total_sum = 0.0;

  assert(rank_sample_count_ == draw_count_.getSampleCount());

  const auto num_tunable_params = tunable_params.size();
  if (RecordTableLocal_.first_dim_size() == 0)
  {
    RecordTableLocal_.resize(rank_sample_count_, SUM_SLOT_COUNT);
    if (wantGradients)
      DerivTable_.resize(rank_sample_count_, num_tunable_params);
  }
  else if (RecordTableLocal_.first_dim_size() != rank_sample_count_)
  {
    RecordTableLocal_.resize(rank_sample_count_, SUM_SLOT_COUNT);
    if (wantGradients)
      DerivTable_.resize(rank_sample_count_, num_tunable_params);
  }
  (*MoverRandomGens[0]) = (*RngBackup[0]);
  H.attachRandomSource(MoverRandomGens[0]);

  outputControl.pause();
  const size_t opt_num_cohorts = walkers_per_cohort_.size();
  CohortDataList cohort_evals(opt_num_cohorts);
  for (int i = 0; i < opt_num_cohorts; i++)
    cohort_evals[i] = std::make_unique<ParamObjectiveCohortData>(walkers_per_cohort_[i], W, Psi, H, *MoverRandomGens[0]);
  outputControl.unmute();

  std::vector<int> samples_per_cohort_offsets(opt_num_cohorts + 1);
  SplitEvenly(rank_sample_count_, opt_num_cohorts, samples_per_cohort_offsets);

  handle.setUpSampling(num_tunable_params, rank_sample_count_);
  auto evaluateCohortSamples = [](int cohort_id, CohortDataList& opt_cohorts,
                          const std::vector<int>& samples_per_cohort_offsets, const std::vector<int>& walkers_per_cohort,
                          std::vector<ParticleDerivVec*>& wfGradient, std::vector<ParticleSecondDeriv*>& laplacianPtrs,
                          Table2D<ResultReal>& LocalSampleRecords, Table2D<Result_t>& LogDerivRecords, const SampleStore& draw_total,
                          TunableParamSet& tunableParams, bool wantGradients, BackendHandle& handle) {
    ParamObjectiveCohortData& cohort_data = *opt_cohorts[cohort_id];

    const int local_sample_count = samples_per_cohort_offsets[cohort_id + 1] - samples_per_cohort_offsets[cohort_id];
    int batch_total;
    int last_batch_items;

    split_into_batches(local_sample_count, walkers_per_cohort[cohort_id], batch_total, last_batch_items);

    for (int inb = 0; inb < batch_total; inb++)
    {
      const int current_batch_items = inb == batch_total - 1 ? last_batch_items : walkers_per_cohort[cohort_id];

      const int first_sample_index = inb * walkers_per_cohort[cohort_id] + samples_per_cohort_offsets[cohort_id];

      auto wf_list_no_head = cohort_data.get_wfn_list(current_batch_items);
      auto particle_list_no_head  = cohort_data.get_particle_list(current_batch_items);
      auto ham_list_no_head  = cohort_data.get_ham_list(current_batch_items);
      const RefListWithHead<ParticleSystem> particle_sets(particle_list_no_head[0], particle_list_no_head);
      const RefListWithHead<TrialWF> wavefunction_batch(wf_list_no_head[0], wf_list_no_head);
      const RefListWithHead<MCHamiltonian> hamiltonian_team_refs(ham_list_no_head[0], ham_list_no_head);

      WorkspaceTeamLock<ParticleSystem> batch_pset_lock(cohort_data.sharedResourceSet().particle_shared, particle_sets);
      WorkspaceTeamLock<TrialWF> trial_wf_resource_guard(cohort_data.sharedResourceSet().trial_wf_shared, wavefunction_batch);
      WorkspaceTeamLock<MCHamiltonian> hamiltonian_resource_guard(cohort_data.sharedResourceSet().hamiltonian_shared, hamiltonian_team_refs);

      auto ref_grad_list  = ptrsAsRefListSubset(wfGradient, first_sample_index, current_batch_items);
      auto ref_laplacian_list = ptrsAsRefListSubset(laplacianPtrs, first_sample_index, current_batch_items);

      for (int ib = 0; ib < current_batch_items; ib++)
      {
        draw_total.readSampleInto(particle_sets[ib], first_sample_index + ib);

        *cohort_data.get_random_gen_ptrs()[ib] = cohort_data.get_saved_random_gen();
        hamiltonian_team_refs[ib].attachRandomSource(cohort_data.get_random_gen_ptrs()[ib].get());
      }

      ParticleSystem::batch_refresh(particle_sets);

      cohort_data.reset_log_psi();

      TrialWF::batch_computeLogChangeSetup(wavefunction_batch, particle_sets, cohort_data.get_log_psi_baseline(),
                                                  cohort_data.get_log_psi_optimized(), ref_grad_list, ref_laplacian_list);

      std::vector<MCHamiltonian::FullReal> sample_energies;
      if (wantGradients)
      {
        const size_t record_width = tunableParams.size();
        ParamTable<Result_t> log_deriv_array(current_batch_items, record_width);
        ParamTable<Result_t> ham_deriv_ratio_array(current_batch_items, record_width);

        sample_energies = MCHamiltonian::batch_evaluate(hamiltonian_team_refs, wavefunction_batch, particle_sets);
        TrialWF::batch_computeWavefunctionDerivatives(wavefunction_batch, particle_sets, tunableParams, log_deriv_array);

        handle.addSample(sample_energies, log_deriv_array, ham_deriv_ratio_array, first_sample_index);

        for (int ib = 0; ib < current_batch_items; ib++)
        {
          const int is = first_sample_index + ib;
          for (int j = 0; j < record_width; j++)
            LogDerivRecords[is][j] = log_deriv_array[ib][j];
          LocalSampleRecords[is][LOGPSI_BASELINE] = cohort_data.get_log_psi_baseline()[ib];
          LocalSampleRecords[is][LOGPSI_OPTIMIZED]  = cohort_data.get_log_psi_optimized()[ib];
        }
      }
      else
      {
        sample_energies = MCHamiltonian::batch_evaluate(hamiltonian_team_refs, wavefunction_batch, particle_sets);
      }
      for (int ib = 0; ib < current_batch_items; ib++)
      {
        const int is = first_sample_index + ib;
        auto sample_energy    = sample_energies[ib];
        cohort_data.get_energy_sum() += sample_energy;
        cohort_data.get_energy_sq_sum() += sample_energy * sample_energy;

        LocalSampleRecords[is][ENERGY_CURRENT]   = sample_energy;
        LocalSampleRecords[is][ENERGY_FULL]   = sample_energy;
        LocalSampleRecords[is][SAMPLE_WEIGHT]     = 1.0;
        LocalSampleRecords[is][ENERGY_BASELINE] = sample_energy;

        const auto trial_wf_dependent_operators = hamiltonian_team_refs[ib].gatherTrialWFDependentOps();
        for (const HamiltonianTerm& axis_coord : trial_wf_dependent_operators)
          LocalSampleRecords[is][ENERGY_BASELINE] -= axis_coord.valueAt();
      }
    }
  };

  ParallelRunner<> cohort_tasks;
  cohort_tasks(opt_num_cohorts, evaluateCohortSamples, cohort_evals, samples_per_cohort_offsets, walkers_per_cohort_, paramLogDeriv, logPsiLaplacians,
              RecordTableLocal_, DerivTable_, draw_count_, tunable_params, wantGradients, handle);
  for (int i = 0; i < cohort_evals.size(); i++)
  {
    energy_total_sum += cohort_evals[i]->get_energy_sum();
    energy_sq_total_sum += cohort_evals[i]->get_energy_sq_sum();
  }

  std::vector<ResultReal> scratch_buf(3);
  scratch_buf[0] = energy_total_sum;
  scratch_buf[1] = static_cast<ResultReal>(rank_sample_count_);
  scratch_buf[2] = energy_sq_total_sum;
  mpiContext.reduce_across_ranks(scratch_buf);
  EnergyTarget    = static_cast<ResultReal>(scratch_buf[0] / scratch_buf[1]);
  ReplicaCount = static_cast<int>(scratch_buf[1]);
  run_log() << "  VMC Eavg = " << EnergyTarget << std::endl;
  run_log() << "  VMC Evar = " << scratch_buf[2] / scratch_buf[1] - EnergyTarget * EnergyTarget << std::endl;
  run_log() << "  Total weight_values = " << scratch_buf[1] << std::endl;

  handle.endSampling();

  run_log().flush();
  assignEnergyTarget(EnergyTarget);

  SlotSums[SUM_WEIGHT]       = scratch_buf[1];
  SlotSums[SUM_WEIGHT_SQ]     = scratch_buf[1];
  SlotSums[SUM_ENERGY_WEIGHTED]     = scratch_buf[0];
  SlotSums[SUM_ENERGY_SQ_WEIGHTED]   = scratch_buf[2];
  SlotSums[SUM_ENERGY_RAW]    = scratch_buf[0];
  SlotSums[SUM_ENERGY_SQ_RAW]  = scratch_buf[2];
  SlotSums[SUM_ABS_ENERGY_RAW] = 0.0;
}

void ParamObjective::syncPsiParams(bool finishing_reset) { resetTunableObjects(Psi, tunable_params); }

ParamObjective::ReweightSum ParamObjective::reweightSamples(bool wantGradient)
{
  ScopedWallTimer scoped_timer(reweight_timer_);

  syncPsiParams();

  {
    (*MoverRandomGens[0]) = (*RngBackup[0]);
    H.attachRandomSource(MoverRandomGens[0]);
  }

  assert(rank_sample_count_ == draw_count_.getSampleCount());

  const size_t opt_num_cohorts = walkers_per_cohort_.size();
  std::vector<int> samples_per_cohort_offsets(opt_num_cohorts + 1);
  SplitEvenly(rank_sample_count_, opt_num_cohorts, samples_per_cohort_offsets);

  outputControl.pause();
  CohortDataList cohort_evals(opt_num_cohorts);
  for (int i = 0; i < opt_num_cohorts; i++)
    cohort_evals[i] = std::make_unique<ParamObjectiveCohortData>(walkers_per_cohort_[i], W, Psi, H, *MoverRandomGens[0]);
  outputControl.unmute();

  auto evaluateCohortReweighted =
      [](int cohort_id, CohortDataList& opt_cohorts, const std::vector<int>& samples_per_cohort_offsets,
         const std::vector<int>& walkers_per_cohort, std::vector<ParticleDerivVec*>& wfGradient,
         std::vector<ParticleSecondDeriv*>& laplacianPtrs, Table2D<ResultReal>& LocalSampleRecords, Table2D<Result_t>& LogDerivRecords,
         Table2D<ResultReal>& HamDerivRecords, const SampleStore& draw_total, const TunableParamSet& tunableParams,
         bool recompute_from_scratch, ResultReal sampler_scale, bool wantGradient) {
        ParamObjectiveCohortData& cohort_data = *opt_cohorts[cohort_id];

        const int local_sample_count = samples_per_cohort_offsets[cohort_id + 1] - samples_per_cohort_offsets[cohort_id];

        const int cohort_walkers      = walkers_per_cohort[cohort_id];
        const int cohort_sample_start = samples_per_cohort_offsets[cohort_id];

        int batch_total;
        int last_batch_items;
        split_into_batches(local_sample_count, cohort_walkers, batch_total, last_batch_items);

        for (int inb = 0; inb < batch_total; inb++)
        {
          const int current_batch_items = inb == batch_total - 1 ? last_batch_items : cohort_walkers;

          const int first_sample_index = inb * cohort_walkers + cohort_sample_start;

          auto particle_list_no_head  = cohort_data.get_particle_list(current_batch_items);
          auto wf_list_no_head = cohort_data.get_wfn_list(current_batch_items);
          auto ref_ham_list_no_head = cohort_data.get_hkin_list(current_batch_items);
          const RefListWithHead<ParticleSystem> particle_sets(particle_list_no_head[0], particle_list_no_head);
          const RefListWithHead<TrialWF> wavefunction_batch(wf_list_no_head[0], wf_list_no_head);
          const RefListWithHead<MCHamiltonian> ref_ham_list(ref_ham_list_no_head[0], ref_ham_list_no_head);

          WorkspaceTeamLock<ParticleSystem> batch_pset_lock(cohort_data.sharedResourceSet().particle_shared, particle_sets);
          WorkspaceTeamLock<TrialWF> trial_wf_resource_guard(cohort_data.sharedResourceSet().trial_wf_shared, wavefunction_batch);
          WorkspaceTeamLock<MCHamiltonian> hamiltonian_resource_guard(cohort_data.get_ref_ham_res(), ref_ham_list);

          for (int ib = 0; ib < current_batch_items; ib++)
          {
            draw_total.readSampleInto(particle_sets[ib], first_sample_index + ib);
            *cohort_data.get_random_gen_ptrs()[ib] = cohort_data.get_saved_random_gen();
            ref_ham_list[ib].attachRandomSource(cohort_data.get_random_gen_ptrs()[ib].get());
          }

          ParticleSystem::batch_refresh(particle_sets, true);

          std::vector<std::unique_ptr<ParticleSystem::ParticleDerivVec>> scratch_grad_ptrs;
          std::vector<std::unique_ptr<ParticleSystem::ParticleSecondDeriv>> scratch_laplacian_ptrs;
          RefList<ParticleSystem::ParticleDerivVec> scratch_grad_refs;
          RefList<ParticleSystem::ParticleSecondDeriv> scratch_laplacian_refs;
          if (recompute_from_scratch)
          {
            int particle_tally = wfGradient[0]->size();
            scratch_grad_ptrs.reserve(current_batch_items);
            scratch_laplacian_ptrs.reserve(current_batch_items);
            for (int i = 0; i < current_batch_items; i++)
            {
              scratch_grad_ptrs.emplace_back(std::make_unique<ParticleDerivVec>(particle_tally));
              scratch_laplacian_ptrs.emplace_back(std::make_unique<ParticleSecondDeriv>(particle_tally));
            }
            scratch_grad_refs = ownedAsRefList(scratch_grad_ptrs);
            scratch_laplacian_refs = ownedAsRefList(scratch_laplacian_ptrs);
          }
          cohort_data.reset_log_psi();

          TrialWF::batch_computeLogChange(wavefunction_batch, particle_sets, cohort_data.get_log_psi_optimized(), scratch_grad_refs, scratch_laplacian_refs,
                                                 recompute_from_scratch);

          for (int ib = 0; ib < current_batch_items; ib++)
          {
            const int is = first_sample_index + ib;
            wavefunction_batch[ib].G += *wfGradient[is];
            wavefunction_batch[ib].L += *laplacianPtrs[is];
            particle_sets[ib].G += *wfGradient[is];
            particle_sets[ib].L += *laplacianPtrs[is];
            ResultReal walker_weight = sampler_scale * (cohort_data.get_log_psi_optimized()[ib] - LocalSampleRecords[is][LOGPSI_OPTIMIZED]);
            LocalSampleRecords[is][SAMPLE_WEIGHT] = walker_weight;
            cohort_data.get_weight_sum() += walker_weight;
          }

          std::vector<MCHamiltonian::FullReal> sample_energies;
          if (wantGradient)
          {
            const size_t record_width = tunableParams.size();
            ParamTable<Result_t> log_deriv_array(current_batch_items, record_width);
            ParamTable<Result_t> ham_deriv_ratio_array(current_batch_items, record_width);

            sample_energies = MCHamiltonian::batch_evalEnergyAndParamDerivs(ref_ham_list, wavefunction_batch, particle_sets, tunableParams,
                                                                            log_deriv_array, ham_deriv_ratio_array);

            for (int ib = 0; ib < current_batch_items; ib++)
              for (int j = 0; j < record_width; j++)
              {
                LogDerivRecords[first_sample_index + ib][j] = log_deriv_array[ib][j];
                HamDerivRecords[first_sample_index + ib][j] = std::real(ham_deriv_ratio_array[ib][j]);
              }
          }
          else
            sample_energies = MCHamiltonian::batch_evaluate(ref_ham_list, wavefunction_batch, particle_sets);

          for (int ib = 0; ib < current_batch_items; ib++)
          {
            ResultReal* const sample_record = LocalSampleRecords[first_sample_index + ib];
            sample_record[ENERGY_CURRENT]   = sample_energies[ib] + sample_record[ENERGY_BASELINE];
          }
        }
      };

  const bool recompute_from_scratch = H.gatherTrialWFDependentOps().size() > 1;
  ParallelRunner<> cohort_tasks;
  cohort_tasks(opt_num_cohorts, evaluateCohortReweighted, cohort_evals, samples_per_cohort_offsets, walkers_per_cohort_, paramLogDeriv,
              logPsiLaplacians, RecordTableLocal_, DerivTable_, HDerivTable_, draw_count_, tunable_params, recompute_from_scratch,
              sampler_scale, wantGradient);

  ResultReal inv_total_samples = 1.0 / (draw_count_.getSampleCount() * mpiContext.size());
  ResultReal weight_total      = std::accumulate(cohort_evals.begin(), cohort_evals.end(), ResultReal(0.0),
                                                 [inv_total_samples](ResultReal partial, auto& cohort_eval) {
                                                   return partial + cohort_eval->get_weight_sum() * inv_total_samples;
                                                 });

  mpiContext.reduce_across_ranks(weight_total);
  ResultReal weight_norm = (weight_total == 0) ? 0 : weight_total;
  weight_total           = 0.0;
  {
    const auto weight_ceiling = std::numeric_limits<ResultReal>::max() * (WorkFloatType)0.1;
    for (int iw = 0; iw < rank_sample_count_; iw++)
    {
      ResultReal* restrict sample_record = RecordTableLocal_[iw];
      sample_record[SAMPLE_WEIGHT] = std::min(std::exp(sample_record[SAMPLE_WEIGHT] - weight_norm), weight_ceiling);
      weight_total += inv_total_samples * sample_record[SAMPLE_WEIGHT];
    }
  }
  mpiContext.reduce_across_ranks(weight_total);

  weight_norm = (weight_total == 0) ? 1 : 1.0 / weight_total;
  for (int i = 0; i < SlotSums.size(); i++)
    SlotSums[i] = 0.0;
  {
    for (int iw = 0; iw < rank_sample_count_; iw++)
    {
      ResultReal* restrict sample_record = RecordTableLocal_[iw];
      sample_record[SAMPLE_WEIGHT]       = std::min(sample_record[SAMPLE_WEIGHT] * weight_norm, WeightCap);
      ResultReal local_energy_current = sample_record[ENERGY_CURRENT];
      ResultReal absPowerTerm     = std::pow(std::abs(local_energy_current - EnergyTargetEff), ErrPower);
      SlotSums[SUM_ENERGY_RAW] += local_energy_current;
      SlotSums[SUM_ENERGY_SQ_RAW] += local_energy_current * local_energy_current;
      SlotSums[SUM_ABS_ENERGY_RAW] += absPowerTerm;
      SlotSums[SUM_ENERGY_WEIGHTED] += local_energy_current * sample_record[SAMPLE_WEIGHT];
      SlotSums[SUM_ENERGY_SQ_WEIGHTED] += local_energy_current * local_energy_current * sample_record[SAMPLE_WEIGHT];
      SlotSums[SUM_ABS_ENERGY_WEIGHTED] += absPowerTerm * sample_record[SAMPLE_WEIGHT];
      SlotSums[SUM_WEIGHT] += sample_record[SAMPLE_WEIGHT];
      SlotSums[SUM_WEIGHT_SQ] += sample_record[SAMPLE_WEIGHT] * sample_record[SAMPLE_WEIGHT];
    }
  }
  mpiContext.reduce_across_ranks(SlotSums);
  return inv_total_samples * SlotSums[SUM_WEIGHT] * SlotSums[SUM_WEIGHT] / SlotSums[SUM_WEIGHT_SQ];
}

ParamObjective::ResultReal ParamObjective::fillOverlapEnergyMatrices(Table2D<ResultReal>& LhsOperand,
                                                                                         Table2D<ResultReal>& RhsOperand)
{
  ScopedWallTimer scoped_timer(overlap_build_timer_);

  RhsOperand = 0.0;
  LhsOperand  = 0.0;

  mean_energy_weighted            = SlotSums[SUM_ENERGY_WEIGHTED] / SlotSums[SUM_WEIGHT];
  ResultReal mean_energy_sq_weighted = SlotSums[SUM_ENERGY_SQ_WEIGHTED] / SlotSums[SUM_WEIGHT];
  WorkFloatType energy_variance      = mean_energy_sq_weighted - mean_energy_weighted * mean_energy_weighted;
  std::vector<Result_t> log_deriv_mean(queryParamCount(), 0.0);
  ResultReal inv_weight_total = 1.0 / SlotSums[SUM_WEIGHT];

  for (int iw = 0; iw < rank_sample_count_; iw++)
  {
    const ResultReal* restrict sample_record = RecordTableLocal_[iw];
    ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
    const Result_t* SavedLogDeriv          = DerivTable_[iw];
    for (int pm = 0; pm < queryParamCount(); pm++)
    {
      log_deriv_mean[pm] += SavedLogDeriv[pm] * walker_weight;
    }
  }

  mpiContext.reduce_across_ranks(log_deriv_mean);

  for (int iw = 0; iw < rank_sample_count_; iw++)
  {
    const ResultReal* restrict sample_record = RecordTableLocal_[iw];
    ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
    ResultReal local_energy_current              = sample_record[ENERGY_CURRENT];
    const Result_t* SavedLogDeriv          = DerivTable_[iw];
    const ResultReal* SavedHamDeriv        = HDerivTable_[iw];

    size_t opt_num_cohorts = walkers_per_cohort_.size();
    std::vector<int> params_per_cohort(opt_num_cohorts + 1);
    SplitEvenly(queryParamCount(), opt_num_cohorts, params_per_cohort);

    auto fillMatrixBlocks = [](int cohort_id, std::vector<int>& cohort_ranges, int paramCount, const Result_t* SavedLogDeriv,
                                const ResultReal* SavedHamDeriv, ResultReal walker_weight, ResultReal local_energy_current, WorkFloatType energy_variance,
                                std::vector<Result_t>& log_deriv_mean, WorkFloatType b2, WorkFloatType mean_energy_weighted, Table2D<ResultReal>& LhsOperand,
                                Table2D<ResultReal>& RhsOperand) {
      int local_param_start = cohort_ranges[cohort_id];
      int local_param_end   = cohort_ranges[cohort_id + 1];

      for (int pm = local_param_start; pm < local_param_end; pm++)
      {
        Result_t wfe   = (SavedHamDeriv[pm] + (SavedLogDeriv[pm] - log_deriv_mean[pm]) * local_energy_current) * walker_weight;
        Result_t wfd   = (SavedLogDeriv[pm] - log_deriv_mean[pm]) * walker_weight;
        Result_t local_energy_term = SavedHamDeriv[pm] * (local_energy_current - mean_energy_weighted) +
            (SavedLogDeriv[pm] - log_deriv_mean[pm]) * local_energy_current * (local_energy_current - WorkFloatType(2.0) * mean_energy_weighted);
        LhsOperand(0, pm + 1) += b2 * std::real(local_energy_term) * walker_weight;
        LhsOperand(pm + 1, 0) += b2 * std::real(local_energy_term) * walker_weight;
        LhsOperand(0, pm + 1) += (1 - b2) * std::real(wfe);
        LhsOperand(pm + 1, 0) += (1 - b2) * std::real(wfd) * local_energy_current;
        for (int pm2 = 0; pm2 < paramCount; pm2++)
        {
          LhsOperand(pm + 1, pm2 + 1) +=
              std::real((1 - b2) * std::conj(wfd) * (SavedHamDeriv[pm2] + (SavedLogDeriv[pm2] - log_deriv_mean[pm2]) * local_energy_current));
          WorkFloatType overlap_pair = std::real(std::conj(wfd) * (SavedLogDeriv[pm2] - log_deriv_mean[pm2]));
          RhsOperand(pm + 1, pm2 + 1) += overlap_pair;
          WorkFloatType pair_variance_term = walker_weight *
              std::real((SavedHamDeriv[pm] - WorkFloatType(2.0) * std::conj(SavedLogDeriv[pm] - log_deriv_mean[pm]) * local_energy_current) *
                        (SavedHamDeriv[pm2] - WorkFloatType(2.0) * (SavedLogDeriv[pm2] - log_deriv_mean[pm2]) * local_energy_current));
          LhsOperand(pm + 1, pm2 + 1) += b2 * (pair_variance_term + energy_variance * overlap_pair);
        }
      }
    };

    ParallelRunner<> cohort_tasks;
    cohort_tasks(opt_num_cohorts, fillMatrixBlocks, params_per_cohort, queryParamCount(), SavedLogDeriv, SavedHamDeriv, walker_weight, local_energy_current,
                energy_variance, log_deriv_mean, weight_mix, mean_energy_weighted, LhsOperand, RhsOperand);
  }
  mpiContext.reduce_across_ranks(RhsOperand);
  mpiContext.reduce_across_ranks(LhsOperand);
  LhsOperand(0, 0)  = (1 - weight_mix) * mean_energy_weighted + weight_mix * energy_variance;
  RhsOperand(0, 0) = 1.0;

  return 1.0;
}

ParamObjective::ResultReal ParamObjective::buildEnergyVec(std::vector<ResultReal>& ham)
{
  ScopedWallTimer scoped_timer(overlap_build_timer_);

  std::fill(ham.begin(), ham.end(), 0.0);

  mean_energy_weighted = SlotSums[SUM_ENERGY_WEIGHTED] / SlotSums[SUM_WEIGHT];
  std::vector<Result_t> log_deriv_mean(queryParamCount(), 0.0);
  ResultReal inv_weight_total = 1.0 / SlotSums[SUM_WEIGHT];

  for (int iw = 0; iw < rank_sample_count_; iw++)
  {
    const ResultReal* restrict sample_record = RecordTableLocal_[iw];
    ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
    const Result_t* SavedLogDeriv          = DerivTable_[iw];
    for (int pm = 0; pm < queryParamCount(); pm++)
    {
      log_deriv_mean[pm] += SavedLogDeriv[pm] * walker_weight;
    }
  }

  mpiContext.reduce_across_ranks(log_deriv_mean);

  for (int iw = 0; iw < rank_sample_count_; iw++)
  {
    const ResultReal* restrict sample_record = RecordTableLocal_[iw];
    ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
    ResultReal local_energy_current              = sample_record[ENERGY_CURRENT];
    const Result_t* SavedLogDeriv          = DerivTable_[iw];

    size_t opt_num_cohorts = walkers_per_cohort_.size();
    std::vector<int> params_per_cohort(opt_num_cohorts + 1);
    SplitEvenly(queryParamCount(), opt_num_cohorts, params_per_cohort);

    auto fillMatrixBlocks = [](int cohort_id, std::vector<int>& cohort_ranges, int paramCount, const Result_t* SavedLogDeriv,
                                ResultReal walker_weight, ResultReal local_energy_current, std::vector<Result_t>& log_deriv_mean, WorkFloatType mean_energy_weighted,
                                std::vector<ResultReal>& ham) {
      int local_param_start = cohort_ranges[cohort_id];
      int local_param_end   = cohort_ranges[cohort_id + 1];

      for (int pm = local_param_start; pm < local_param_end; pm++)
      {
        Result_t wfd = (SavedLogDeriv[pm] - log_deriv_mean[pm]) * walker_weight;
        ham[pm + 1] += std::real(wfd) * local_energy_current;
      }
    };

    ParallelRunner<> cohort_tasks;
    cohort_tasks(opt_num_cohorts, fillMatrixBlocks, params_per_cohort, queryParamCount(), SavedLogDeriv, walker_weight, local_energy_current, log_deriv_mean,
                mean_energy_weighted, ham);
  }
  mpiContext.reduce_across_ranks(ham);
  ham[0] = mean_energy_weighted;

  return 1.0;
}

void ParamObjective::applyOverlapMatrix(const std::vector<ResultReal>& param, std::vector<ResultReal>& overlapProduct)
{
  ScopedWallTimer scoped_timer(overlap_build_timer_);

  std::fill(overlapProduct.begin(), overlapProduct.end(), 0.0);

  std::vector<Result_t> log_deriv_mean(queryParamCount(), 0.0);
  ResultReal inv_weight_total = 1.0 / SlotSums[SUM_WEIGHT];

  for (int iw = 0; iw < rank_sample_count_; iw++)
  {
    const ResultReal* restrict sample_record = RecordTableLocal_[iw];
    ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
    const Result_t* SavedLogDeriv          = DerivTable_[iw];
    for (int pm = 0; pm < queryParamCount(); pm++)
      log_deriv_mean[pm] += SavedLogDeriv[pm] * walker_weight;
  }

  mpiContext.reduce_across_ranks(log_deriv_mean);

  std::vector<Result_t> prod(rank_sample_count_, 0.0);
  for (int iw = 0; iw < rank_sample_count_; iw++)
  {
    const ResultReal* restrict sample_record = RecordTableLocal_[iw];
    ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
    const Result_t* SavedLogDeriv          = DerivTable_[iw];
    for (int pm = 0; pm < queryParamCount(); pm++)
      prod[iw] += (SavedLogDeriv[pm] - log_deriv_mean[pm]) * param[pm];
  }

  for (int iw = 0; iw < rank_sample_count_; iw++)
  {
    const ResultReal* restrict sample_record = RecordTableLocal_[iw];
    ResultReal walker_weight                = sample_record[SAMPLE_WEIGHT] * inv_weight_total;
    const Result_t* SavedLogDeriv          = DerivTable_[iw];

    size_t opt_num_cohorts = walkers_per_cohort_.size();
    std::vector<int> params_per_cohort(opt_num_cohorts + 1);
    SplitEvenly(queryParamCount(), opt_num_cohorts, params_per_cohort);

    auto fillMatrixBlocks = [](int cohort_id, std::vector<int>& cohort_ranges, int paramCount, const Result_t* SavedLogDeriv,
                                ResultReal walker_weight, std::vector<Result_t>& log_deriv_mean, const Result_t prod,
                                std::vector<ResultReal>& overlapProduct) {
      int local_param_start = cohort_ranges[cohort_id];
      int local_param_end   = cohort_ranges[cohort_id + 1];

      for (int pm = local_param_start; pm < local_param_end; pm++)
      {
        Result_t wfd = (SavedLogDeriv[pm] - log_deriv_mean[pm]) * walker_weight;
        overlapProduct[pm] += std::real(std::conj(wfd) * prod);
      }
    };

    ParallelRunner<> cohort_tasks;
    cohort_tasks(opt_num_cohorts, fillMatrixBlocks, params_per_cohort, queryParamCount(), SavedLogDeriv, walker_weight, log_deriv_mean, prod[iw],
                overlapProduct);
  }
  mpiContext.reduce_across_ranks(overlapProduct);
}

void ParamObjective::logEstimates()
{
  run_log() << "      WritePos ene:     " << mean_energy_weighted << std::endl;
  run_log() << "      WritePos var:     " << variance_weighted << std::endl;
  run_log() << "      WritePos ene_urw:     " << meanEnergyRaw << std::endl;
  run_log() << "      WritePos var_urw: " << varianceRaw << std::endl;
}

ParamObjective::ResultReal ParamObjective::evaluateTotalCost()
{
  mean_energy_weighted         = SlotSums[SUM_ENERGY_WEIGHTED] / SlotSums[SUM_WEIGHT];
  variance_weighted         = SlotSums[SUM_ENERGY_SQ_WEIGHTED] / SlotSums[SUM_WEIGHT] - mean_energy_weighted * mean_energy_weighted;
  ResultReal inv_weight_total = 1.0 / static_cast<ResultReal>(ReplicaCount);
  meanEnergyRaw     = SlotSums[SUM_ENERGY_RAW] * inv_weight_total;
  varianceRaw     = SlotSums[SUM_ENERGY_SQ_RAW] * inv_weight_total - meanEnergyRaw * meanEnergyRaw;
  mean_abs_energy_weighted = SlotSums[SUM_ABS_ENERGY_WEIGHTED] / SlotSums[SUM_WEIGHT];
  WeightedCostTotal             = 0.0;
  const ResultReal tiny_threshold = 1.0e-10;
  if (std::abs(abs_cost_weight) > tiny_threshold)
    WeightedCostTotal += abs_cost_weight * mean_abs_energy_weighted;
  if (std::abs(variance_cost_weight) > tiny_threshold)
    WeightedCostTotal += variance_cost_weight * variance_weighted;
  if (std::abs(energy_term_wt) > tiny_threshold)
    WeightedCostTotal += energy_term_wt * mean_energy_weighted;
  if (std::abs(w_w) > tiny_threshold)
    WeightedCostTotal += w_w * varianceRaw;
  return WeightedCostTotal;
}

bool ParamObjective::isEffectiveSampleFractionOk(ReweightSum effective_sample_fraction) const
{
  run_log() << "Effective weight of all the samples measured by correlated sampling is " << effective_sample_fraction
            << std::endl;
  if (effective_sample_fraction < MinWalkerFrac)
  {
    run_warning() << "    Smaller than the user specified threshold \"min_walker_fraction\" = " << MinWalkerFrac << std::endl
                  << "  If this message appears frequently. You might have to be cautious. " << std::endl
                  << "  Find info about parameter \"min_walker_fraction\" in the user manual!" << std::endl;
    return false;
  }

  return true;
}

}
