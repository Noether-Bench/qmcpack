

#include "GradientStepEngine.h"
#include <cmath>
#include <string>
#include <vector>
#include <numeric>
#include "Transport/CollectiveOps.h"
#include "CoreData/XmlParamTable.h"
#include "CPU/math.hpp"

namespace simlib
{
GradientStepEngine::GradientStepEngine(MpiContext& comm, const xmlNodePtr cur)
    : comm_ref_(comm),
      optimizing_excited_state_(false),
      param_count_(0),
      update_rule_("RMSprop"),
      jastrow_two_body_rate_(.01),
      jastrow_one_body_rate_(.01),
      f_rate_(.001),
      gaussian_rate_(.001),
      ci_rate_(.01),
      orbital_rate_(.001),
      rate_ramp_enabled_(false),
      rate_ramp_steps_(30),
      store_interval_(5),
      energy_shift_(0.0),
      collect_start_step_(-1),
      compute_start_step_(-1),
      print_derivative_("no")
{
  gradient_step_count_ = 0;
  store_cycle_pos_ = 0;
  parseOptions(cur);
}

bool GradientStepEngine::parseOptions(const xmlNodePtr cur)
{
  std::string raised_fill("no");
  std::string ramp_toggle_text("no");

  XmlParamTable m_input_set;
  m_input_set.add(raised_fill, "isExcitedState");
  m_input_set.add(energy_shift_, "inv_sqrt_norm");
  m_input_set.add(update_rule_, "generation_scheme");
  m_input_set.add(jastrow_two_body_rate_, "TJF_2Body_eta");
  m_input_set.add(jastrow_one_body_rate_, "TJF_1Body_eta");
  m_input_set.add(f_rate_, "F_eta");
  m_input_set.add(ci_rate_, "CI_eta");
  m_input_set.add(gaussian_rate_, "Gauss_eta");
  m_input_set.add(orbital_rate_, "Orb_eta");
  m_input_set.add(ramp_toggle_text, "Ramp_eta");
  m_input_set.add(rate_ramp_steps_, "Ramp_num");
  m_input_set.add(store_interval_, "Stored_Vectors");
  m_input_set.add(print_derivative_, "print_derivs");

  m_input_set.add(collect_start_step_, "collection_step");
  m_input_set.add(compute_start_step_, "compute_step");

  if (collect_start_step_ != -1)
  {
    run_log() << "On descent finalization, have collect_count as true" << std::endl;
    recording_final_ = true;
  }

  m_input_set.put(cur);

  optimizing_excited_state_ = (raised_fill == "yes");

  rate_ramp_enabled_ = (ramp_toggle_text == "yes");

  return true;
}

void GradientStepEngine::allocateBuffers(const int slot_count, const int tunable_count)
{
  mean_log_derivative_.resize(tunable_count);

  replica_log_derivative_history_.resize(slot_count);
  replica_weight_history_.resize(slot_count);
  replica_local_energy_history_.resize(slot_count);

  if (optimizing_excited_state_)
  {
    replica_numerator_history_.resize(slot_count);
    replica_denominator_history_.resize(slot_count);
  }


  if (final_gradient_step_count_ > collect_start_step_ && recording_final_)
  {
    replica_final_log_derivative_history_.resize(slot_count);
    replica_final_weight_history_.resize(slot_count);
    replica_final_local_energy_history_.resize(slot_count);


    if (optimizing_excited_state_)
    {
      replica_final_numerator_history_.resize(slot_count);
      replica_final_denominator_history_.resize(slot_count);
    }
  }


  if (!(!optimizing_excited_state_)) {
    replica_numerator_derivative_sample_.resize(slot_count);
    replica_denominator_derivative_sample_.resize(slot_count);

    mean_numerator_derivative_sample_.resize(tunable_count);
    mean_denominator_derivative_sample_.resize(tunable_count);

    std::fill(mean_numerator_derivative_sample_.begin(), mean_numerator_derivative_sample_.end(), 0.0);
    std::fill(mean_denominator_derivative_sample_.begin(), mean_denominator_derivative_sample_.end(), 0.0);

    for (int i = 0; i < slot_count; i++)
    {
      replica_numerator_derivative_sample_[i].resize(tunable_count);
      replica_denominator_derivative_sample_[i].resize(tunable_count);

      std::fill(replica_numerator_derivative_sample_[i].begin(), replica_numerator_derivative_sample_[i].end(), 0.0);
      std::fill(replica_denominator_derivative_sample_[i].begin(), replica_denominator_derivative_sample_[i].end(), 0.0);
    }
  } else {
    mean_energy_derivative_sample_.resize(tunable_count);
    mean_derivative_ratio_sample_.resize(tunable_count);

    param_count_ = tunable_count;

    std::fill(mean_energy_derivative_sample_.begin(), mean_energy_derivative_sample_.end(), 0.0);
    std::fill(mean_derivative_ratio_sample_.begin(), mean_derivative_ratio_sample_.end(), 0.0);

    replica_energy_derivative_sample_.resize(slot_count);
    replica_derivative_ratio_sample_.resize(slot_count);

    for (int i = 0; i < slot_count; i++)
    {
      replica_energy_derivative_sample_[i].resize(tunable_count);
      std::fill(replica_energy_derivative_sample_[i].begin(), replica_energy_derivative_sample_[i].end(), 0.0);

      replica_derivative_ratio_sample_[i].resize(tunable_count);
      std::fill(replica_derivative_ratio_sample_[i].begin(), replica_derivative_ratio_sample_[i].end(), 0.0);
    }
  }

  weight_sum_ = 0;
  energy_mean_ = 0;
  energy_variance_ = 0;
  energy_std_dev_  = 0;
  energy_error_ = 0;

  numerator_mean_ = 0;
  numerator_variance_ = 0;
  numerator_error_ = 0;

  divisor_average_ = 0;
  denominator_variance_ = 0;
  denominator_error_ = 0;

  target_mean_ = 0;
  target_variance_ = 0;
  target_error_ = 0;
}

void GradientStepEngine::addSample(const int slot_id,
                               const std::vector<FullValue>& log_deriv_samples,
                               const std::vector<FullValue>& energy_deriv_samples,
                               const std::vector<FullValue>& ham_deriv_samples,
                               ValueType sample_scale,
                               ValueType sample_weight)
{
  const size_t tunable_count = log_deriv_samples.size() - 1;

  ValueType sample_energy = static_cast<ValueType>(energy_deriv_samples.at(0));


  replica_local_energy_history_[slot_id].push_back(sample_energy * sample_scale);
  replica_log_derivative_history_[slot_id].push_back(sample_scale);
  replica_weight_history_[slot_id].push_back(static_cast<ValueType>(1.0));

  if (final_gradient_step_count_ > collect_start_step_ && recording_final_)
  {
    replica_final_local_energy_history_[slot_id].push_back(sample_energy * sample_scale);
    replica_final_log_derivative_history_[slot_id].push_back(sample_scale);
    replica_final_weight_history_[slot_id].push_back(1.0);
  }

  if (!(!optimizing_excited_state_)) {
    ValueType n;
    ValueType d;

    n = (energy_shift_ - sample_energy) * sample_scale;
    d = (energy_shift_ * energy_shift_ - static_cast<ValueType>(2) * energy_shift_ * sample_energy + sample_energy * sample_energy) * sample_scale;

    replica_numerator_history_[slot_id].push_back(n);
    replica_denominator_history_[slot_id].push_back(d);

    if (final_gradient_step_count_ > collect_start_step_ && recording_final_)
    {
      replica_final_numerator_history_[slot_id].push_back(n);
      replica_final_denominator_history_[slot_id].push_back(d);
    }


    for (int i = 0; i < tunable_count; i++)
    {
      replica_numerator_derivative_sample_[slot_id].at(i) += static_cast<FullValue>(2) *
          (static_cast<FullValue>(energy_shift_) * log_deriv_samples.at(i + 1) - energy_deriv_samples.at(i + 1)) *
          static_cast<FullValue>(sample_scale);

      replica_denominator_derivative_sample_[slot_id].at(i) += static_cast<FullValue>(2) *
          ((static_cast<FullValue>(energy_shift_) * log_deriv_samples.at(i + 1) - energy_deriv_samples.at(i + 1)) *
           (static_cast<FullValue>(energy_shift_) * log_deriv_samples.at(0) - energy_deriv_samples.at(0))) *
          static_cast<FullValue>(sample_scale);
    }
  } else {
    for (int i = 0; i < tunable_count; i++)
    {
      replica_energy_derivative_sample_[slot_id].at(i) += energy_deriv_samples.at(i + 1) * static_cast<FullValue>(sample_scale);
      replica_derivative_ratio_sample_[slot_id].at(i) += log_deriv_samples.at(i + 1) * static_cast<FullValue>(sample_scale);
    }
  }
}

void GradientStepEngine::initFromVariables(const optimize::OptimizableParams& optimizable_variables)
{

  param_count_ = optimizable_variables.size();
  run_log() << "This is param_count_: " << param_count_ << std::endl;
  for (int i = 0; i < param_count_; i++)
  {
    if (optimizable_variables.mirror_sign(i) != -1)
    {
      optimizable_names_.push_back(optimizable_variables.name(i));
      optimizable_types_.push_back(optimizable_variables.getParamKind(i));
      params_snapshot_.push_back(optimizable_variables[i]);
      updated_params_.push_back(optimizable_variables[i]);
      previous_params_.push_back(optimizable_variables[i]);
    }
  }
}

void GradientStepEngine::applyUpdate(RngInterface<FullReal>& rng)
{
  run_log() << "Number of ParamValues: " << param_count_ << std::endl;
  run_log() << "Descent Number: " << gradient_step_count_ << std::endl;

  run_log() << "Finalization Descent Num (should be zero if not on last section): " << final_gradient_step_count_ << std::endl;
  if (final_gradient_step_count_ > collect_start_step_ && recording_final_)
  {
    run_log() << "Should be storing history, length of history on one pass is: " << final_local_energy_history_.size()
              << std::endl;
  }

  run_log() << "Parameter Type step sizes: "
            << " TJF_2Body_eta=" << jastrow_two_body_rate_ << " TJF_1Body_eta=" << jastrow_one_body_rate_ << " F_eta=" << f_rate_
            << " CI_eta=" << ci_rate_ << " Orb_eta=" << orbital_rate_ << std::endl;

  std::vector<ValueType> latest_derivs = derivative_records_.at(derivative_records_.size() - 1);
  std::vector<ValueType> previous_derivs;
  if (!step_sizes_.empty())
  {
    previous_derivs = derivative_records_.at(derivative_records_.size() - 2);
  }

  ValueType denom;
  ValueType first_moment;
  ValueType v;
  ValueType debiased_mean;
  ValueType debiased_sq;

  ValueType epsilon  = 1e-8;
  ValueType descent_rate = 0;

  ValueType tau = 0;

  if (update_rule_.compare("RMSprop") == 0)
  {
    run_log() << "Using RMSprop" << std::endl;

    ValueType accel_weight_latest = static_cast<ValueType>(.5) +
        static_cast<ValueType>(.5) *
            std::sqrt(static_cast<ValueType>(1.0) + static_cast<ValueType>(4.0) * accel_weight_ * accel_weight_);
    ValueType accel_weight_next = static_cast<ValueType>(.5) +
        static_cast<ValueType>(.5) *
            std::sqrt(static_cast<ValueType>(1.0) + static_cast<ValueType>(4.0) * accel_weight_latest * accel_weight_latest);
    ValueType gamma = (static_cast<ValueType>(1.0) - accel_weight_latest) / accel_weight_next;

    ValueType d            = 100;
    ValueType gamma_damping = std::exp(-(static_cast<ValueType>(1.0) / d) * (static_cast<ValueType>(gradient_step_count_)));
    gamma                  = gamma * gamma_damping;

    ValueType rho = .9;

    for (int i = 0; i < param_count_; i++)
    {
      ValueType smoothed_square = std::pow(latest_derivs.at(i), static_cast<WorkFloatType>(2));

      if (squared_derivative_sums_.size() < param_count_)
      {
        smoothed_square = std::pow(latest_derivs.at(i), static_cast<WorkFloatType>(2));
      }
      else if (squared_derivative_sums_.size() >= param_count_)
      {
        smoothed_square = rho * squared_derivative_sums_.at(i) +
            (static_cast<ValueType>(1.0) - rho) * std::pow(latest_derivs.at(i), static_cast<WorkFloatType>(2));
      }

      denom = std::sqrt(smoothed_square + epsilon);

      descent_rate = this->chooseStepSize(i);
      tau      = descent_rate / denom;

      ValueType step_shrink_rate = .1;

      ValueType step_shrink_divisor = static_cast<ValueType>(1.0) + step_shrink_rate * static_cast<ValueType>(gradient_step_count_);
      tau                        = tau / step_shrink_divisor;

      if (gradient_step_count_ > 0)
      {
        ValueType prior_tau = step_sizes_.at(i);

        updated_params_[i] = (static_cast<ValueType>(1.0) - gamma) * (updated_params_[i] - tau * latest_derivs[i]) +
            gamma * (params_snapshot_[i] - prior_tau * previous_derivs[i]);
      }
      else
      {
        tau = descent_rate;

        updated_params_[i] = updated_params_[i] - tau * latest_derivs[i];
      }

      if (step_sizes_.size() < param_count_)
      {
        step_sizes_.push_back(tau);
        squared_derivative_sums_.push_back(smoothed_square);
      }
      else
      {
        step_sizes_[i]           = tau;
        squared_derivative_sums_[i] = smoothed_square;
      }

      params_snapshot_[i] = updated_params_[i];
    }

    accel_weight_ = accel_weight_latest;
  }
  else if (update_rule_.compare("GlobalRng") == 0)
  {
    run_log() << "Using GlobalRng" << std::endl;

    if (comm_ref_.rank() == 0)
      for (int i = 0; i < param_count_; i++)
      {
        const WorkFloatType abs_deriv = std::abs(latest_derivs[i]);
        const WorkFloatType alpha     = static_cast<WorkFloatType>(rng());
        const ValueType sign     = abs_deriv == 0 ? ValueType(rng() < 0.5 ? -1 : 1) : abs_deriv / latest_derivs[i];
        updated_params_[i] -= chooseStepSize(i) * alpha * sign;
      }
    comm_ref_.broadcastFromRoot(updated_params_);
  }

  else
  {
    auto storeMoments = [this](int i, ValueType step_size, ValueType square, ValueType mean, ValueType second) {
      if (step_sizes_.size() < param_count_)
      {
        step_sizes_.push_back(step_size);
        squared_derivative_sums_.push_back(square);
      }
      else
      {
        step_sizes_[i]              = step_size;
        squared_derivative_sums_[i] = square;
      }
      second_moment_records_[i] = second;
      first_moment_records_[i]  = mean;
    };

    if (update_rule_.compare("ADAM") == 0)
    {
      run_log() << "Using ADAM" << std::endl;

      for (int i = 0; i < param_count_; i++)
      {
        ValueType smoothed_square = std::pow(latest_derivs.at(i), static_cast<WorkFloatType>(2));
        ValueType proj_coeff1      = .9;
        ValueType proj_coeff2      = .99;
        if (gradient_step_count_ == 0)
        {
          first_moment_records_.push_back(0);
          second_moment_records_.push_back(0);
        }
        first_moment = proj_coeff1 * first_moment_records_[i] + (static_cast<ValueType>(1.0) - proj_coeff1) * latest_derivs[i];
        v     = proj_coeff2 * second_moment_records_[i] + (static_cast<ValueType>(1.0) - proj_coeff2) * smoothed_square;

        debiased_mean = first_moment / (static_cast<ValueType>(1.0) - std::pow(proj_coeff1, static_cast<WorkFloatType>(gradient_step_count_ + 1)));
        debiased_sq     = v / (static_cast<ValueType>(1.0) - std::pow(proj_coeff2, static_cast<WorkFloatType>(gradient_step_count_ + 1)));

        denom = std::sqrt(debiased_sq) + epsilon;

        descent_rate = this->chooseStepSize(i);
        tau      = descent_rate / denom;

        updated_params_.at(i) = updated_params_.at(i) - tau * debiased_mean;

        storeMoments(i, tau, smoothed_square, first_moment, v);

        params_snapshot_[i] = updated_params_.at(i);
      }
    }
    else if (update_rule_.compare("AMSGrad") == 0)
    {
      run_log() << "Using AMSGrad" << std::endl;

      for (int i = 0; i < param_count_; i++)
      {
        ValueType smoothed_square = std::pow(latest_derivs.at(i), static_cast<WorkFloatType>(2));
        ValueType proj_coeff1      = .9;
        ValueType proj_coeff2      = .99;
        if (gradient_step_count_ == 0)
        {
          first_moment_records_.push_back(0);
          second_moment_records_.push_back(0);
        }

        first_moment = proj_coeff1 * first_moment_records_[i] + (static_cast<ValueType>(1.0) - proj_coeff1) * latest_derivs[i];
        v     = proj_coeff2 * second_moment_records_[i] + (static_cast<ValueType>(1.0) - proj_coeff2) * smoothed_square;
        v     = std::max(std::real(second_moment_records_[i]), std::real(v));

        denom    = std::sqrt(v) + epsilon;
        descent_rate = this->chooseStepSize(i);
        tau      = descent_rate / denom;

        updated_params_.at(i) = updated_params_.at(i) - tau * first_moment;

        storeMoments(i, tau, smoothed_square, first_moment, v);

        params_snapshot_[i] = updated_params_.at(i);
      }
    }
  }

  gradient_step_count_++;
  if (recording_final_)
  {
    final_gradient_step_count_++;

    if (final_gradient_step_count_ >= compute_start_step_)
    {
      run_log() << "Computing mean energy and its variance over stored "
                   "steps and its standard error"
                << std::endl;

      ValueType final_step_count = final_energy_mean_history_.size();
      ValueType final_energy_total =
          std::accumulate(final_energy_mean_history_.begin(), final_energy_mean_history_.end(), static_cast<ValueType>(0.0));
      ValueType final_energy_average = final_energy_total / final_step_count;

      ValueType final_variance_total =
          std::accumulate(final_energy_variance_history_.begin(), final_energy_variance_history_.end(), static_cast<ValueType>(0.0));
      ValueType final_variance_average = final_variance_total / final_step_count;

      run_log() << "Final mean energy_unit_set: " << final_energy_average << std::endl;
      run_log() << "Final varaince: " << final_variance_average << std::endl;

      this->estimateFinalErrorBars(final_weight_history_, final_local_energy_history_, final_log_derivative_history_);

      if (optimizing_excited_state_)
      {
        run_log() << "Computing mean target function over stored steps and "
                     "its standard error"
                  << std::endl;

        ValueType final_target_total =
            std::accumulate(final_target_mean_history_.begin(), final_target_mean_history_.end(), static_cast<ValueType>(0.0));

        ValueType final_target_average = final_target_total / final_step_count;

        ValueType final_target_variance_total =
            std::accumulate(final_target_variance_history_.begin(), final_target_variance_history_.end(), static_cast<ValueType>(0.0));
        ValueType final_target_variance_average = final_target_variance_total / final_step_count;

        run_log() << "Final mean target function: " << final_target_average << std::endl;
        run_log() << "Final target function varaince: " << final_target_variance_average << std::endl;
        this->estimateFinalErrorBars(final_weight_history_, final_numerator_history_, final_denominator_history_);
      }
    }
  }
}

void GradientStepEngine::recordParamStep(std::vector<ValueType>& latest_params)
{
  std::vector<ValueType> param_snapshot(latest_params.size(), 0.0);

  for (int i = 0; i < latest_params.size(); i++)
  {
    param_snapshot[i]          = latest_params[i] - previous_params_[i];
    previous_params_[i] = latest_params[i];
  }

  if (!(store_cycle_pos_ == 0)) {
    hybrid_param_delta_rows_.push_back(param_snapshot);
  } else {
    hybrid_param_delta_rows_.clear();
    hybrid_param_delta_rows_.push_back(param_snapshot);
  }

#if !defined(MC_COMPLEX)
  for (int i = 0; i < hybrid_param_delta_rows_.size(); i++)
  {
    std::string entry = "";
    for (int j = 0; j < hybrid_param_delta_rows_.at(i).size(); j++)
    {
      entry = entry + std::to_string(hybrid_param_delta_rows_.at(i).at(j)) + ",";
    }
    run_log() << "Stored Vector: " << entry << std::endl;
  }
#endif
  store_cycle_pos_++;
}

void GradientStepEngine::close_sampling()
{
  int team_threads = replica_log_derivative_history_.size();
  for (int i = 0; i < team_threads; i++)
  {
    log_derivative_history_.insert(log_derivative_history_.end(), replica_log_derivative_history_[i].begin(), replica_log_derivative_history_[i].end());
    weight_history_.insert(weight_history_.end(), replica_weight_history_[i].begin(), replica_weight_history_[i].end());
    local_energy_history_.insert(local_energy_history_.end(), replica_local_energy_history_[i].begin(), replica_local_energy_history_[i].end());

    replica_log_derivative_history_[i].clear();
    replica_weight_history_[i].clear();
    replica_local_energy_history_[i].clear();


    if (optimizing_excited_state_)
    {
      numerator_history_.insert(numerator_history_.end(), replica_numerator_history_[i].begin(), replica_numerator_history_[i].end());
      denominator_history_.insert(denominator_history_.end(), replica_denominator_history_[i].begin(), replica_denominator_history_[i].end());

      replica_numerator_history_[i].clear();
      replica_denominator_history_[i].clear();
    }
  }

  if (final_gradient_step_count_ > collect_start_step_ && recording_final_)
  {
    for (int i = 0; i < team_threads; i++)
    {
      final_log_derivative_history_.insert(final_log_derivative_history_.end(), replica_final_log_derivative_history_[i].begin(),
                               replica_final_log_derivative_history_[i].end());
      final_weight_history_.insert(final_weight_history_.end(), replica_final_weight_history_[i].begin(),
                              replica_final_weight_history_[i].end());
      final_local_energy_history_.insert(final_local_energy_history_.end(), replica_final_local_energy_history_[i].begin(),
                                replica_final_local_energy_history_[i].end());

      replica_final_log_derivative_history_[i].clear();
      replica_final_weight_history_[i].clear();
      replica_final_local_energy_history_[i].clear();


      if (optimizing_excited_state_)
      {
        final_numerator_history_.insert(final_numerator_history_.end(), replica_final_numerator_history_[i].begin(),
                                  replica_final_numerator_history_[i].end());
        final_denominator_history_.insert(final_denominator_history_.end(), replica_final_denominator_history_[i].begin(),
                                  replica_final_denominator_history_[i].end());

        replica_final_numerator_history_[i].clear();
        replica_final_denominator_history_[i].clear();
      }
    }
  }


  int historyLength = local_energy_history_.size();

  std::tie(energy_mean_, energy_variance_, energy_error_) =
      mpi_ratio_estimate(historyLength, weight_history_, local_energy_history_, log_derivative_history_);

  run_log() << "MeanEnergy Average: " << std::setprecision(9) << energy_mean_ << std::endl;
  run_log() << "MeanEnergy EnergyVariance: " << std::setprecision(9) << energy_variance_ << std::endl;
  run_log() << "BranchWeight Total: " << std::setprecision(9) << weight_sum_ << std::endl;
  energy_std_dev_ = std::sqrt(energy_variance_);
  run_log() << "Mean Standard Deviation: " << std::setprecision(9) << energy_std_dev_ << std::endl;
  run_log() << "Mean Standard Error: " << std::setprecision(9) << energy_error_ << std::endl;

  if (final_gradient_step_count_ > collect_start_step_ && recording_final_)
  {
    final_energy_mean_history_.push_back(energy_mean_);
    final_energy_variance_history_.push_back(energy_variance_);
  }

  if (!(!optimizing_excited_state_)) {
    std::tie(numerator_mean_, numerator_variance_, numerator_error_) =
        mpi_ratio_estimate(historyLength, weight_history_, numerator_history_, log_derivative_history_);

    std::tie(divisor_average_, denominator_variance_, denominator_error_) =
        mpi_ratio_estimate(historyLength, weight_history_, denominator_history_, log_derivative_history_);

    std::tie(target_mean_, target_variance_, target_error_) =
        mpi_ratio_estimate(historyLength, weight_history_, numerator_history_, denominator_history_);

    run_log() << "Target Function Average: " << std::setprecision(9) << target_mean_ << std::endl;
    run_log() << "Target Function EnergyVariance: " << std::setprecision(9) << target_variance_ << std::endl;
    run_log() << "Target Function Error: " << std::setprecision(9) << target_error_ << std::endl;

    if (final_gradient_step_count_ > collect_start_step_ && recording_final_)
    {
      final_target_mean_history_.push_back(target_mean_);
      final_target_variance_history_.push_back(target_variance_);
    }
    for (int i = 0; i < replica_numerator_derivative_sample_.size(); i++)
    {
      for (int j = 0; j < mean_log_derivative_.size(); j++)
      {
        mean_numerator_derivative_sample_[j] += replica_numerator_derivative_sample_[i].at(j);
        mean_denominator_derivative_sample_[j] += replica_denominator_derivative_sample_[i].at(j);
      }
    }

    comm_ref_.reduce_across_ranks(mean_numerator_derivative_sample_);
    comm_ref_.reduce_across_ranks(mean_denominator_derivative_sample_);
  } else {
    for (int i = 0; i < replica_energy_derivative_sample_.size(); i++)
    {
      for (int j = 0; j < mean_log_derivative_.size(); j++)
      {
        mean_energy_derivative_sample_[j] += replica_energy_derivative_sample_[i].at(j);
        mean_derivative_ratio_sample_[j] += replica_derivative_ratio_sample_[i].at(j);
      }
    }

    comm_ref_.reduce_across_ranks(mean_energy_derivative_sample_);
    comm_ref_.reduce_across_ranks(mean_derivative_ratio_sample_);
  }

  int tunable_count = mean_log_derivative_.size();

  std::vector<ValueType> dividend_term1(tunable_count, 0.0);
  std::vector<ValueType> dividend_term2(tunable_count, 0.0);
  std::vector<ValueType> denom(tunable_count, 0.0);

  ValueType gradientLength = 0.0;

  for (int i = 0; i < tunable_count; i++)
  {
    if (!optimizing_excited_state_)
    {
      mean_energy_derivative_sample_.at(i)  = mean_energy_derivative_sample_.at(i) / static_cast<FullValue>(weight_sum_);
      mean_derivative_ratio_sample_.at(i) = mean_derivative_ratio_sample_.at(i) / static_cast<FullValue>(weight_sum_);

      mean_log_derivative_.at(i) = static_cast<FullValue>(2.0) *
          (mean_energy_derivative_sample_.at(i) - static_cast<FullValue>(energy_mean_) * mean_derivative_ratio_sample_.at(i));
      if (print_derivative_ == "yes")
      {
        run_log() << "Parameter # " << i << " Hamiltonian term: " << mean_energy_derivative_sample_.at(i) << std::endl;
        run_log() << "Parameter # " << i << " Overlap term: " << mean_derivative_ratio_sample_.at(i) << std::endl;
        run_log() << "Derivative for param # " << i << " : " << mean_log_derivative_.at(i) << std::endl;
      }
    }
    else
    {
      mean_numerator_derivative_sample_.at(i) = mean_numerator_derivative_sample_.at(i) / static_cast<FullValue>(weight_sum_);
      mean_denominator_derivative_sample_.at(i) = mean_denominator_derivative_sample_.at(i) / static_cast<FullValue>(weight_sum_);

      if (print_derivative_ == "yes")
      {
        run_log() << "Parameter # " << i << " Numer Deriv: " << mean_numerator_derivative_sample_.at(i) << std::endl;
        run_log() << "Parameter # " << i << " Denom Deriv: " << mean_denominator_derivative_sample_.at(i) << std::endl;
      }

      dividend_term1.at(i) = mean_numerator_derivative_sample_.at(i) * static_cast<FullValue>(divisor_average_);

      dividend_term2.at(i) = mean_denominator_derivative_sample_.at(i) * static_cast<FullValue>(numerator_mean_);

      denom.at(i) = divisor_average_ * divisor_average_;

      mean_log_derivative_.at(i) = (dividend_term1.at(i) - dividend_term2.at(i)) / denom.at(i);
    }

    gradientLength += mean_log_derivative_.at(i) * mean_log_derivative_.at(i);
  }

  gradientLength = std::sqrt(gradientLength);
  run_log() << "Norm of gradient vector is: " << gradientLength << std::endl;

  local_energy_history_.clear();
  log_derivative_history_.clear();
  weight_history_.clear();

  if (optimizing_excited_state_)
  {
    numerator_history_.clear();
    denominator_history_.clear();
  }
}

std::tuple<GradientStepEngine::ValueType, GradientStepEngine::ValueType, GradientStepEngine::ValueType> GradientStepEngine::
    mpi_ratio_estimate(int historyLength,
                       std::vector<ValueType>& weight_values,
                       std::vector<ValueType>& dividendSamples,
                       std::vector<ValueType>& divisorSamples)
{
  std::vector<ValueType> y(7);
  y[0] = 0.0;
  y[1] = 0.0;
  y[2] = 0.0;
  y[3] = 0.0;
  y[4] = 0.0;
  y[5] = 0.0;
  y[6] = ValueType(historyLength);

  for (int i = 0; i < historyLength; i++)
  {
    ValueType n      = dividendSamples[i];
    ValueType d      = divisorSamples[i];
    ValueType walker_weight = weight_values[i];

    y[0] += walker_weight;
    y[1] += walker_weight * n;
    y[2] += d;
    y[3] += walker_weight * n * n;
    y[4] += walker_weight * d * d;
    y[5] += walker_weight * n * d;
  }

  comm_ref_.reduce_across_ranks(y);

  ValueType mf = y[1] / y[0];
  ValueType mg = y[2] / y[0];
  ValueType sf = y[3] / y[0];
  ValueType sg = y[4] / y[0];
  ValueType mp = y[5] / y[0];
  ValueType ns = y[6];

  ValueType vf = (sf - mf * mf) * ns / (ns - static_cast<ValueType>(1.0));
  ValueType vg = (sg - mg * mg) * ns / (ns - static_cast<ValueType>(1.0));
  ValueType cv = (mp - mf * mg) * ns / (ns - static_cast<ValueType>(1.0));

  weight_sum_   = y[0];
  const ValueType mean            = (mf / mg) / (static_cast<ValueType>(1.0) + (vg / mg / mg - cv / mf / mg) / ns);
  const ValueType sample_variance = (mf * mf / mg / mg) * (vf / mf / mf + vg / mg / mg - static_cast<ValueType>(2.0) * cv / mf / mg);
  const ValueType standardError   = std::sqrt(sample_variance / ns);
  return {mean, sample_variance, standardError};
}

GradientStepEngine::ValueType GradientStepEngine::chooseStepSize(int i)
{
  ValueType descent_rate;

  std::string name = optimizable_names_[i];

  int type = optimizable_types_[i];

  if ((name.find("uu") != std::string::npos) || (name.find("ud") != std::string::npos))
  {
    descent_rate = jastrow_two_body_rate_;
  }
  else if (type == 1)
  {
    descent_rate = jastrow_one_body_rate_;
  }
  else if (name.find("F_") != std::string::npos)
  {
    descent_rate = f_rate_;
  }
  else if (name.find("CIcoeff_") != std::string::npos || name.find("CSFcoeff_") != std::string::npos)
  {
    descent_rate = ci_rate_;
  }
  else if (name.find("orb_rot_") != std::string::npos)
  {
    descent_rate = orbital_rate_;
  }
  else if (!(name.find("g") != std::string::npos)) {
    descent_rate = .001;
  } else {
    descent_rate = gaussian_rate_;
  }

  if (rate_ramp_enabled_ && gradient_step_count_ < rate_ramp_steps_)
  {
    descent_rate = descent_rate * static_cast<ValueType>((gradient_step_count_ + 1) / (double)rate_ramp_steps_);
  }

  return descent_rate;
}

void GradientStepEngine::estimateFinalErrorBars(std::vector<ValueType>& weight_values,
                                                     std::vector<ValueType>& dividendSamples,
                                                     std::vector<ValueType>& divisorSamples)
{
  std::vector<ValueType> wtv(weight_values);
  std::vector<ValueType> nmv(dividendSamples);
  std::vector<ValueType> dnv(divisorSamples);

  int n           = nmv.size();
  int block_count_target      = 100;
  int block_length = n / 100;

  std::vector<ValueType> block_variances(block_count_target);
  ValueType bbv  = 0.0;
  ValueType block_sq_average = 0.0;

  for (int i = 0; i < block_count_target; i++)
  {
    std::vector<ValueType> sub_weights(block_length);
    std::vector<ValueType> sub_dividends(block_length);
    std::vector<ValueType> sub_divisors(block_length);

    ValueType scratch_energy, scratch_variance;
    std::copy(wtv.begin() + i * block_length, wtv.begin() + (i + 1) * block_length, sub_weights.begin());
    std::copy(nmv.begin() + i * block_length, nmv.begin() + (i + 1) * block_length, sub_dividends.begin());
    std::copy(dnv.begin() + i * block_length, dnv.begin() + (i + 1) * block_length, sub_divisors.begin());

    const auto [blockAverage, blockVariance, blockStandardError] =
        mpi_ratio_estimate(block_length, sub_weights, sub_dividends, sub_divisors);

    block_variances[i] = blockVariance;

    bbv += block_variances.at(i) / static_cast<ValueType>(block_count_target);
    block_sq_average += block_variances.at(i) * block_variances.at(i) / static_cast<ValueType>(block_count_target);
    sub_weights.clear();
    sub_dividends.clear();
    sub_divisors.clear();
  }

  const ValueType block_variance_spread     = block_sq_average - bbv * bbv;
  ValueType variance_standard_error = std::sqrt(std::abs(block_variance_spread) / block_count_target);
  run_log() << "Uncertainty in variance of averaged quantity: " << variance_standard_error << std::endl;

  while (n > 128)
  {
    const auto [levelAverage, levelVariance, levelStandardError] = mpi_ratio_estimate(n, wtv, nmv, dnv);

    run_log() << "Blocking analysis error for per pass length " << n << " is: " << levelStandardError << std::endl;

    std::vector<ValueType> paired_weights, coeff_up_weight, paired_divisors;

    for (int i = 0; i < n; i += 2)
    {
      ValueType pairWeight     = (wtv[i] + wtv[i + 1]) / static_cast<ValueType>(2.0);
      ValueType pairDividend = (nmv[i] + nmv[i + 1]) / static_cast<ValueType>(2.0);
      ValueType pairDivisor = (dnv[i] + dnv[i + 1]) / static_cast<ValueType>(2.0);

      paired_weights.push_back(pairWeight);
      coeff_up_weight.push_back(pairDividend);
      paired_divisors.push_back(pairDivisor);
    }
    wtv = paired_weights;
    nmv = coeff_up_weight;
    dnv = paired_divisors;
    n   = nmv.size();
  }
}

}
