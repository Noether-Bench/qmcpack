
#ifndef SIMLIB_GRADIENT_STEP_ENGINE_HEADER
#define SIMLIB_GRADIENT_STEP_ENGINE_HEADER

#include "ConfigDefs.h"
#include "Transport/MpiContext.h"
#include "OptimizableParams.h"
#include "MiscTools/RngInterface.h"
#include <libxml/tree.h>
#include <tuple>
#include <vector>

namespace simlib
{
class GradientStepEngine
{
  using FullValue = simlib::MCTraits::FullValue;
  using ValueType         = simlib::MCTraits::ValueType;
  using WorkFloatType          = simlib::MCTraits::WorkFloatType;
  using FullReal  = simlib::MCTraits::FullReal;
  using HistoryRows = std::vector<std::vector<ValueType>>;

private:
  std::vector<FullValue> mean_energy_derivative_sample_;
  std::vector<std::vector<FullValue>> replica_energy_derivative_sample_;

  std::vector<FullValue> mean_derivative_ratio_sample_;
  std::vector<std::vector<FullValue>> replica_derivative_ratio_sample_;

  std::vector<FullValue> mean_numerator_derivative_sample_;
  std::vector<std::vector<FullValue>> replica_numerator_derivative_sample_;

  std::vector<FullValue> mean_denominator_derivative_sample_;
  std::vector<std::vector<FullValue>> replica_denominator_derivative_sample_;

  ValueType weight_sum_;

  ValueType energy_mean_;
  ValueType energy_variance_;
  ValueType energy_std_dev_;
  ValueType energy_error_;

  ValueType numerator_mean_;
  ValueType numerator_variance_;
  ValueType numerator_error_;

  ValueType divisor_average_;
  ValueType denominator_variance_;
  ValueType denominator_error_;

  ValueType target_mean_;
  ValueType target_variance_;
  ValueType target_error_;

  std::vector<ValueType> log_derivative_history_;
  HistoryRows replica_log_derivative_history_;

  std::vector<ValueType> final_log_derivative_history_;
  HistoryRows replica_final_log_derivative_history_;


  std::vector<ValueType> weight_history_;
  HistoryRows replica_weight_history_;
  std::vector<ValueType> final_weight_history_;
  HistoryRows replica_final_weight_history_;

  std::vector<ValueType> local_energy_history_;
  HistoryRows replica_local_energy_history_;

  std::vector<ValueType> final_local_energy_history_;
  HistoryRows replica_final_local_energy_history_;

  std::vector<ValueType> final_energy_mean_history_;

  std::vector<ValueType> final_energy_variance_history_;

  std::vector<ValueType> numerator_history_;
  HistoryRows replica_numerator_history_;

  std::vector<ValueType> final_numerator_history_;
  HistoryRows replica_final_numerator_history_;

  std::vector<ValueType> denominator_history_;
  HistoryRows replica_denominator_history_;
  std::vector<ValueType> final_denominator_history_;
  HistoryRows replica_final_denominator_history_;

  std::vector<ValueType> final_target_mean_history_;
  std::vector<ValueType> final_target_variance_history_;

  std::vector<ValueType> mean_log_derivative_;

  MpiContext& comm_ref_;

  bool optimizing_excited_state_;

  int param_count_;

  std::vector<ValueType> params_snapshot_;

  std::vector<ValueType> updated_params_;

  HistoryRows derivative_records_;

  std::vector<ValueType> second_moment_records_;

  std::vector<ValueType> first_moment_records_;

  ValueType accel_weight_ = 0.0;
  std::vector<ValueType> step_sizes_;
  std::vector<ValueType> squared_derivative_sums_;

  int gradient_step_count_;

  std::string update_rule_;

  ValueType jastrow_two_body_rate_;
  ValueType jastrow_one_body_rate_;
  ValueType f_rate_;
  ValueType gaussian_rate_;
  ValueType ci_rate_;
  ValueType orbital_rate_;

  bool rate_ramp_enabled_;

  int rate_ramp_steps_;

  int store_interval_;

  int store_cycle_pos_;

  std::vector<std::string> optimizable_names_;
  std::vector<int> optimizable_types_;

  std::vector<ValueType> previous_params_;

  HistoryRows hybrid_param_delta_rows_;

  ValueType energy_shift_;

  int collect_start_step_;

  int compute_start_step_;

  bool recording_final_ = false;

  int final_gradient_step_count_ = 0;

  std::string print_derivative_;

public:
  GradientStepEngine(MpiContext& comm, const xmlNodePtr cur);

  bool parseOptions(const xmlNodePtr cur);

  void allocateBuffers(const int slot_count, const int tunable_count);

  void addSample(const int slot_id,
                  const std::vector<FullValue>& log_deriv_samples,
                  const std::vector<FullValue>& energy_deriv_samples,
                  const std::vector<FullValue>& ham_deriv_samples,
                  ValueType sample_scale,
                  ValueType sample_weight);

  void close_sampling();

  std::tuple<ValueType, ValueType, ValueType> mpi_ratio_estimate(int historyLength,
                                                                 std::vector<ValueType>& weight_values,
                                                                 std::vector<ValueType>& dividendSamples,
                                                                 std::vector<ValueType>& divisorSamples);

  const std::vector<ValueType>& getMeanLogDerivative() const { return mean_log_derivative_; }

  void applyUpdate(RngInterface<FullReal>& rng);

  ValueType chooseStepSize(int i);

  void storeDerivativeRecord() { derivative_records_.push_back(mean_log_derivative_); }

  void initFromVariables(const optimize::OptimizableParams& optimizable_variables);

  void recordParamStep(std::vector<ValueType>& latest_params);

  void estimateFinalErrorBars(std::vector<ValueType>& weight_values,
                                        std::vector<ValueType>& dividendSamples,
                                        std::vector<ValueType>& divisorSamples);

  int getGradientStepCount() const { return gradient_step_count_; }

  ValueType getEnergyShift() const { return energy_shift_; }

  ValueType getMeanEnergy() const { return energy_mean_; }

  ValueType getSpreadMeasure() const { return energy_variance_; }

  ValueType getStdDev() const { return energy_std_dev_; }

  bool isOptimizingExcited() const { return optimizing_excited_state_; }

  int getFinalGradientStepCount() const { return final_gradient_step_count_; }

  void setLogDerivative(std::vector<ValueType>& injected_log_derivative) { mean_log_derivative_ = injected_log_derivative; }

  void setUpdatedParam(int index, ValueType value) { updated_params_[index] = value; }

  const HistoryRows& retrieveHybridParamDeltas() const { return hybrid_param_delta_rows_; }

  const std::vector<ValueType>& retrieveUpdatedParams() const { return updated_params_; }

  int retrieveStoreInterval() const { return store_interval_; }

  void restartStoreCycle() { store_cycle_pos_ = 0; }
};

}
#endif
