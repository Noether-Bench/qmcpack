

#ifndef SIMLIB_TRIALWAVEOPTIMIZER_H
#define SIMLIB_TRIALWAVEOPTIMIZER_H

#include "MCDrivers/MCDriverNew.h"
#include "MCDrivers/MCDriverInput.h"
#include "MCDrivers/VMC/VariationalDriverInput.h"
#include "LineMinimizer.h"
#include "MCDrivers/WaveFnTuning/GradientStepEngine.h"
#include "MCDrivers/WaveFnTuning/OptimizerKinds.h"
#include "MatrixFileWriter.h"

namespace simlib
{


class ParamObjective;
class VariationalBatched;
class GradCheck;
namespace test_hooks
{
class TrialWaveOptimizerInputTest;
}


class TrialWaveOptimizer : public MCDriverNew
{
public:
  TrialWaveOptimizer(const ProjectInfo& project_info,
                                      MCDriverInput&& mc_driver_input,
                                      VariationalDriverInput&& vmc_driver_options,
                                      ReplicaConfigurations& wc,
                                      WalkerPool&& walker_ensemble,
                                      const RefList<RngInterface<FullReal>>& rng_handles,
                                      SampleStore& draw_total,
                                      MpiContext& comm);

  ~TrialWaveOptimizer() override;

  MCRunType getRunKind() override { return MCRunType::LINEAR_METHOD; }

  void setWaveFunctionElement(xmlNodePtr cur) { trialWaveNode = cur; }

  void run() override;
  void configureFromXml(xmlNodePtr cur) override;
  bool parseOptimizerNode(xmlNodePtr cur, const std::string& moveMode, bool h5DumpEnabled);

  void start();

  using ValueType = MCTraits::ValueType;
  void gradient_start();


  void endOptimization();

  void drawSamples();


private:
  friend class test_hooks::TrialWaveOptimizerInputTest;

  LineMinimizer<WorkFloatType> line_minimizer_;

  inline bool IsCostUsable(bool valid)
  {
    if (!valid)
      run_log() << " Cost Function is Invalid. If this frequently, try reducing the step size of the line minimization "
                   "or reduce the number of cycles. "
                << std::endl;
    return valid;
  }

  static void logSectionHeading(const std::string& heading);

  void single_diag_run();

  void natural_grad_cg_run();

  void gradient_run();

  void linear_method_run();


  void grad_check_run();

  std::unique_ptr<GradCheck> gradCheckEngineObj;


  std::unique_ptr<GradientStepEngine> gradientEngineObj;


  std::vector<WorkFloatType> stepdir, anchorparams;

  int Max_cycles;

  WorkFloatType allowed_diff;

  std::string eigen_method_;

  int ndiaglevels;
  WorkFloatType diagLevelScale, maxParamStep, logdiginit;
  WorkFloatType bestDiag_i;
  WorkFloatType bestDiag_s;
  WorkFloatType diag_i_input, diag_s_input;
  std::bitset<2> recent_accepts;
  WorkFloatType diag_s_base;
  WorkFloatType natural_step;
  WorkFloatType natural_reg;
  WorkFloatType natural_tol;

  std::string MinStrategy;
  OptimizerKind optimizer_kind_ = OptimizerKind::NO_OPTIMIZER;

  bool gradCheckRequested;

  bool write_csv_matrices_;

  bool write_hdf_matrices_;

  bool matrix_files_ready_;

  MatrixFileWriter hamiltonian_writer_;
  MatrixFileWriter overlap_writer_;

  bool params_fixed_;

  bool line_search_enabled_;

  WallTimer& setup_timer_;
  WallTimer& sampling_timer_;
  WallTimer& matrix_build_timer_;
  WallTimer& overlap_invert_timer_;
  WallTimer& eigen_solve_timer_;
  WallTimer& line_search_timer_;
  WallTimer& cost_eval_timer_;
  WallTimer& natural_solver_timer_;

  xmlNodePtr trialWaveNode;

  XmlParamTable m_input_set;

  std::unique_ptr<ParamObjective> objectiveFn;

  std::unique_ptr<VariationalBatched> samplingEngine;

  VariationalDriverInput variational_driver_input_;
  SampleStore& draw_count_;

  const std::optional<EstimatorHubSpec> global_estimator_input_;
};
}
#endif
