

#include "TrialWaveOptimizer.h"
#include "SpatialSets/Walkers/WalkerFileIO.h"
#include "CoreData/AttributeCollection.h"
#include "Transport/CollectiveOps.h"
#include "MCDrivers/WaveFnTuning/ParamObjective.h"
#include "MCDrivers/WaveFnTuning/ParamObjective.h"
#include "MCDrivers/WaveFnTuning/GradCheck.h"
#include "MCDrivers/VMC/VariationalBatched.h"
#include "MCDrivers/WaveFnTuning/KrylovSolver.h"
#include "Threading/ThreadQuery.hpp"
#include "MathKernels/DenseMatOps.h"
#include "EstimatorInputBundle.h"
#include "Transport/UniformAbortError.h"
#include "MathKernels/InvDetKernels.h"
#include "LinearStepSolver.h"
#include "MiscTools/ClockTracker.h"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <fstream>
#include <stdexcept>


namespace simlib
{
using DenseMatOps::matmul;


TrialWaveOptimizer::TrialWaveOptimizer(
    const ProjectInfo& project_info,
    MCDriverInput&& mc_driver_input,
    VariationalDriverInput&& vmc_driver_options,
    ReplicaConfigurations& wc,
    WalkerPool&& walker_ensemble,
    const RefList<RngInterface<FullReal>>& rng_handles,
    SampleStore& draw_total,
    MpiContext& comm)
    : MCDriverNew(
          project_info,
          std::move(mc_driver_input),
          nullptr,
          wc,
          std::move(walker_ensemble),
          rng_handles,
          "TrialWaveOptimizer::",
          comm,
          "TrialWaveOptimizer"),
      Max_cycles(1),
      allowed_diff(1e-4),
      ndiaglevels(3),
      diagLevelScale(2.0),
      maxParamStep(50),
      logdiginit(-16),
      bestDiag_i(-1.0),
      bestDiag_s(-1.0),
      diag_i_input(0.01),
      diag_s_input(1.00),
      recent_accepts(3),
      diag_s_base(4.0),
      natural_step(0.01),
      natural_reg(0.01),
      natural_tol(1e-6),
      MinStrategy("EnergyShiftOnly"),
      write_csv_matrices_(false),
      write_hdf_matrices_(false),
      matrix_files_ready_(false),
      params_fixed_(false),
      line_search_enabled_(false),
      setup_timer_(allocGlobalTimer("TrialWaveOptimizer::Initialize", timer_level_mid)),
      sampling_timer_(allocGlobalTimer("TrialWaveOptimizer::drawSamples", timer_level_mid)),
      matrix_build_timer_(allocGlobalTimer("TrialWaveOptimizer::build_ovl_ham_matrix", timer_level_mid)),
      overlap_invert_timer_(allocGlobalTimer("TrialWaveOptimizer::invert_ovlMat", timer_level_mid)),
      eigen_solve_timer_(allocGlobalTimer("TrialWaveOptimizer::Eigenvalue", timer_level_mid)),
      line_search_timer_(allocGlobalTimer("TrialWaveOptimizer::Line_Minimization", timer_level_mid)),
      cost_eval_timer_(allocGlobalTimer("TrialWaveOptimizer::ParamObjective", timer_level_mid)),
      natural_solver_timer_(allocGlobalTimer("TrialWaveOptimizer::StochasticReconfiguration", timer_level_mid)),
      trialWaveNode(NULL),
      variational_driver_input_(vmc_driver_options),
      draw_count_(draw_total)
{
  mc_driver_mode_.set(MC_OPTIMIZE, 1);
  m_input_set.add(MinStrategy, "MinStrategy");
  m_input_set.add(Max_cycles, "max_its");
  m_input_set.add(ndiaglevels, "ndiaglevels");
  m_input_set.add(diagLevelScale, "stabilizerscale");
  m_input_set.add(maxParamStep, "bigchange");
  m_input_set.add(logdiginit, "logdiginit");
  m_input_set.add(allowed_diff, "alloweddifference");
  m_input_set.add(diag_i_input, "shift_i");
  m_input_set.add(diag_s_input, "shift_s");
  m_input_set.add(natural_step, "natural_step");
  m_input_set.add(natural_reg, "natural_reg");
  m_input_set.add(natural_tol, "natural_tol");
}

TrialWaveOptimizer::~TrialWaveOptimizer() = default;

void TrialWaveOptimizer::gradient_start()
{
  run_log() << "entering gradient_start function" << std::endl;
  DescentBackendHandle handle(*gradientEngineObj);

  sampling_timer_.start();
  drawSamples();
  sampling_timer_.grid_end_value();

  run_log() << "<opt stage=\"setup\">" << std::endl;
  run_log() << "  <log>" << std::endl;

  objectiveFn->setOutputPrefix(get_output_stem());
  objectiveFn->setWaveFunctionElement(trialWaveNode);
  run_log() << "     Reading configurations from h5FileRoot " << std::endl;

  StopWatch t1;
  setup_timer_.start();
  objectiveFn->loadSampleConfigs("");
  objectiveFn->bindRandomGens(rng_handles_);
  objectiveFn->evaluateSampleStatistics(handle);

  setup_timer_.grid_end_value();
  run_log() << "  Execution time = " << std::setprecision(4) << t1.elapsed() << std::endl;
  run_log() << "  </log>" << std::endl;
  run_log() << R"(<opt stage="main" walker_list=")" << objectiveFn->getSampleCount() << "\">" << std::endl;
}

void TrialWaveOptimizer::grad_check_run()
{
  start();

  gradCheckEngineObj->run(*objectiveFn, get_output_stem());

  endOptimization();
}

void TrialWaveOptimizer::gradient_run()
{
  gradient_start();

  int gradient_updates_done = gradientEngineObj->getGradientStepCount();

  if (gradient_updates_done == 0)
    gradientEngineObj->initFromVariables(objectiveFn->getTunableParams());

  gradientEngineObj->storeDerivativeRecord();

  gradientEngineObj->applyUpdate(rng_handles_.front());

  std::vector<ValueType> updatedparams = gradientEngineObj->retrieveUpdatedParams();


  for (int i = 0; i < updatedparams.size(); i++)
  {
    objectiveFn->TunableAt(i) = std::real(updatedparams[i]);
  }

  endOptimization();
}

bool TrialWaveOptimizer::parseOptimizerNode(xmlNodePtr optimizer_node, const std::string& moveMode, bool h5DumpEnabled)
{
  m_input_set.put(optimizer_node);

  auto iter = OptimizerKindFromLabel.find(MinStrategy);
  if (iter == OptimizerKindFromLabel.end())
    throw std::runtime_error("Unknown MinStrategy!\n");
  optimizer_kind_ = OptimizerKindFromLabel.at(MinStrategy);

  if (optimizer_kind_ == OptimizerKind::GRADIENT_STEP && !gradientEngineObj)
    gradientEngineObj = std::make_unique<GradientStepEngine>(mpiContext, optimizer_node);

  if (diag_i_input <= 0.0)
    throw std::runtime_error("shift_i must be positive in TrialWaveOptimizer::put");
  if (diag_s_input <= 0.0)
    throw std::runtime_error("shift_s must be positive in TrialWaveOptimizer::put");

  if (optimizer_kind_ == OptimizerKind::SINGLE_SHIFT ||
      optimizer_kind_ == OptimizerKind::NATURAL_GRADIENT_CG)
    bestDiag_i = diag_i_input;
  if (bestDiag_s < 0.0)
    bestDiag_s = diag_s_input;

  xmlNodePtr section_node = optimizer_node;
  xmlNodePtr cur   = section_node->children;
  int pid          = CORE::GlobalMpiContext->rank();
  while (cur != NULL)
  {
    std::string cname((const char*)(cur->name));
    if (cname == "mcwalkerset")
    {
      walkerXmlNodes.push_back(cur);
    }
    cur = cur->next;
  }

  samplingEngine.reset(nullptr);

  MCDriverInput mc_driver_input_copy = mc_driver_input_;
  VariationalDriverInput sampling_input_copy = variational_driver_input_;
  mc_driver_input_copy.loadFromXmlNode(optimizer_node);
  sampling_input_copy.loadFromXmlNode(optimizer_node);


  samplingEngine =
      std::make_unique<VariationalBatched>(project_info_, std::move(mc_driver_input_copy), nullptr,
                                   std::move(sampling_input_copy), walker_store_ref_,
                                   WalkerPool(mpiContext.size(), mpiContext.rank(), walker_pool_.get_primary_electrons(),
                                                walker_pool_.get_primary_trial_wf(), walker_pool_.get_primary_hamiltonian()),
                                   rng_handles_, draw_count_, mpiContext);

  samplingEngine->setMoveScheme(moveMode[0] == 'p');


  auto ReuseOutputFlag = false;
  samplingEngine->beginRunRecord(get_output_stem(), hdf_file_root_, ReuseOutputFlag);
  samplingEngine->configureFromXml(section_node);

  samplingEngine->enable_sampling();

  auto& mc_driver_input = samplingEngine->getMCDriverInput();
  MCDriverNew::WalkerAllocation awc =
      computeWalkerAllocation(mpiContext, walker_store_ref_.getLiveWalkerCount(), mc_driver_input_.get_walker_budget(),
                              mc_driver_input_.get_rank_walker_count(), 1.0,
                              determineNumCohorts(mc_driver_input_.get_num_cohorts(), rng_handles_.size()));


  auto result_ok = true;
  objectiveFn = std::make_unique<ParamObjective>(walker_pool_.get_primary_electrons(), walker_pool_.get_primary_trial_wf(),
                                                       walker_pool_.get_primary_hamiltonian(), draw_count_,
                                                       awc.walkers_per_cohort, mpiContext);
  objectiveFn->setOutputTarget(&run_log());
  if (h5DumpEnabled)
    objectiveFn->h5DumpEnabled = true;
  result_ok = objectiveFn->put(section_node);

  return result_ok;
}

void TrialWaveOptimizer::endOptimization()
{
  if (objectiveFn->h5DumpEnabled)
    objectiveFn->writeParamReportH5();
  objectiveFn->writeParamReport();
}

void TrialWaveOptimizer::start()
{
  drawSamples();

  objectiveFn->setWaveFunctionElement(trialWaveNode);

  {
    run_log() << std::endl
              << "*****************************" << std::endl
              << "Compute parameter derivatives" << std::endl
              << "*****************************" << std::endl
              << std::endl;
    ScopedWallTimer relative_expr(setup_timer_);
    StopWatch deriv_stopwatch;
    objectiveFn->loadSampleConfigs("");
    objectiveFn->bindRandomGens(rng_handles_);
    NullBackendHandle handle;
    if (optimizer_kind_ == OptimizerKind::NATURAL_GRADIENT_CG)
      objectiveFn->evaluateSampleStatisticsSR(handle);
    else
      objectiveFn->evaluateSampleStatistics(handle);
    run_log() << "  Execution time (derivatives) = " << std::setprecision(4) << deriv_stopwatch.elapsed() << std::endl;
  }
}

void TrialWaveOptimizer::drawSamples()
{
  ScopedWallTimer relative_expr(sampling_timer_);
  run_log() << std::endl
            << "******************" << std::endl
            << "Generating samples" << std::endl
            << "******************" << std::endl
            << std::endl;
  draw_count_.zeroSampleCounter();

  StopWatch sample_stopwatch;
  samplingEngine->run();
  run_log() << "  Execution time (sampling) = " << std::setprecision(4) << sample_stopwatch.elapsed() << std::endl;

  hdf_file_root_ = get_output_stem();
  objectiveFn->setOutputPrefix(get_output_stem());
}

void TrialWaveOptimizer::run()
{
  if (write_csv_matrices_ && !matrix_files_ready_)
  {
    const int paramCount = objectiveFn->queryParamCount();
    const int N         = paramCount + 1;
    overlap_writer_.open_scalar_output(get_output_stem(), "ovl", N);
    hamiltonian_writer_.open_scalar_output(get_output_stem(), "ham", N);
    matrix_files_ready_ = true;
  }

  if (gradCheckRequested)
  {
    run_log() << "Doing gradient test run" << std::endl;
    grad_check_run();
  }
  else if (optimizer_kind_ == OptimizerKind::GRADIENT_STEP)
    gradient_run();
  else if (optimizer_kind_ == OptimizerKind::SINGLE_SHIFT)
    single_diag_run();
  else if (optimizer_kind_ == OptimizerKind::NATURAL_GRADIENT_CG)
    natural_grad_cg_run();
  else
    linear_method_run();
}

void TrialWaveOptimizer::linear_method_run()
{
  start();
  bool Feasible(true);
  int Cycle_count(0);
  const int paramCount = objectiveFn->queryParamCount();
  const int N         = paramCount + 1;
  std::vector<WorkFloatType> eigSolutionVec(N, 0);
  std::vector<WorkFloatType> basePoint(paramCount, 0);
  std::vector<WorkFloatType> lowCostParams(paramCount, 0);
  for (int i = 0; i < paramCount; i++)
    lowCostParams[i] = basePoint[i] = std::real(objectiveFn->TunableAt(i));
  stepdir.resize(paramCount, 0);
  anchorparams.resize(paramCount, 0);

  auto cost_along_dir = [this](WorkFloatType dl) {
    for (int i = 0; i < anchorparams.size(); i++)
      objectiveFn->TunableAt(i) = anchorparams[i] + dl * stepdir[i];
    auto effective_sample_fraction = objectiveFn->reweightSamples(false);
    line_minimizer_.lastCostValid = objectiveFn->isEffectiveSampleFractionOk(effective_sample_fraction);
    return objectiveFn->evaluateTotalCost();
  };

  LoopClock<> cycle_stopwatch;
  LoopGuard<> stop_control(clock_tracker, project_info_, "TrialWaveOptimizer",
                                       "optimization iteration", mpiContext);
  while (Cycle_count < Max_cycles)
  {
    if (stop_control.pollStopRequest(cycle_stopwatch, Cycle_count))
      break;

    cycle_stopwatch = LoopClock<>();
    TimedScope<LoopClock<>> cycle_guard(cycle_stopwatch);
    Cycle_count += 1;
    run_log() << "Iteration: " << Cycle_count << "/" << Max_cycles << std::endl;
    if (!IsCostUsable(Feasible))
      continue;
    WorkFloatType logdiagBase(logdiginit);
    for (int i = 0; i < paramCount; i++)
      objectiveFn->TunableAt(i) = basePoint[i];
    cost_eval_timer_.start();
    auto effective_sample_fraction = objectiveFn->reweightSamples(true);
    WorkFloatType prevCost(objectiveFn->evaluateTotalCost());
    cost_eval_timer_.grid_end_value();
    Feasible = objectiveFn->isEffectiveSampleFractionOk(effective_sample_fraction);
    if (!IsCostUsable(Feasible))
      continue;
    WorkFloatType trialCost(prevCost);
    WorkFloatType baseCost(prevCost);
    Table2D<WorkFloatType> LhsOperand(N, N);
    Table2D<WorkFloatType> RhsOperand(N, N);
    Table2D<WorkFloatType> S(N, N);
    objectiveFn->fillOverlapEnergyMatrices(RhsOperand, LhsOperand);
    S.copy(LhsOperand);
    bool do_invert(true);
    if (do_invert)
    {
      Table2D<WorkFloatType> InvertedLeft(LhsOperand);
      invert_square_matrix(InvertedLeft, false);
      LhsOperand = 0;
      matmul(InvertedLeft, RhsOperand, LhsOperand);
    }
    WorkFloatType offdiag_max(0);
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        offdiag_max = std::max(std::max(offdiag_max, std::abs(LhsOperand(i, j)) - std::abs(LhsOperand(i, i))),
                              std::abs(LhsOperand(i, j)) - std::abs(LhsOperand(j, j)));
    run_log() << "offdiag_max " << offdiag_max << std::endl;
    run_log() << "  logdiagBase " << logdiagBase << std::endl;
    run_log() << "  diagLevelScale " << diagLevelScale << std::endl;
    int rejectCount(0);
    bool anyStepAccepted(false);
    for (int stabilizer_step = 0; stabilizer_step < ndiaglevels; stabilizer_step++)
    {
      bool stepOk(true);
      for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
          RhsOperand(i, j) = LhsOperand(j, i);
      WorkFloatType XS(logdiagBase + diagLevelScale * (rejectCount + stabilizer_step));
      for (int i = 1; i < N; i++)
        RhsOperand(i, i) += std::exp(XS);
      run_log() << "  Using XS:" << XS << " " << rejectCount << " " << stabilizer_step << std::endl;
      {
        ScopedWallTimer relative_expr(eigen_solve_timer_);
        LinearStepSolver::getLowestSpectrumMode(RhsOperand, eigSolutionVec);
        line_minimizer_.StepScale = LinearStepSolver::queryNonlinearScale(eigSolutionVec, S, *objectiveFn);
      }
      WorkFloatType maxDirComponent(0);
      for (int i = 0; i < paramCount; i++)
        maxDirComponent = std::max(maxDirComponent, std::abs(eigSolutionVec[i + 1]));
      WorkFloatType line_ref_cost(baseCost);
      if (MinStrategy == "scale_multiplier")
      {
        if (std::abs(line_minimizer_.StepScale * maxDirComponent) > maxParamStep)
        {
          stepOk = false;
          run_log() << "  Failed Step. Magnitude of largest parameter change: " << std::abs(line_minimizer_.StepScale * maxDirComponent)
                    << std::endl;
          if (stabilizer_step == 0)
          {
            rejectCount++;
            stabilizer_step--;
          }
          else
            stabilizer_step = ndiaglevels;
        }
        for (int i = 0; i < paramCount; i++)
          objectiveFn->TunableAt(i) = basePoint[i] + line_minimizer_.StepScale * eigSolutionVec[i + 1];
      }
      else
      {
        if (paramCount > 0)
        {
          std::copy(basePoint.begin(), basePoint.begin() + paramCount, anchorparams.begin());
          std::copy(eigSolutionVec.begin() + 1, eigSolutionVec.begin() + 1 + paramCount, stepdir.begin());
        }
        line_minimizer_.TOL              = allowed_diff / maxDirComponent;
        line_minimizer_.TolIsAbsolute       = true;
        line_minimizer_.quarticStepCap = maxParamStep / maxDirComponent;
        line_minimizer_.StepScaleMax        = 0.5 * line_minimizer_.StepScale;
        line_search_timer_.start();
        if (MinStrategy == "quartic")
        {
          int grid_point_total(7);
          line_minimizer_.quadspacing         = line_minimizer_.stepfraction * line_minimizer_.StepScale;
          line_minimizer_.quarticStepCap = maxParamStep / maxDirComponent;
          Feasible                     = line_minimizer_.lineSearchGrid(cost_along_dir, grid_point_total, line_ref_cost);
        }
        else
          Feasible = line_minimizer_.lineSearchBracket(cost_along_dir);
        line_search_timer_.grid_end_value();
        WorkFloatType peakParamDelta = maxDirComponent * std::abs(line_minimizer_.StepScale);
        if (peakParamDelta > maxParamStep)
        {
          stepOk = false;
          rejectCount++;
          run_log() << "  Failed Step. Largest LM parameter change:" << peakParamDelta << std::endl;
          if (stabilizer_step == 0)
            stabilizer_step--;
          else
            stabilizer_step = ndiaglevels;
        }
        else
        {
          for (int i = 0; i < paramCount; i++)
            objectiveFn->TunableAt(i) = anchorparams[i] + line_minimizer_.StepScale * stepdir[i];
          run_log() << "  Good Step. Largest LM parameter change:" << peakParamDelta << std::endl;
        }
      }

      if (stepOk)
      {
        auto effective_sample_fraction = objectiveFn->reweightSamples(false);
        trialCost               = objectiveFn->evaluateTotalCost();
        run_log() << " OldCost: " << prevCost << " NewCost: " << trialCost << " NodeSpacing Cost:" << (trialCost - prevCost)
                  << std::endl;
        objectiveFn->logEstimates();
        Feasible = objectiveFn->isEffectiveSampleFractionOk(effective_sample_fraction);
        if (!IsCostUsable(Feasible))
        {
          stepOk = false;
          run_log() << "  Good Step, but cost function invalid" << std::endl;
          rejectCount++;
          if (stabilizer_step > 0)
            stabilizer_step = ndiaglevels;
          else
            stabilizer_step--;
        }
        if (trialCost < prevCost && stepOk)
        {
          for (int i = 0; i < paramCount; i++)
            lowCostParams[i] = std::real(objectiveFn->TunableAt(i));
          prevCost        = trialCost;
          anyStepAccepted = true;
          if (std::abs(trialCost - prevCost) < 1e-4)
          {
            rejectCount++;
            stabilizer_step = ndiaglevels;
            continue;
          }
        }
        else if (stabilizer_step > 0)
        {
          rejectCount++;
          stabilizer_step = ndiaglevels;
          continue;
        }
      }
      run_log().flush();
      if (rejectCount > 20)
        break;
    }

    if (anyStepAccepted)
    {
      run_log() << "Setting new Parameters" << std::endl;
      for (int i = 0; i < paramCount; i++)
        objectiveFn->TunableAt(i) = lowCostParams[i];
    }
    else
    {
      run_log() << "Reverting to old Parameters" << std::endl;
      for (int i = 0; i < paramCount; i++)
        objectiveFn->TunableAt(i) = basePoint[i];
    }
    run_log().flush();
  }

  endOptimization();
}

void TrialWaveOptimizer::configureFromXml(xmlNodePtr q)
{
  std::string moveMode("single_move");
  std::string WriteHdfReport("no");
  std::string WriteCsvMatrices("no");
  std::string WriteHdfMatrices("no");
  std::string KeepParamsFixed("no");
  std::string LineSearchSwitch("no");
  CoreAttributeSet attributeReader;
  attributeReader.add(moveMode, "move");
  attributeReader.add(WriteHdfReport, "hdf5");

  m_input_set.add(WriteCsvMatrices, "output_matrices_csv", {"no", "yes"});
  m_input_set.add(WriteHdfMatrices, "output_matrices_hdf", {"no", "yes"});
  m_input_set.add(KeepParamsFixed, "freeze_parameters", {"no", "yes"});
  m_input_set.add(LineSearchSwitch, "line_search", {"no", "yes"});

  m_input_set.add(eigen_method_, "eigensolver",
              {
                  "invert_tensor",
                  "general"
              });

  attributeReader.put(q);
  m_input_set.put(q);

  write_csv_matrices_ = (WriteCsvMatrices == "yes");
  write_hdf_matrices_ = (WriteHdfMatrices == "yes");
  params_fixed_      = (KeepParamsFixed == "yes");
  line_search_enabled_        = (LineSearchSwitch == "yes");


  if (params_fixed_)
  {
    run_log() << std::endl;
    run_warning() << "  The option 'freeze_parameters' is enabled.  Variational parameters will not be updated.  This "
                     "run will not perform variational parameter optimization!"
                  << std::endl;
    run_log() << std::endl;
  }


  gradCheckRequested = false;
  forEachChild(q, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "optimize")
    {
      const std::string att(readAttrString(xml_element_node, "method"));
      if (!att.empty() && att == "gradient_test")
      {
        GradCheckInput grad_check_config;
        grad_check_config.loadFromXmlNode(xml_element_node);
        if (!gradCheckEngineObj)
          gradCheckEngineObj = std::make_unique<GradCheck>(std::move(grad_check_config));
        gradCheckRequested = true;
        MinStrategy      = "gradient_test";
      }
      else
      {
        std::stringstream failure_report;
        run_log() << "Unknown or missing 'method' attribute in optimize tag: " << att << "\n";
        throw UniformAbortError(failure_report.str());
      }
    }
  });


  parseOptimizerNode(q, moveMode, WriteHdfReport == "yes");
}

void TrialWaveOptimizer::logSectionHeading(const std::string& heading)
{
  const std::string border(heading.size(), '*');
  run_log() << std::endl << border << std::endl << heading << std::endl << border << std::endl;
}

void TrialWaveOptimizer::single_diag_run()
{
  objectiveFn->setGradRequested(true);

  start();

  const int paramCount = objectiveFn->queryParamCount();

  const int N = paramCount + 1;

  std::vector<WorkFloatType> basePoint(paramCount, 0.0);

  for (int i = 0; i < paramCount; i++)
    basePoint.at(i) = std::real(objectiveFn->TunableAt(i));

  std::vector<WorkFloatType> updateVector;
  updateVector.assign(N, 0.0);

  const WorkFloatType initialCost = objectiveFn->evaluateTotalCost();

  Table2D<WorkFloatType> overlapMatrix(N, N);
  overlapMatrix = 0.0;
  Table2D<WorkFloatType> hamiltonianMatrix(N, N);
  hamiltonianMatrix = 0.0;
  Table2D<WorkFloatType> inverseOut(N, N);
  inverseOut = 0.0;
  Table2D<WorkFloatType> invBProduct(N, N);
  invBProduct = 0.0;

  h5io_store output_archive;

  {
    ScopedWallTimer relative_expr(matrix_build_timer_);
    StopWatch matrix_stopwatch;
    logSectionHeading("Building overlap and Hamiltonian matrices");

    objectiveFn->fillOverlapEnergyMatrices(hamiltonianMatrix, overlapMatrix);

    if (write_csv_matrices_)
    {
      overlap_writer_.output(overlapMatrix);
      hamiltonian_writer_.output(hamiltonianMatrix);
    }

    if (write_hdf_matrices_ && is_root_rank())
    {
      std::string h5outpath = get_output_stem() + ".linear_matrices.h5";
      output_archive.create(h5outpath, H5F_ACC_TRUNC);
      output_archive.write(overlapMatrix, "overlap");
      output_archive.write(hamiltonianMatrix, "Hamiltonian");
      output_archive.write(bestDiag_i, "bestDiag_i");
      output_archive.write(bestDiag_s, "bestDiag_s");
    }
    run_log() << "  Execution time (building matrices) = " << std::setprecision(4) << matrix_stopwatch.elapsed()
              << std::endl;
  }

  if (is_root_rank())
  {
    ScopedWallTimer relative_expr(eigen_solve_timer_);
    StopWatch eigen_stopwatch;
    logSectionHeading("Solving eigenvalue problem");

    inverseOut.copy(overlapMatrix);
    for (int i = 1; i < N; i++)
    {
      hamiltonianMatrix(i, i) += bestDiag_i;
      if (inverseOut(i, i) == 0)
        inverseOut(i, i) = bestDiag_i * bestDiag_s;
    }

    for (int i = 1; i < N; i++)
      for (int j = 1; j < N; j++)
        hamiltonianMatrix(i, j) += bestDiag_s * overlapMatrix(i, j);

    WorkFloatType minEigenvalue;
    if (eigen_method_ == "general")
    {
      run_log() << "  Using generalized eigenvalue solver (eig_generalized)" << std::endl;
      minEigenvalue = LinearStepSolver::getLowestSpectrumMode_Gen(hamiltonianMatrix, inverseOut, updateVector);
    }
    else if (eigen_method_ == "invert_tensor")
    {
      run_log() << "  Using inverse + regular eigenvalue solver (eig_general)" << std::endl;
      minEigenvalue = LinearStepSolver::getLowestSpectrumMode_Inv(hamiltonianMatrix, inverseOut, updateVector);
    }
    else if (!(eigen_method_ == "arpack")) {
      throw std::runtime_error("Unknown eigenvalue solver: " + eigen_method_);
    } else {
      run_log() << "ARPACK not compiled into this MCSIM executable" << std::endl;
      throw std::runtime_error("ARPACK not present (MC_USE_ARPACK not set)");
    }

    run_log() << "  Execution time (eigenvalue) = " << std::setprecision(4) << eigen_stopwatch.elapsed() << std::endl;

    auto lambda = LinearStepSolver::queryNonlinearScale(updateVector, overlapMatrix, *objectiveFn);

    if (write_hdf_matrices_)
    {
      output_archive.write(minEigenvalue, "lowest_eigenvalue");
      output_archive.write(updateVector, "scaled_eigenvector");
      output_archive.write(lambda, "non_linear_rescale");
      output_archive.close();
    }

    for (int i = 0; i < paramCount; i++)
      updateVector.at(i + 1) *= lambda;
  }
  mpiContext.broadcastFromRoot(updateVector);

  objectiveFn->setGradRequested(false);

  if (!params_fixed_)
  {
    for (int i = 0; i < paramCount; i++)
      objectiveFn->TunableAt(i) = basePoint.at(i) + updateVector.at(i + 1);
  }

  WorkFloatType peakDirComponent(0);
  int max_element = 0;
  for (int i = 0; i < paramCount; i++)
    if (std::abs(updateVector.at(i + 1)) > peakDirComponent)
    {
      peakDirComponent = std::abs(updateVector.at(i + 1));
      max_element   = i;
    }
  run_log() << std::endl
            << "Among totally " << paramCount << " optimized parameters, "
            << "largest LM parameter change : " << peakDirComponent << " at parameter " << max_element << std::endl;

  auto effective_sample_fraction  = objectiveFn->reweightSamples(false);
  const WorkFloatType trialCost = objectiveFn->evaluateTotalCost();


  run_log() << std::endl
            << "******************************************************************************" << std::endl
            << "Init Cost = " << std::scientific << std::right << std::setw(12) << std::setprecision(4) << initialCost
            << "    New Cost = " << std::scientific << std::right << std::setw(12) << std::setprecision(4) << trialCost
            << "  NodeSpacing Cost = " << std::scientific << std::right << std::setw(12) << std::setprecision(4)
            << trialCost - initialCost << std::endl
            << "******************************************************************************" << std::endl;

  if (!objectiveFn->isEffectiveSampleFractionOk(effective_sample_fraction) || simlib::isnan(trialCost))
  {
    run_log() << std::endl << "The new set of parameters is not valid. Revert to the old set!" << std::endl;
    for (int i = 0; i < paramCount; i++)
      objectiveFn->TunableAt(i) = basePoint.at(i);
    bestDiag_s = bestDiag_s * diag_s_base;
    if (recent_accepts[0] == true && recent_accepts[1] == false)
    {
      diag_s_base = std::sqrt(diag_s_base);
      run_log() << "Update diag_s_base to " << diag_s_base << std::endl;
    }
    recent_accepts <<= 1;
  }
  else
  {
    if (bestDiag_s > 1.0e-2)
      bestDiag_s = bestDiag_s / diag_s_base;
    run_log() << std::endl << "The new set of parameters is valid. Updating the trial wave function!" << std::endl;
    recent_accepts <<= 1;
    recent_accepts.set(0, true);
  }

  run_log() << std::endl
            << "*****************************************************************************" << std::endl
            << "Applying the update for shift_i = " << std::scientific << std::right << std::setw(12)
            << std::setprecision(4) << bestDiag_i << "     and shift_s = " << std::scientific << std::right
            << std::setw(12) << std::setprecision(4) << bestDiag_s << std::endl
            << "*****************************************************************************" << std::endl;

  endOptimization();
}

void TrialWaveOptimizer::natural_grad_cg_run()
{
  run_log() << std::endl
            << "*****************************************************************************" << std::endl
            << "                   Running Stochastic Reconfiguration                   " << std::endl
            << "*****************************************************************************" << std::endl;
  objectiveFn->setGradRequested(true);

  start();

  const int paramCount = objectiveFn->queryParamCount();

  const int N = paramCount + 1;

  std::vector<WorkFloatType> basePoint(paramCount, 0.0);

  for (int i = 0; i < paramCount; i++)
    basePoint.at(i) = std::real(objectiveFn->TunableAt(i));

  std::vector<WorkFloatType> updateVector;
  updateVector.assign(N, 0.0);

  const WorkFloatType initialCost = objectiveFn->evaluateTotalCost();

  std::vector<WorkFloatType> ham(N, 0);

  h5io_store output_archive;

  {
    ScopedWallTimer relative_expr(matrix_build_timer_);
    StopWatch matrix_stopwatch;
    run_log() << std::endl
              << "********************************************************" << std::endl
              << "Building <Psi_i/Psi_0 Psi_j/Psi_0> and <Psi_i/Psi_0 E_L>" << std::endl
              << "********************************************************" << std::endl;

    objectiveFn->buildEnergyVec(ham);

    {
      ScopedWallTimer relative_expr(natural_solver_timer_);
      StopWatch eigen_stopwatch;
      run_log() << std::endl
                << "*********************" << std::endl
                << "Solving linear system" << std::endl
                << "*********************" << std::endl;


      std::vector<WorkFloatType> step_update;
      std::vector<WorkFloatType> rhsVector(paramCount, 0);
      for (int i = 0; i < paramCount; i++)
        rhsVector[i] = -natural_step * ham[i + 1];
      KrylovSolver cg(natural_tol, natural_reg);
      int krylov_steps = cg.run(*objectiveFn, rhsVector, step_update);
      run_log() << "Solved iterative krylov in " << krylov_steps << " krylov_steps" << std::endl;
      for (int i = 0; i < paramCount; i++)
        updateVector[i + 1] = step_update[i];
      line_minimizer_.StepScale = cg.queryNonlinearScale(*objectiveFn);
    }
  }

  if (line_search_enabled_)
  {
    objectiveFn->setGradRequested(false);

    stepdir.resize(paramCount, 0);
    anchorparams.resize(paramCount, 0);

    auto cost_along_dir = [this](WorkFloatType dl) {
      for (int i = 0; i < anchorparams.size(); i++)
        objectiveFn->TunableAt(i) = anchorparams[i] + dl * stepdir[i];
      auto effective_sample_fraction = objectiveFn->reweightSamples(false);
      line_minimizer_.lastCostValid = objectiveFn->isEffectiveSampleFractionOk(effective_sample_fraction);
      return objectiveFn->evaluateTotalCost();
    };

    for (int i = 0; i < paramCount; i++)
      anchorparams[i] = basePoint[i];
    for (int i = 0; i < paramCount; i++)
      stepdir[i] = updateVector[i + 1];

    WorkFloatType maxDirComponent(0);
    for (int i = 0; i < paramCount; i++)
      maxDirComponent = std::max(maxDirComponent, std::abs(updateVector[i + 1]));

    line_minimizer_.TOL              = allowed_diff / maxDirComponent;
    line_minimizer_.TolIsAbsolute       = true;
    line_minimizer_.quarticStepCap = maxParamStep / maxDirComponent;
    line_minimizer_.StepScaleMax        = 0.5 * line_minimizer_.StepScale;
    bool Feasible                = true;
    {
      ScopedWallTimer relative_expr(line_search_timer_);
      Feasible = line_minimizer_.lineSearchBracket(cost_along_dir);
    }

    if (Feasible || (!Feasible && std::abs(line_minimizer_.StepScale) > 0.0))
    {
      for (int i = 0; i < paramCount; i++)
        objectiveFn->TunableAt(i) = anchorparams[i] + line_minimizer_.StepScale * stepdir[i];
    }
    else
    {
      for (int i = 0; i < paramCount; i++)
        objectiveFn->TunableAt(i) = basePoint.at(i) + line_minimizer_.StepScale * updateVector.at(i + 1);
    }
  }
  else
  {
    for (int i = 0; i < paramCount; i++)
      objectiveFn->TunableAt(i) = basePoint.at(i) + line_minimizer_.StepScale * updateVector.at(i + 1);
  }

  run_log() << std::endl << "The new set of parameters is valid. Updating the trial wave function!" << std::endl;
  recent_accepts <<= 1;
  recent_accepts.set(0, true);

  run_log() << std::endl
            << "*****************************************************************************" << std::endl
            << "Applying the update for shift_i = " << std::scientific << std::right << std::setw(12)
            << std::setprecision(4) << bestDiag_i << "     and shift_s = " << std::scientific << std::right
            << std::setw(12) << std::setprecision(4) << bestDiag_s << std::endl
            << "*****************************************************************************" << std::endl;

  endOptimization();

}

}
