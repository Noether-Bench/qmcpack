


#include "MCDriverFactory.h"
#include <queue>
#include "MCDrivers/Population/WalkerPool.h"
#include "MiscTools/mc_run_state.h"
#include "MCWaveFunctions/PsiPool.h"
#include "MCHamiltonians/HamiltonianRegistry.h"
#include "MCWaveFunctions/TrialWF.h"
#include "WavefunctionHamiltonianPairReader.h"
#include "VMC/VariationalDriverInput.h"
#include "VMC/VariationalBatched.h"
#include "DMC/DiffusionDriverInput.h"
#include "DMC/DiffusionBatched.h"
#include "MCDrivers/WaveFnTuning/TrialWaveOptimizer.h"
#include "CoreData/AttributeCollection.h"
#include "CoreData/XmlParamTable.h"
#include "Measurements/EstimatorInputBundle.h"
#include "Measurements/EstimatorHubBlocked.h"
#include "Transport/UniformAbortError.h"
#include "RngManager.h"

namespace simlib
{
namespace
{
void validateMultiWalkerVMCOptions(const MCDriverInput& mc_input, const VariationalDriverInput& vmc_options, bool spinor_mode)
{
  if (mc_input.get_move_scheme() != "allp")
    return;
  if (vmc_options.get_use_log_grad())
    throw UniformAbortError("VariationalBatched all-particle moves do not support drift.");
  if (mc_input.hasSerializedWalkers())
    throw UniformAbortError("VariationalBatched all-particle moves do not support serialized cohort walkers.");
  if (spinor_mode)
    throw UniformAbortError("VariationalBatched all-particle moves support position coordinates only.");
}

void printInputSectionBanner(const std::string& driver_name)
{
  run_summary() << "\n========================================"
                   "\n  Reading "
                << driver_name
                << " driver XML input section"
                   "\n========================================"
                << std::endl;
}
}

MCDriverFactory::MCDriverFactory(const ProjectInfo& project_info) : project_info_(project_info) {}

void MCDriverFactory::validateMultiWalkerMoveMode(MCRunType run_kind, const std::string& move_scheme)
{
  const bool multi_walker_run = run_kind == MCRunType::VARIATIONAL_BATCH || run_kind == MCRunType::DIFFUSION_BATCH ||
      run_kind == MCRunType::LINEAR_METHOD_BATCH;
  if (!multi_walker_run)
    return;
  if (move_scheme != "single_move" && move_scheme != "allp")
    throw UniformAbortError("Unknown move mode. Feasible modes are: single_move, allp.");
  if (move_scheme == "allp" && run_kind != MCRunType::VARIATIONAL_BATCH)
    throw UniformAbortError("All-particle moves are supported only by batched VMC.");
}

MCDriverFactory::DriverSpec MCDriverFactory::parseDriverSection(xmlNodePtr cur) const
{
  DriverSpec das;
  std::string sectionName(xmlStrToChars(cur->name));
  std::string move_scheme("single_move");
  std::string mc_mode;
  std::string append_option("no");
  std::string profiling_option("no");
  CoreAttributeSet xml_option_set;
  xml_option_set.add(mc_mode, "method",
              {"", "vmc", "vmc_batch", "dmc", "dmc_batch", "csvmc", "rmc", "linear", "linear_batch", "wftest"});
  xml_option_set.add(move_scheme, "move");
  xml_option_set.add(append_option, "append");
  xml_option_set.add(profiling_option, "profiling");
  xml_option_set.add(das.traces_option, "diagonal_sum");
  xml_option_set.add(das.walker_log_option, "walkerlog");
  xml_option_set.put(cur);
  das.append_mode       = (append_option == "yes");
  das.profiling_enabled = (profiling_option == "yes");
  das.task_flags[PARTICLE_MOVE_MODE] = (move_scheme == "single_move");
  summaryChannel.flush();
  logChannel.flush();

  if (sectionName != "mc_stage")
    mc_mode = sectionName;

  const int mode_length = mc_mode.size();

  using DV = ProjectInfo::DriverMode;
  switch (project_info_.activeDriverVersion())
  {
  case DV::MULTI_WALKER:
    if (mc_mode.find("vmc") < mode_length)
      das.selected_run_kind = MCRunType::VARIATIONAL_BATCH;
    else if (mc_mode.find("dmc") < mode_length)
      das.selected_run_kind = MCRunType::DIFFUSION_BATCH;
    else if (mc_mode.find("linear") < mode_length)
      das.selected_run_kind = MCRunType::LINEAR_METHOD_BATCH;
    else
      throw UniformAbortError("WalkerMC mode unknown. Feasible modes for batched drivers are : vmc, dmc, linear.");
    break;
  case DV::SEQUENTIAL:
    throw UniformAbortError("Only the batched drivers are available. Set driver_mode to batched.");
  }
  validateMultiWalkerMoveMode(das.selected_run_kind, move_scheme);
  return das;
}

std::unique_ptr<MCDriverInterface> MCDriverFactory::createMCDriver(xmlNodePtr cur,
                                                                      DriverSpec& das,
                                                                      const std::optional<EstimatorHubSpec>& emi,
                                                                      WalkerPopulation& mc_system,
                                                                      ParticleSystemPool& particle_set_registry,
                                                                      PsiPool& wavefunction_registry,
                                                                      HamiltonianRegistry& hamiltonian_registry,
                                                                      MpiContext& comm) const
{
  std::unique_ptr<MCDriverInterface> created_driver;

  auto lookupWaveFunction = [&wavefunction_registry](const std::string& name) -> TrialWF& {
    if (auto optional_wave_function = wavefunction_registry.lookupTrialState(name); optional_wave_function)
      return *optional_wave_function;
    else if (name.empty())
      throw UniformAbortError("Failed to find a wavefunction! Please specify the name of wavefunction using a "
                                    "mcsystem node in the driver input.");
    else
      throw UniformAbortError("Failed to find the wavefunction named \"" + name + "\"!");
  };

  auto pickHam = [&hamiltonian_registry](const std::string& name) -> MCHamiltonian& {
    if (auto found_hamiltonian = hamiltonian_registry.pickHamiltonian(name); found_hamiltonian)
      return *found_hamiltonian;
    else if (name.empty())
      throw UniformAbortError("Failed to find a Hamiltonian! Please specify the name of Hamiltonian using a "
                                    "mcsystem node in the driver input.");
    else
      throw UniformAbortError("Failed to find the Hamiltonian named \"" + name + "\"!");
  };

  {
    auto wave_ham_name_pair = WavefunctionHamiltonianPairReader::readAtMostOnePair(cur);
    auto& primaryWaveFunction = lookupWaveFunction(wave_ham_name_pair ? wave_ham_name_pair->first : "");
    auto& primaryHamiltonian = pickHam(wave_ham_name_pair ? wave_ham_name_pair->second : "");

    auto buildEstimatorManager =
        [&](const std::optional<EstimatorHubSpec>& global_estimator_input,
            const std::optional<EstimatorHubSpec>& driver_estimator_input) -> OwnedPtr<EstimatorHubBlocked> {
      auto buildEstimatorInput = [](auto& global_estimator_input, auto& local_estimator_input) -> EstimatorHubSpec {
        if (global_estimator_input.has_value() && local_estimator_input.has_value())
          return {global_estimator_input.value(), local_estimator_input.value()};
        else if (global_estimator_input.has_value())
          return {global_estimator_input.value()};
        else if (local_estimator_input.has_value())
          return {local_estimator_input.value()};
        else
          return {};
      };

      auto constructed_estimators = std::make_unique<EstimatorHubBlocked>(primaryHamiltonian, comm);
      constructed_estimators->assembleEstimators(buildEstimatorInput(global_estimator_input, driver_estimator_input), mc_system, primaryWaveFunction,
                                             primaryHamiltonian, particle_set_registry.getSystemMap());
      return constructed_estimators;
    };

    if (das.selected_run_kind == MCRunType::VARIATIONAL_BATCH)
    {
      printInputSectionBanner("VMC");

      MCDriverInput mc_driver_input;
      VariationalDriverInput vmc_driver_options;
      try
      {
        mc_driver_input.loadFromXmlNode(cur);
        vmc_driver_options.loadFromXmlNode(cur);
        validateMultiWalkerVMCOptions(mc_driver_input, vmc_driver_options, mc_system.usesSpinor());
      }
      catch (const std::exception& e)
      {
        throw UniformAbortError(e.what());
      }

      created_driver =
          std::make_unique<VariationalBatched>(project_info_, std::move(mc_driver_input),
                                       buildEstimatorManager(emi, mc_driver_input.get_estimator_settings()),
                                       std::move(vmc_driver_options), mc_system,
                                       WalkerPool(comm.size(), comm.rank(), mc_system, primaryWaveFunction, primaryHamiltonian),
                                       RngManager::getChildRngRefs(), mc_system.viewSampleStack(), comm);

      created_driver->setMoveScheme(das.task_flags[PARTICLE_MOVE_MODE]);
    }
    else if (das.selected_run_kind == MCRunType::DIFFUSION_BATCH)
    {
      printInputSectionBanner("DMC");

      MCDriverInput mc_driver_input;
      DiffusionDriverInput dmc_driver_options;
      try
      {
        mc_driver_input.loadFromXmlNode(cur);
        dmc_driver_options.loadFromXmlNode(cur);
      }
      catch (const std::exception& e)
      {
        throw UniformAbortError(e.what());
      }

      if (dmc_driver_options.get_potential_diffusion_enabled())
      {
        if (mc_system.usesSpinor())
          throw UniformAbortError("L2 diffusion is not supported for spinor particle sets.");
        if (!primaryHamiltonian.has_potential_diffusion())
          throw UniformAbortError("L2 diffusion was requested, but the Hamiltonian has no L2 potential.");
      }

      created_driver =
          std::make_unique<DiffusionBatched>(project_info_, std::move(mc_driver_input),
                                       buildEstimatorManager(emi, mc_driver_input.get_estimator_settings()),
                                       std::move(dmc_driver_options), mc_system,
                                       WalkerPool(comm.size(), comm.rank(), mc_system, primaryWaveFunction, primaryHamiltonian),
                                       RngManager::getChildRngRefs(), comm);
    }
    else if (das.selected_run_kind == MCRunType::LINEAR_METHOD_BATCH)
    {
      printInputSectionBanner("WaveFnTuning");

      MCDriverInput mc_driver_input;
      VariationalDriverInput vmc_driver_options;
      try
      {
        mc_driver_input.loadFromXmlNode(cur);
        vmc_driver_options.loadFromXmlNode(cur);
      }
      catch (const std::exception& e)
      {
        throw UniformAbortError(e.what());
      }

      if (mc_driver_input.get_estimator_settings())
        run_warning() << "The batched wavefunction optimization driver ignores local estimator input.";
      if (emi)
        run_warning() << "The batched wavefunction optimization driver ignores global estimator input.";

      auto opt = std::make_unique<TrialWaveOptimizer>(project_info_, std::move(mc_driver_input),
                                                                       std::move(vmc_driver_options), mc_system,
                                                                       WalkerPool(comm.size(), comm.rank(),
                                                                                    mc_system, primaryWaveFunction, primaryHamiltonian),
                                                                       RngManager::getChildRngRefs(),
                                                                       mc_system.viewSampleStack(), comm);
      opt->setWaveFunctionElement(wavefunction_registry.getPsiNode("old_phase"));
      created_driver = std::move(opt);
    }
    else
    {
      RUN_ABORT("Unhandled run type: " << static_cast<int>(das.selected_run_kind));
    }
  }

  summaryChannel.flush();
  logChannel.flush();
  bool traces_enabled = das.traces_option == "yes";
  created_driver->enableTraces(traces_enabled);

  bool walker_log_enabled = das.walker_log_option == "yes" ||
      (das.walker_log_option == "none" &&
       (das.selected_run_kind == MCRunType::VARIATIONAL_BATCH || das.selected_run_kind == MCRunType::DIFFUSION_BATCH));
  created_driver->enableWalkerLogs(walker_log_enabled);

  return created_driver;
}

}
