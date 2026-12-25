

#include "FixedNodeBranch.h"
#include <numeric>
#include "CoreData/FileSuffix.h"
#include "MiscTools/DefaultRng.h"
#include "type_traits/template_kinds.hpp"
#include "Transport/UniformAbortError.h"
#include "CPU/math.hpp"

namespace simlib
{
using WP = WalkerSlots::SlotIndex;

enum
{
  RECONFIG_OPT,
  OPTION_MAX
};

FixedNodeBranch::FixedNodeBranch(WorkFloatType tau, WorkFloatType population_gain, DiffusionRefEnergyScheme reference_update_policy)
    : EquilibrationStepsLeft(0),
      TrialEnergyStepsLeft(0),
      inputNode(NULL),
      energy_average_tracker(reference_update_policy, std::max(1, static_cast<int>(1.0 / (population_gain * tau))))
{
  ModeFlags.set(B_DIFFUSION_STAGE, 0);
  ModeFlags.set(B_BRANCHING, 1);
  ModeFlags.set(B_USE_EFFECTIVE_TAU, 1);
  ModeFlags.set(B_RESET_HISTORY, 0);
  ModeFlags.set(B_DISCARD_WALKERS, 0);
  realSlots.fill(1.0);
  realSlots[BRANCH_PARAM::TAU]         = tau;
  realSlots[BRANCH_PARAM::EFFECTIVE_TAU]      = tau;
  realSlots[BRANCH_PARAM::POPULATION_GAIN]    = population_gain;
  realSlots[BRANCH_PARAM::DEVIATION_BOUND] = 10;
  SqDispAccepted(1.0e-10);
  SqDispProposed(1.0e-10);
  intSlots[B_EQUILIBRATION_STEPS]          = 200;
  intSlots[B_ENERGY_UPDATE_PERIOD] = 1;
  intSlots[B_TARGET_POPULATION]        = 0;
  intSlots[B_SERIES_INDEX]              = -1;
  optionValues.resize(OPTION_MAX, "no");
  branch_taper_scheme = "classic";
  bindInputParameters();
}

FixedNodeBranch::~FixedNodeBranch() = default;

int FixedNodeBranch::initBranchState(const WalkerPool& walker_ensemble,
                         FullReal ene,
                         FullReal var,
                         PopulationMode population_mode,
                         bool discard_walkers)
{
  run_log() << "  BEGIN_BLOCK ALL OVER " << std::endl;
  ModeFlags.set(B_BRANCHING, population_mode == PopulationMode::Branching);
  ModeFlags.set(B_DISCARD_WALKERS, discard_walkers);

  ModeFlags.set(B_DIFFUSION, 1);
  ModeFlags.set(B_DIFFUSION_STAGE, intSlots[B_EQUILIBRATION_STEPS] == 0);
  realSlots[BRANCH_PARAM::TRIAL_ENERGY] = ene;
  realSlots[BRANCH_PARAM::REF_ENERGY]   = ene;
  realSlots[BRANCH_PARAM::REF_VARIANCE] = var;
  realSlots[BRANCH_PARAM::EFFECTIVE_TAU] = realSlots[BRANCH_PARAM::TAU] * SqDispAccepted.result() / SqDispProposed.result();
  computeBranchTaper(realSlots[BRANCH_PARAM::REF_VARIANCE], realSlots[BRANCH_PARAM::DEVIATION_BOUND], 50, walker_ensemble.get_primary_electrons().particleCount());

  int current_global_walkers = walker_ensemble.get_global_population();
  if (intSlots[B_TARGET_POPULATION] == 0)
    intSlots[B_TARGET_POPULATION] = current_global_walkers;

  run_log() << "  WalkerMC counter             = " << intSlots[B_SERIES_INDEX] << std::endl;
  run_log() << "  time sample_step               = " << realSlots[BRANCH_PARAM::TAU] << std::endl;
  run_log() << "  effective time sample_step     = " << realSlots[BRANCH_PARAM::EFFECTIVE_TAU] << std::endl;
  run_log() << "  trial energy_unit_set            = " << realSlots[BRANCH_PARAM::TRIAL_ENERGY] << std::endl;
  run_log() << "  reference energy_unit_set        = " << realSlots[BRANCH_PARAM::REF_ENERGY] << std::endl;
  run_log() << "  reference sample_variance      = " << realSlots[BRANCH_PARAM::REF_VARIANCE] << std::endl;
  run_log() << "  Feedback                = " << realSlots[BRANCH_PARAM::POPULATION_GAIN] << std::endl;
  run_log() << "  target walker_list          = " << intSlots[B_TARGET_POPULATION] << std::endl;
  run_log() << "  branching cutoff scheme = " << branch_taper_scheme << std::endl;
  run_log() << "  branching cutoff, max      = " << realSlots[BRANCH_PARAM::BRANCH_THRESHOLD] << " " << realSlots[BRANCH_PARAM::BRANCH_LIMIT]
            << std::endl;
  run_log() << "  WalkerMC Status (ModeFlags) = " << ModeFlags << std::endl;

  return int(round(double(intSlots[B_TARGET_POPULATION]) / double(current_global_walkers)));
}

void FixedNodeBranch::reportBranchState() const
{
  std::ostringstream o;
  if (!(ModeFlags[B_REPTATION])) {
    o << "====================================================";
    o << "\n  End of a DMC section";
    o << "\n    WalkerMC counter                   = " << intSlots[B_SERIES_INDEX];
    o << "\n    time sample_step                     = " << realSlots[BRANCH_PARAM::TAU];
    o << "\n    effective time sample_step           = " << realSlots[BRANCH_PARAM::EFFECTIVE_TAU];
    o << "\n    trial energy_unit_set                  = " << realSlots[BRANCH_PARAM::TRIAL_ENERGY];
    o << "\n    reference energy_unit_set              = " << realSlots[BRANCH_PARAM::REF_ENERGY];
    o << "\n    reference sample_variance            = " << realSlots[BRANCH_PARAM::REF_VARIANCE];
    o << "\n    target walker_list                = " << intSlots[B_TARGET_POPULATION];
    o << "\n    branching min_spacing                 = " << realSlots[BRANCH_PARAM::BRANCH_THRESHOLD] << " " << realSlots[BRANCH_PARAM::BRANCH_LIMIT];
    o << "\n    Feedback                      = " << realSlots[BRANCH_PARAM::POPULATION_GAIN];
    o << "\n    WalkerMC Status (ModeFlags)       = " << ModeFlags;
    o << "\n====================================================";
  } else {
    o << "====================================================";
    o << "\n  End of a RMC section";
    o << "\n    WalkerMC counter                   = " << intSlots[B_SERIES_INDEX];
    o << "\n    time sample_step                     = " << realSlots[BRANCH_PARAM::TAU];
    o << "\n    effective time sample_step           = " << realSlots[BRANCH_PARAM::EFFECTIVE_TAU];
    o << "\n    reference energy_unit_set              = " << realSlots[BRANCH_PARAM::REF_ENERGY];
    o << "\n    reference sample_variance            = " << realSlots[BRANCH_PARAM::REF_VARIANCE];
    o << "\n    cutoff energy_unit_set                 = " << realSlots[BRANCH_PARAM::BRANCH_THRESHOLD] << " " << realSlots[BRANCH_PARAM::BRANCH_LIMIT];
    o << "\n    WalkerMC Status (ModeFlags)       = " << ModeFlags;
    o << "\n====================================================";
  }
  run_log() << o.str() << std::endl;
}

bool FixedNodeBranch::put(xmlNodePtr cur)
{
  inputNode = cur;
  m_input_set.put(cur);
  EquilibrationStepsLeft       = intSlots[B_EQUILIBRATION_STEPS];
  TrialEnergyStepsLeft = intSlots[B_ENERGY_UPDATE_PERIOD];
  return true;
}

void FixedNodeBranch::computeBranchTaper(FullReal sample_variance,
                                FullReal targetDeviation,
                                FullReal maxDeviation,
                                int NumElec)
{
  if (branch_taper_scheme == "DRV")
  {
    realSlots[BRANCH_PARAM::BRANCH_THRESHOLD] = 2.0 / std::sqrt(realSlots[BRANCH_PARAM::TAU]);
  }
  else if (branch_taper_scheme == "ZSGMA")
  {
    if (NumElec > 0)
      realSlots[BRANCH_PARAM::BRANCH_THRESHOLD] = 0.2 * std::sqrt(NumElec / realSlots[BRANCH_PARAM::TAU]);
  }
  else if (branch_taper_scheme == "YL")
  {
    realSlots[BRANCH_PARAM::BRANCH_THRESHOLD] = std::sqrt(sample_variance) * std::min(targetDeviation, std::sqrt(1.0 / realSlots[BRANCH_PARAM::TAU]));
  }
  else if (branch_taper_scheme == "classic")
  {
    realSlots[BRANCH_PARAM::BRANCH_THRESHOLD] = std::min(std::max(sample_variance * targetDeviation, maxDeviation), 2.5 / realSlots[BRANCH_PARAM::TAU]);
  }
  else
    RUN_ABORT("FixedNodeBranch::computeBranchTaper unknown branching cutoff scheme " + branch_taper_scheme);

  realSlots[BRANCH_PARAM::BRANCH_LIMIT]    = realSlots[BRANCH_PARAM::BRANCH_THRESHOLD] * 1.5;
  realSlots[BRANCH_PARAM::BRANCH_TAPER_SLOPE] = 1.0 / (realSlots[BRANCH_PARAM::BRANCH_LIMIT] - realSlots[BRANCH_PARAM::BRANCH_THRESHOLD]);
}

void FixedNodeBranch::bindInputParameters()
{
  m_input_set.add(intSlots[B_EQUILIBRATION_STEPS], "equilibrationSteps");
  m_input_set.add(intSlots[B_EQUILIBRATION_STEPS], "equilibrationsteps");
  m_input_set.add(intSlots[B_ENERGY_UPDATE_PERIOD], "energyUpdateInterval");
  m_input_set.add(intSlots[B_TARGET_POPULATION], "targetWalkers");
  m_input_set.add(intSlots[B_TARGET_POPULATION], "targetwalkers");
  m_input_set.add(intSlots[B_TARGET_POPULATION], "target_walkers");
  m_input_set.add(realSlots[BRANCH_PARAM::REF_ENERGY], "refEnergy");
  m_input_set.add(realSlots[BRANCH_PARAM::REF_ENERGY], "ref_energy");
  m_input_set.add(realSlots[BRANCH_PARAM::REF_ENERGY], "en_ref");
  m_input_set.add(realSlots[BRANCH_PARAM::TAU], "tau");
  m_input_set.add(realSlots[BRANCH_PARAM::TAU], "diffusion_dt");
  m_input_set.add(realSlots[BRANCH_PARAM::TAU], "timeStep");
  m_input_set.add(realSlots[BRANCH_PARAM::TAU], "TimeStep");
  m_input_set.add(realSlots[BRANCH_PARAM::DEVIATION_BOUND], "sigmaBound");
  m_input_set.add(optionValues[RECONFIG_OPT], "warmupByReconfiguration");
  m_input_set.add(branch_taper_scheme, "branch_taper_scheme");
}

void FixedNodeBranch::refreshAfterBranching(const EnsembleStatsData<FullReal>& walker_ensemble_stats, int NumElec)
{
  const FullReal ensemble_weight = walker_ensemble_stats.BranchWeight;
  if (intSlots[B_TARGET_POPULATION] <= 0 || !simlib::isfinite(ensemble_weight) || ensemble_weight <= 0)
    throw UniformAbortError("FixedNodeBranch: target and total population weight must be finite and positive.");
  const auto logTarget = std::log(static_cast<FullReal>(intSlots[B_TARGET_POPULATION]));
  realSlots[BRANCH_PARAM::LIVE_ENERGY] = walker_ensemble_stats.MeanEnergy;

  SqDispAccepted(walker_ensemble_stats.SqDispAccepted);
  SqDispProposed(walker_ensemble_stats.SqDispProposed);
  if (ModeFlags[B_USE_EFFECTIVE_TAU])
    realSlots[BRANCH_PARAM::EFFECTIVE_TAU] = realSlots[BRANCH_PARAM::TAU] * SqDispAccepted.result() / SqDispProposed.result();

  if (ModeFlags[B_DIFFUSION_STAGE])
  {
    if (EquilibrationStepsLeft != 0)
      throw UniformAbortError("Bug: EquilibrationStepsLeft should be 0 after warmup.");

    const auto ene = ModeFlags[B_DISCARD_WALKERS]
        ? realSlots[BRANCH_PARAM::LIVE_ENERGY] - std::log(walker_ensemble_stats.AliveFraction) / realSlots[BRANCH_PARAM::EFFECTIVE_TAU]
        : realSlots[BRANCH_PARAM::LIVE_ENERGY];
    energy_average_tracker.recordWeightedSample(ene, walker_ensemble_stats.EnergyVariance, walker_ensemble_stats.BranchWeight);
    auto [branch_energy_average, mean_variance] = energy_average_tracker.fetchRefEnergyPair();
    realSlots[BRANCH_PARAM::REF_ENERGY]      = branch_energy_average;

    --TrialEnergyStepsLeft;
    if (TrialEnergyStepsLeft == 0)
    {
      realSlots[BRANCH_PARAM::TRIAL_ENERGY]  = realSlots[BRANCH_PARAM::REF_ENERGY] + realSlots[BRANCH_PARAM::POPULATION_GAIN] * (logTarget - std::log(ensemble_weight));
      TrialEnergyStepsLeft = intSlots[B_ENERGY_UPDATE_PERIOD];
    }
    return;
  }

  if (EquilibrationStepsLeft == 0)
    throw UniformAbortError("Bug: EquilibrationStepsLeft should be larger than 0 during warmup.");

  realSlots[BRANCH_PARAM::REF_ENERGY] = realSlots[BRANCH_PARAM::LIVE_ENERGY];
  if (ModeFlags[B_DISCARD_WALKERS])
    realSlots[BRANCH_PARAM::TRIAL_ENERGY] = (0.00 * realSlots[BRANCH_PARAM::REF_ENERGY] + 1.0 * realSlots[BRANCH_PARAM::LIVE_ENERGY]) +
        realSlots[BRANCH_PARAM::POPULATION_GAIN] * (logTarget - std::log(ensemble_weight)) -
        std::log(walker_ensemble_stats.AliveFraction) / realSlots[BRANCH_PARAM::TAU];
  else
    realSlots[BRANCH_PARAM::TRIAL_ENERGY] = realSlots[BRANCH_PARAM::LIVE_ENERGY] + (logTarget - std::log(ensemble_weight)) / realSlots[BRANCH_PARAM::TAU];

  --EquilibrationStepsLeft;
  if (EquilibrationStepsLeft != 0)
    return;

  if (energy_average_tracker.count())
    throw UniformAbortError("Bug: energy_average_tracker should not have been used during warmup.");

  realSlots[BRANCH_PARAM::REF_VARIANCE] = walker_ensemble_stats.EnergyVariance;
  computeBranchTaper(realSlots[BRANCH_PARAM::REF_VARIANCE], realSlots[BRANCH_PARAM::DEVIATION_BOUND], 10, NumElec);
  run_log() << "\n Warmup is completed after " << intSlots[B_EQUILIBRATION_STEPS] << std::endl;
  if (ModeFlags[B_USE_EFFECTIVE_TAU])
    run_log() << "\n  TauEff     = " << realSlots[BRANCH_PARAM::EFFECTIVE_TAU]
              << "\n TauEff/Tau = " << realSlots[BRANCH_PARAM::EFFECTIVE_TAU] / realSlots[BRANCH_PARAM::TAU];
  else
    run_log() << "\n  TauEff proposed   = " << realSlots[BRANCH_PARAM::EFFECTIVE_TAU] * SqDispAccepted.result() / SqDispProposed.result();
  run_log() << "\n  Etrial     = " << realSlots[BRANCH_PARAM::TRIAL_ENERGY] << std::endl;
  run_log() << " Population mean of energy_unit_set = " << realSlots[BRANCH_PARAM::LIVE_ENERGY] << std::endl;
  run_log() << "                  EnergyVariance = " << realSlots[BRANCH_PARAM::REF_VARIANCE] << std::endl;
  run_log() << "branching min_spacing = " << realSlots[BRANCH_PARAM::BRANCH_THRESHOLD] << " " << realSlots[BRANCH_PARAM::BRANCH_LIMIT] << std::endl;

  ModeFlags.set(B_DIFFUSION_STAGE, 1);
  if (optionValues[RECONFIG_OPT] == "yes" && ModeFlags[B_BRANCHING])
  {
    run_log() << "Switching to DMC with fluctuating populations" << std::endl;
    ModeFlags.set(B_BRANCHING, 1);
    realSlots[BRANCH_PARAM::TRIAL_ENERGY] = realSlots[BRANCH_PARAM::REF_ENERGY];
    run_log() << "  Etrial     = " << realSlots[BRANCH_PARAM::TRIAL_ENERGY] << std::endl;
  }
}

std::ostream& operator<<(std::ostream& os, FixedNodeBranch::RealSlotStore& rhs)
{
  for (auto value : rhs)
    os << std::setw(18) << std::setprecision(10) << value;
  return os;
}

}
