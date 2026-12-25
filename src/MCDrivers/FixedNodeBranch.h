

#ifndef SIMLIB_FIXED_NODE_BRANCH_H
#define SIMLIB_FIXED_NODE_BRANCH_H

#include <array>
#include <ConfigDefs.h>
#include "CoreData/XmlParamTable.h"
#include "Measurements/RollingWindow.h"
#include "Measurements/running_stats.h"
#include "type_traits/template_kinds.hpp"
#include "SpatialSets/Walkers/Replica.h"
#include "MCDrivers/Population/Cohort.h"
#include "DMC/DiffusionRefEnergy.h"
#include <bitset>

namespace simlib
{
class FixedNodeBranch : public MCTraits
{
public:
  using LatticeWalker = Replica<MCTraits, ParticleOnLatticeTraits>;

  enum
  {
    B_DIFFUSION = 0
    ,
    B_DIFFUSION_STAGE = 1
    ,
    B_BRANCHING = 2
    ,
    B_USE_EFFECTIVE_TAU = 3
    ,
    B_RESET_HISTORY = 4
    ,
    B_DISCARD_WALKERS = 5
    ,
    B_RESUME = 6
    ,
    B_REPTATION = 7
    ,
    B_REPTATION_STAGE = 8
    ,
    B_FLAG_MAX = 10
  };

  using ModeFlagSet = std::bitset<B_FLAG_MAX>;

  enum
  {
    B_EQUILIBRATION_STEPS = 0,
    B_ENERGY_UPDATE_PERIOD,
    B_SERIES_INDEX,
    B_TARGET_POPULATION,
    B_INT_SLOT_MAX
  };

  using IntSlotVector = FixedVector<int, B_INT_SLOT_MAX>;

  enum class RealSlotIndex
  {
    TAU = 0,
    EFFECTIVE_TAU,
    TRIAL_ENERGY,
    REF_ENERGY,
    LIVE_ENERGY,
    BRANCH_LIMIT,
    BRANCH_THRESHOLD,
    BRANCH_TAPER_SLOPE,
    REF_VARIANCE,
    DEVIATION_BOUND,
    POPULATION_GAIN,
    REAL_SLOT_MAX
  };
  using BRANCH_PARAM = RealSlotIndex;

  template<typename PARAM_KIND>
  struct SlotArray : public std::array<FullReal, static_cast<size_t>(PARAM_KIND::REAL_SLOT_MAX)>
  {
    using ParentTable = std::array<FullReal, static_cast<size_t>(PARAM_KIND::REAL_SLOT_MAX)>;
    FullReal& operator[](PARAM_KIND param_key) { return ParentTable::operator[](static_cast<size_t>(param_key)); }
    const FullReal& operator[](PARAM_KIND param_key) const { return ParentTable::operator[](static_cast<size_t>(param_key)); }
  };
  using RealSlotStore = SlotArray<BRANCH_PARAM>;

  enum class PopulationMode
  {
    Branching,
    Fixed
  };

  FixedNodeBranch(WorkFloatType tau, WorkFloatType population_gain, DiffusionRefEnergyScheme);

  FixedNodeBranch(const FixedNodeBranch& other_branch) = delete;

  ~FixedNodeBranch();

  inline void advanceMCCounter() { intSlots[B_SERIES_INDEX]++; }

  inline bool phaseJumped(WorkFloatType old_phase) const
  {
#if defined(MC_COMPLEX)
    return false;
#else
    return std::cos(old_phase) < std::numeric_limits<WorkFloatType>::epsilon();
#endif
  }

  inline void regressMCCounter() { intSlots[B_SERIES_INDEX]--; }

  int initBranchState(const WalkerPool& walker_ensemble,
                      FullReal ene,
                      FullReal var,
                      PopulationMode population_mode,
                      bool discard_walkers);

  inline WorkFloatType getRefEnergy() const { return realSlots[BRANCH_PARAM::REF_ENERGY]; }

  inline WorkFloatType getTrialEnergy() const { return realSlots[BRANCH_PARAM::TRIAL_ENERGY]; }

  inline WorkFloatType getTimestep() const { return realSlots[BRANCH_PARAM::TAU]; }

  inline WorkFloatType getEffectiveTau() const { return realSlots[BRANCH_PARAM::EFFECTIVE_TAU]; }

  int getEquilibrationStepsLeft() const { return EquilibrationStepsLeft; }

  inline WorkFloatType branchFactorBare(WorkFloatType e_new, WorkFloatType e_old) const
  {
    return std::exp(realSlots[BRANCH_PARAM::EFFECTIVE_TAU] * (realSlots[BRANCH_PARAM::TRIAL_ENERGY] - 0.5 * (e_new + e_old)));
  }

  inline WorkFloatType branchFactor(FullReal e_new, FullReal e_old) const
  {
    FullReal effective_tau_ = realSlots[BRANCH_PARAM::EFFECTIVE_TAU] * 0.5;
    FullReal x       = std::max(realSlots[BRANCH_PARAM::REF_ENERGY] - e_new, realSlots[BRANCH_PARAM::REF_ENERGY] - e_old);
    if (x > realSlots[BRANCH_PARAM::BRANCH_LIMIT])
      effective_tau_ = 0.0;
    else if (x > realSlots[BRANCH_PARAM::BRANCH_THRESHOLD])
      effective_tau_ *= (1.0 - (x - realSlots[BRANCH_PARAM::BRANCH_THRESHOLD]) * realSlots[BRANCH_PARAM::BRANCH_TAPER_SLOPE]);
    return std::exp(effective_tau_ * (realSlots[BRANCH_PARAM::TRIAL_ENERGY] * 2.0 - e_new - e_old));
  }

  inline WorkFloatType reversibleMoveAction(WorkFloatType logForward, WorkFloatType logReverse, WorkFloatType e_new, WorkFloatType e_old) const
  {
    WorkFloatType drift_term = -0.5 * (logForward + logReverse);
    WorkFloatType effective_tau_ = realSlots[BRANCH_PARAM::EFFECTIVE_TAU] * 0.5;
    WorkFloatType x       = std::max(realSlots[BRANCH_PARAM::REF_ENERGY] - e_new, realSlots[BRANCH_PARAM::REF_ENERGY] - e_old);
    if (x > realSlots[BRANCH_PARAM::BRANCH_LIMIT])
      effective_tau_ = 0.0;
    else if (x > realSlots[BRANCH_PARAM::BRANCH_THRESHOLD])
      effective_tau_ *= (1.0 - (x - realSlots[BRANCH_PARAM::BRANCH_THRESHOLD]) * realSlots[BRANCH_PARAM::BRANCH_TAPER_SLOPE]);
    WorkFloatType energy_sum_term = effective_tau_ * (e_new + e_old);
    return drift_term + energy_sum_term;
  }

  inline WorkFloatType reversibleMoveActionBare(WorkFloatType logForward, WorkFloatType logReverse, WorkFloatType e_new, WorkFloatType e_old) const
  {
    WorkFloatType drift_term  = -0.5 * (logForward + logReverse);
    WorkFloatType effective_tau_      = realSlots[BRANCH_PARAM::EFFECTIVE_TAU] * 0.5;
    WorkFloatType energy_sum_term = effective_tau_ * (e_new + e_old);
    return drift_term + energy_sum_term;
  }

  inline WorkFloatType DiffusionLinkAction(WorkFloatType e_new, WorkFloatType e_old) const
  {
    WorkFloatType effective_tau_ = realSlots[BRANCH_PARAM::EFFECTIVE_TAU] * 0.5;
    WorkFloatType x       = std::max(realSlots[BRANCH_PARAM::REF_ENERGY] - e_new, realSlots[BRANCH_PARAM::REF_ENERGY] - e_old);
    if (x > realSlots[BRANCH_PARAM::BRANCH_LIMIT])
      effective_tau_ = 0.0;
    else if (x > realSlots[BRANCH_PARAM::BRANCH_THRESHOLD])
      effective_tau_ *= (1.0 - (x - realSlots[BRANCH_PARAM::BRANCH_THRESHOLD]) * realSlots[BRANCH_PARAM::BRANCH_TAPER_SLOPE]);
    return effective_tau_ * (e_new + e_old);
  }

  inline WorkFloatType branchFactor(WorkFloatType e_new, WorkFloatType e_old, WorkFloatType new_scale, WorkFloatType old_scale) const
  {
    FullReal s1 = (realSlots[BRANCH_PARAM::TRIAL_ENERGY] - realSlots[BRANCH_PARAM::REF_ENERGY]) + (realSlots[BRANCH_PARAM::REF_ENERGY] - e_new) * new_scale;
    FullReal s0 = (realSlots[BRANCH_PARAM::TRIAL_ENERGY] - realSlots[BRANCH_PARAM::REF_ENERGY]) + (realSlots[BRANCH_PARAM::REF_ENERGY] - e_old) * old_scale;
    return std::exp(realSlots[BRANCH_PARAM::EFFECTIVE_TAU] * 0.5 * (s1 + s0));
  }

  inline WorkFloatType branchFactor(WorkFloatType e_new, WorkFloatType e_old, WorkFloatType new_scale, WorkFloatType old_scale, WorkFloatType p) const
  {
    FullReal s1 = (realSlots[BRANCH_PARAM::TRIAL_ENERGY] - realSlots[BRANCH_PARAM::REF_ENERGY]) + (realSlots[BRANCH_PARAM::REF_ENERGY] - e_new) * new_scale;
    FullReal s0 = (realSlots[BRANCH_PARAM::TRIAL_ENERGY] - realSlots[BRANCH_PARAM::REF_ENERGY]) + (realSlots[BRANCH_PARAM::REF_ENERGY] - e_old) * old_scale;
    return std::exp(realSlots[BRANCH_PARAM::EFFECTIVE_TAU] * (p * 0.5 * (s1 - s0) + s0));
  }
  void refreshAfterBranching(const EnsembleStatsData<FullReal>& walker_ensemble_stats, int NumElec);

  bool put(xmlNodePtr cur);

  void bindInputParameters();

  void reportBranchState() const;

  friend std::ostream& operator<<(std::ostream& os, FixedNodeBranch::RealSlotStore& rhs);

private:
  void computeBranchTaper(FullReal sample_variance,
                       FullReal targetDeviation,
                       FullReal maxDeviation,
                       int NumElec = 0);

  ModeFlagSet ModeFlags;

  IntSlotVector intSlots;

  RealSlotStore realSlots;
  int EquilibrationStepsLeft;
  int TrialEnergyStepsLeft;
  xmlNodePtr inputNode;
  DiffusionRefEnergy energy_average_tracker;
  running_stat_set<WorkFloatType> SqDispAccepted;
  running_stat_set<WorkFloatType> SqDispProposed;
  running_stat_set<WorkFloatType> CenterDispSq;
  std::string branch_taper_scheme;
  XmlParamTable m_input_set;
  std::vector<std::string> optionValues;
};

std::ostream& operator<<(std::ostream& os, FixedNodeBranch::RealSlotStore& rhs);

}
#endif
