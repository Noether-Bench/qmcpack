#ifndef SIMLIB_DIFFUSIONREFENERGY_H
#define SIMLIB_DIFFUSIONREFENERGY_H

#include <tuple>
#include <ConfigDefs.h>
#include <Measurements/RecentSampleWindow.hpp>
#include <Measurements/running_stats.h>
#include "DiffusionRefEnergyScheme.h"

namespace simlib
{
class DiffusionRefEnergy
{
public:
  using HighPrecNumber = MCTraits::FullReal;

  enum SlotLayout
  {
    ENERGY_SLOT = 0,
    VARIANCE_SLOT,
    QUANTITY_TOTAL
  };

private:
  DiffusionRefEnergyScheme ref_policy_;

  running_stat_set<HighPrecNumber> energy_tally_;
  running_stat_set<HighPrecNumber> variance_tally_;

  RecentSampleWindow<HighPrecNumber, SlotLayout::QUANTITY_TOTAL> sample_window_;

public:
  DiffusionRefEnergy(DiffusionRefEnergyScheme scheme, size_t window_capacity);

  std::tuple<HighPrecNumber, HighPrecNumber> fetchRefEnergyPair() const;

  void recordWeightedSample(HighPrecNumber ene, HighPrecNumber var, HighPrecNumber walker_weight);

  size_t count() const;
};

}
#endif
