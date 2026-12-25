
#include <cassert>
#include "DiffusionRefEnergy.h"

namespace simlib
{

using HighPrecNumber = DiffusionRefEnergy::HighPrecNumber;

DiffusionRefEnergy::DiffusionRefEnergy(DiffusionRefEnergyScheme scheme, size_t window_capacity)
    : ref_policy_(scheme), sample_window_(window_capacity)
{}

std::tuple<HighPrecNumber, HighPrecNumber> DiffusionRefEnergy::fetchRefEnergyPair() const
{
  if (ref_policy_ == DiffusionRefEnergyScheme::WINDOWED_HISTORY)
  {
    auto avg = sample_window_.weighted_mean();
    return {avg[ENERGY_SLOT], avg[VARIANCE_SLOT]};
  }
  else
    return {energy_tally_.mean(), variance_tally_.mean()};
}

void DiffusionRefEnergy::recordWeightedSample(HighPrecNumber ene, HighPrecNumber var, HighPrecNumber walker_weight)
{
  if (ref_policy_ == DiffusionRefEnergyScheme::WINDOWED_HISTORY)
    sample_window_.push({walker_weight, {ene, var}});
  else
  {
    energy_tally_(ene);
    variance_tally_(var);
  }
}

size_t DiffusionRefEnergy::count() const
{
  if (ref_policy_ == DiffusionRefEnergyScheme::WINDOWED_HISTORY)
    return sample_window_.size();
  else
  {
    assert(energy_tally_.count() == variance_tally_.count());
    return energy_tally_.count();
  }
}

}
