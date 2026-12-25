

#ifndef SIMLIB_ENERGY_ONLY_SCALAR_ESTIMATOR_H
#define SIMLIB_ENERGY_ONLY_SCALAR_ESTIMATOR_H
#include "Measurements/ScalarTallyBase.h"
namespace simlib
{
struct EnergyOnlyScalarEstimator : public ScalarTallyBase
{
  using WP = WalkerSlots::SlotIndex;

  inline EnergyOnlyScalarEstimator()
  {
    tallies.resize(2);
    tallies_saved.resize(2);
  }

  EnergyOnlyScalarEstimator* clone() override { return new EnergyOnlyScalarEstimator(); }

  void declareObservables(std::vector<ObservableWriter>& obs_registry, h5io_store& file) override {}

  inline void accumulate(const WalkerPopulation& W,
                         SampleIterator first,
                         SampleIterator last,
                         WorkFloatType wgt) override
  {
    for (; first != last; ++first)
    {
      tallies[0]((*first)->PropertyStore(WP::LOCAL_ENERGY_PROP), wgt);
      tallies[1]((*first)->PropertyStore(WP::LOCAL_POTENTIAL_PROP), wgt);
    }
  }

  inline void accumulate(const RefList<LatticeWalker>& walker_list) override
  {
    for (LatticeWalker& walker : walker_list)
    {
      tallies[0](walker.PropertyStore(WP::LOCAL_ENERGY_PROP), 1.0);
      tallies[1](walker.PropertyStore(WP::LOCAL_POTENTIAL_PROP), 1.0);
    }
  }

  std::string displayName() const override { return "EnergyOnlyScalarEstimator"; }

  inline void appendRecord(NamedPropertyList& output_columns) override
  {
    StartSlot = output_columns.add("LocalEnergy");
    int s1     = output_columns.add("LocalPotential");
    EndSlot  = StartSlot + 2;
    clear();
  }

  const std::string subtype_label = "LocalEnergyOnlyEstimatorNotSupportedInBatchedVersion";
  const std::string& subTypeLabel() const override { return subtype_label; }
};
}
#endif
