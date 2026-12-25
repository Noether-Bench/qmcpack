

#ifndef SIMLIB_ENERGY_SCALAR_ESTIMATOR_H
#define SIMLIB_ENERGY_SCALAR_ESTIMATOR_H
#include "Measurements/ScalarTallyBase.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "MCDrivers/Population/WalkerSlots.h"
#include "MCHamiltonians/ObservableWriter.h"
#include "SingleEstimatorSpecs.h"

namespace simlib
{
class EnergyScalarEstimator : public ScalarTallyBase
{
  using WP = WalkerSlots::SlotIndex;
  enum
  {
    MEAN_ENERGY_SLOT,
    SQUARED_ENERGY_SLOT,
    MEAN_POTENTIAL_SLOT,
    ESTIMATOR_SLOTS
  };

  int FirstOperatorSlot;
  int OperatorSlotCount;
  bool Hdf5Enabled;
  const MCHamiltonian& hamiltonian_ref;
  const EnergyTallyInput input_settings;

public:
  EnergyScalarEstimator(const MCHamiltonian& h, bool enable_hdf5);
  EnergyScalarEstimator(EnergyTallyInput&& input, const MCHamiltonian& ham);
  inline void accumulate(const SampleConfig_t& current_walker, WorkFloatType wgt)
  {
    const WorkFloatType* restrict propPtr = current_walker.getPropertyData();
    WorkFloatType combined_weight                = wgt * current_walker.BranchWeight;
    tallies[0](propPtr[WP::LOCAL_ENERGY_PROP], combined_weight);
    tallies[1](propPtr[WP::LOCAL_ENERGY_PROP] * propPtr[WP::LOCAL_ENERGY_PROP], combined_weight);
    tallies[2](propPtr[WP::LOCAL_POTENTIAL_PROP], combined_weight);
    for (int target = 3, emitter = FirstOperatorSlot; target < tallies.size(); ++target, ++emitter)
      tallies[target](propPtr[emitter], combined_weight);
  }

  inline void accumulate(const WalkerPopulation& W,
                         SampleIterator first,
                         SampleIterator last,
                         WorkFloatType wgt) override
  {
    for (; first != last; ++first)
      accumulate(**first, wgt);
  }

  std::string displayName() const override { return "EnergyScalarEstimator"; }

  void appendRecord(NamedPropertyList& output_columns) override;
  void declareObservables(std::vector<ObservableWriter>& obs_registry, h5io_store& file) override;
  EnergyScalarEstimator* clone() override;

  inline void accumulate(const RefList<LatticeWalker>& walker_list) override
  {
    for (LatticeWalker& walker : walker_list)
      accumulate(walker, 1.0);
  }

  bool isPrincipalEstimator() const override { return true; }
  const std::string& subTypeLabel() const override { return input_settings.get_type(); }
};
}
#endif
