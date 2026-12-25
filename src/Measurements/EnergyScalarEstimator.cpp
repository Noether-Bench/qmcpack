

#include "EnergyScalarEstimator.h"
#include "MiscTools/IterHelpers.h"

namespace simlib
{
EnergyScalarEstimator::EnergyScalarEstimator(const MCHamiltonian& h, bool enable_hdf5) : Hdf5Enabled(enable_hdf5), hamiltonian_ref(h)
{
  OperatorSlotCount = h.observableCount();
  FirstOperatorSlot   = h.firstObservableIndex();
  tallies.resize(OperatorSlotCount + ESTIMATOR_SLOTS);
  tallies_saved.resize(OperatorSlotCount + ESTIMATOR_SLOTS);
}

EnergyScalarEstimator::EnergyScalarEstimator(EnergyTallyInput&& input, const MCHamiltonian& h)
    : Hdf5Enabled(input.hdf5_enabled()), hamiltonian_ref(h), input_settings(input)
{
  OperatorSlotCount = h.observableCount();
  FirstOperatorSlot   = h.firstObservableIndex();
  tallies.resize(OperatorSlotCount + ESTIMATOR_SLOTS);
  tallies_saved.resize(OperatorSlotCount + ESTIMATOR_SLOTS);
}

EnergyScalarEstimator* EnergyScalarEstimator::clone() { return new EnergyScalarEstimator(*this); }

void EnergyScalarEstimator::declareObservables(std::vector<ObservableWriter>& obs_schema, h5io_store& file)
{
  if (!Hdf5Enabled)
    return;
  int loc = obs_schema.size();
  using namespace std::string_literals;
  obs_schema.push_back({{"LocalEnergy"s}});
  obs_schema.push_back({{"LocalEnergy_sq"s}});
  obs_schema.push_back({{"LocalPotential"s}});
  std::vector<int> single_dim_shape(1, 1);
  obs_schema[loc++].set_shape(single_dim_shape, StartSlot);
  obs_schema[loc++].set_shape(single_dim_shape, StartSlot + 1);
  obs_schema[loc++].set_shape(single_dim_shape, StartSlot + 2);
  hamiltonian_ref.declareObservables(obs_schema, file);
  int index_shift = StartSlot + 3;
  for (int i = loc; i < obs_schema.size(); ++i)
    obs_schema[i].lower_bound += index_shift;
}

void EnergyScalarEstimator::appendRecord(NamedPropertyList& output_columns)
{
  StartSlot = output_columns.size();
  output_columns.add("LocalEnergy");
  output_columns.add("LocalEnergy_sq");
  output_columns.add("LocalPotential");
  for (int i = 0; i < OperatorSlotCount; ++i)
    output_columns.add(hamiltonian_ref.observableLabelAt(i));
  EndSlot = output_columns.size();
  clear();
}

}
