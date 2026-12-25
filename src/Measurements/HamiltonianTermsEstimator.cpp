

#include "HamiltonianTermsEstimator.h"
#include "MCHamiltonians/ObservableWriter.h"

namespace simlib
{
HamiltonianTermsEstimator::HamiltonianTermsEstimator(MCHamiltonian& h) : hamiltonian_ref(h)
{
  tallies.resize(h.termCount());
  tallies_saved.resize(h.termCount());
}

void HamiltonianTermsEstimator::declareObservables(std::vector<ObservableWriter>& obs_schema, h5io_store& file)
{
  int loc = obs_schema.size();
  hamiltonian_ref.declareGridOutputs(obs_schema, file);
  for (int i = loc; i < obs_schema.size(); ++i)
    obs_schema[i].lower_bound += StartSlot;
}

HamiltonianTermsEstimator* HamiltonianTermsEstimator::clone() { return new HamiltonianTermsEstimator(*this); }

void HamiltonianTermsEstimator::appendRecord(NamedPropertyList& output_columns)
{
  StartSlot = output_columns.size();
  EndSlot  = StartSlot + tallies.size();
  clear();
}

}
