

#ifndef SIMLIB_HAMILTON_TERMS_ESTIMATOR_H
#define SIMLIB_HAMILTON_TERMS_ESTIMATOR_H
#include "Measurements/ScalarTallyBase.h"
#include "MCHamiltonians/MCHamiltonian.h"

namespace simlib
{
class HamiltonianTermsEstimator : public ScalarTallyBase
{
  const MCHamiltonian& hamiltonian_ref;

public:
  HamiltonianTermsEstimator(MCHamiltonian& h);

  HamiltonianTermsEstimator* clone() override;

  void declareObservables(std::vector<ObservableWriter>& obs_registry, h5io_store& file) override;
  void appendRecord(NamedPropertyList& output_columns) override;
  void accumulate(const WalkerPopulation& W, SampleIterator first, SampleIterator last, WorkFloatType wgt) override {}

  inline void accumulate(const RefList<LatticeWalker>& walker_list) override {}

  inline void accumulate_per_term(const WalkerPopulation::FlatBuffer_t& data, WorkFloatType wgt)
  {
    for (int i = 0; i < data.size(); ++i)
      tallies[i](data[i], wgt);
  }

  std::string displayName() const override { return "CollectiblesEstimator"; }

  const std::string subtype_label = "ColletiblesEstimatorNotSupportedInBatchedVersion";
  const std::string& subTypeLabel() const override { return subtype_label; }
};
}
#endif
