
#ifndef SIMLIB_ESTIMATORHUBCOHORT_H
#define SIMLIB_ESTIMATORHUBCOHORT_H

#include <bitset>

#include "ConfigDefs.h"
#include "MiscTools/StopWatch.h"
#include "Arenas/PackedBuffer.h"
#include "Transport/MpiContext.h"
#include "Measurements/ScalarTallyBase.h"
#include "Measurements/EstimatorHubBlocked.h"
#include "SpatialSets/Walkers/Replica.h"
#include "CoreContainers/CoreVector.h"

namespace simlib
{
class WalkerPopulationFwd;
class MCHamiltonian;

class EstimatorHubCohort
{
public:
  using LatticeWalker = Replica<MCTraits, ParticleOnLatticeTraits>;
  using WorkFloatType  = EstimatorHubBlocked::WorkFloatType;
  using FullReal = EstimatorHubBlocked::FullReal;

  EstimatorHubCohort(EstimatorHubBlocked& em);

  ~EstimatorHubCohort(){};

  inline int size() const { return single_estimators_.size(); }

  void beginBlock(int step_count);

  void closeBlockAccumulation();

  void accumulate(const RefList<LatticeWalker>& walker_list,
                  const RefList<ParticleSystem>& walker_particle_sets,
                  const RefList<TrialWF>& trial_wf_refs,
                  const RefList<MCHamiltonian>& hamiltonian_refs,
                  RngInterface<FullReal>& rng);

  ScalarTallyBase& get_principal_estimator() { return *principal_estimator_; }
  RefList<ScalarTallyBase> get_single_estimators() { return ownedAsRefList(single_estimators_); }
  RefList<simlib::MeasureBase> get_general_estimators() { return ownedAsRefList(general_ests_); }

  WorkFloatType get_block_sample_count() const { return block_sample_count_; }
  WorkFloatType get_block_total_weight() const { return block_total_weight_; }

  void attachListeners(const RefListWithHead<MCHamiltonian>& ham_batch);

private:
  WorkFloatType block_sample_count_;
  WorkFloatType block_total_weight_;

  OwnedPtr<ScalarTallyBase> principal_estimator_;
  OwnedPtrList<ScalarTallyBase> single_estimators_;

  OwnedPtrList<MeasureBase> general_ests_;
};

}

#endif
