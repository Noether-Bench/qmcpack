
#ifndef SIMLIB_ESTIMATORHUBBLOCKED_H
#define SIMLIB_ESTIMATORHUBBLOCKED_H

#include <memory>

#include "ConfigDefs.h"
#include "MiscTools/StopWatch.h"
#include "Arenas/PackedBuffer.h"
#include "Transport/MpiContext.h"
#include "Measurements/ScalarTallyBase.h"
#include "MeasureBase.h"
#include "SpatialSets/Walkers/Replica.h"
#include <ParticleSystemPool.h>
#include "CoreContainers/CoreVector.h"
#include "type_traits/template_kinds.hpp"
#include "EstimatorHubSpec.h"
#include <bitset>

namespace simlib
{
class MCHamiltonian;
class h5io_store;

namespace test_hooks
{
class EstimatorHubBlockedTest;
class EstimatorHubBlockedTestAccess;
}


class EstimatorHubBlocked
{
public:
  using MCTRAITS             = MCTraits;
  using WorkFloatType         = MCTraits::WorkFloatType;
  using FullReal = MCTraits::FullReal;
  using LatticeWalker        = Replica<MCTRAITS, ParticleOnLatticeTraits>;
  using ParticleSetCatalog           = typename ParticleSystemPool::SystemMap;
  EstimatorHubBlocked(const MCHamiltonian& ham, MpiContext& comm);
  EstimatorHubBlocked(EstimatorHubBlocked& em) = delete;
  ~EstimatorHubBlocked();

  int addGeneralEstimator(MeasureBase& general_est);

  void assembleEstimators(EstimatorHubSpec&& emi,
                           const ParticleSystem& pset_first,
                           const TrialWF& trial_wf_first,
                           const MCHamiltonian& H,
                           const ParticleSetCatalog& particle_set_pool);

  void beginDriverRun(const std::string& root_name);

  void endDriverRun();

  void beginBlock(int step_count);

  void closeBlockAccumulation(unsigned long taken_moves, unsigned long rejected_moves, FullReal block_total_weight);

  void collectPrincipalEstimators(const RefList<ScalarTallyBase>& single_estimators);

  void collectSingleEstimators(const std::vector<RefList<ScalarTallyBase>>& single_ests);

  void collectGeneralEstimators(std::vector<RefList<MeasureBase>>& general_ests);

  struct MeanAndSpread
  {
    FullReal mean;
    FullReal sample_variance;
  };

  MeanAndSpread estimateEnergyVariance();

  auto& get_MeanCache() { return MeanCache; }

  std::size_t getNumGeneralEstimators() { return general_ests_.size(); }
  std::size_t getNumSingleEstimators() { return single_ests_.size(); }

  bool anyListenerRequired() const;

private:
  template<typename EstSpecType, typename... Args>
  bool buildEstimator(EstimatorSpec& input, Args&&... args);

  template<typename EstSpecType, typename... Args>
  bool buildSingleEstimator(SingleEstimatorSpec& input, Args&&... args);

  void describeConfig(std::ostream& os) const;

  void reset();

  int addSingleEstimator(std::unique_ptr<ScalarTallyBase>&& built_est);

  void addPrincipalEstimator(std::unique_ptr<ScalarTallyBase>&& built_est);


  void computeBlockAverages(unsigned long taken_moves, unsigned long rejected_moves);

  void sumBlockData();

  void writeSingleH5();

  void sumGeneralEstimators();
  void writeGeneralEstimators();
  void zeroGeneralEstimators();

  int RecordsWritten;
  int blockWeightInd;
  int blockTimeInd;
  int successRatioInd;
  std::unique_ptr<h5io_store> h5_archive;
  std::unique_ptr<std::ofstream> AsciiFile;
  std::unique_ptr<std::ofstream> DebugFile;
  MpiContext& comm_ref_;
  ScalarTallyBase::running_moments meanEnergyAccumulator;
  ScalarTallyBase::running_moments varianceAccumulator;

  Vector<FullReal> MeanCache;
  Vector<WorkFloatType> MetricCache;
  NamedLogSink<FullReal> BlockMeans;
  NamedLogSink<FullReal> BlockMetrics;
  OwnedPtr<ScalarTallyBase> principal_estimator_;
  OwnedPtrList<ScalarTallyBase> single_ests_;
  std::vector<ObservableWriter> obs_schema;
  OwnedPtrList<MeasureBase> general_ests_;

  StopWatch block_clock_;

  int ascii_column_limit;

  void writeColumnHeader(std::ostream& o);
  size_t ColumnWidth;

  static constexpr std::string_view error_prefix_{"EstimatorHubBlocked "};

  friend class EstimatorHubCohort;
  friend class simlib::test_hooks::EstimatorHubBlockedTest;
  friend class simlib::test_hooks::EstimatorHubBlockedTestAccess;
};
}
#endif
