
#include <cassert>
#include <functional>
#include <numeric>
#include <algorithm>
#include <variant>
#include <cstdint>

#include "EstimatorHubBlocked.h"
#include "EstimatorInputBundle.h"
#include "Inputs/PairDistributionInput.h"
#include "SpinGridEstimator.h"
#include "KSpaceOccupation.h"
#include "BasisDensityEstimator.h"
#include "OverlapRefreshTally.h"
#include "MagnetismGrid.h"
#include "ParticleEnergyRecorder.h"
#include "RegionEnergyTally.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "Transport/MpiContext.h"
#include "Transport/CollectiveOps.h"
#include <Arenas/PackedBuffer.h>
#include "Measurements/KSpaceCorrelator.h"
#include "PairDistributionEstimator.h"
#include "Measurements/EnergyScalarEstimator.h"
#include "Measurements/EnergyOnlyScalarEstimator.h"
#include "MCDrivers/Population/WalkerSlots.h"
#include "MiscTools/IterHelpers.h"
#include "MiscTools/StringHelpers.hpp"
#include "hdf/h5io_store.h"
#include "CoreData/AttributeCollection.h"
#include "type_traits/variant_support.hpp"


namespace simlib
{

using OrbitalByName = ORBITALSet::OrbitalByName;

EstimatorHubBlocked::EstimatorHubBlocked(const MCHamiltonian& ham, MpiContext& c)
    : RecordsWritten(0), comm_ref_(c), ascii_column_limit(8), ColumnWidth(20)
{
  run_log() << " Legacy constructor adding a default EnergyScalarEstimator for the MainEstimator " << std::endl;
  ascii_column_limit = ham.observableCount() + 3;
  addPrincipalEstimator(std::make_unique<EnergyScalarEstimator>(ham, true));
}

template<class EstSpecType, typename... Args>
bool EstimatorHubBlocked::buildEstimator(EstimatorSpec& input, Args&&... args)
{
  if (has<EstSpecType>(input))
  {
    general_ests_.push_back(std::make_unique<typename EstSpecType::EstimatorClass>(std::move(std::get<EstSpecType>(input)),
                                                                               std::forward<Args>(args)...));
    return true;
  }
  else
    return false;
}

template<class EstSpecType, typename... Args>
bool EstimatorHubBlocked::buildSingleEstimator(SingleEstimatorSpec& input, Args&&... args)
{
  if (has<EstSpecType>(input))
  {
    auto built_est = std::make_unique<typename EstSpecType::EstimatorClass>(std::move(std::get<EstSpecType>(input)),
                                                                       std::forward<Args>(args)...);
    if (built_est->isPrincipalEstimator())
      addPrincipalEstimator(std::move(built_est));
    else
      single_ests_.push_back(std::move(built_est));
    return true;
  }
  else
    return false;
}

bool EstimatorHubBlocked::anyListenerRequired() const
{
  return std::any_of(general_ests_.begin(), general_ests_.end(),
                     [](auto& gen_est) { return gen_est->needsListener(); });
}

void EstimatorHubBlocked::assembleEstimators(EstimatorHubSpec&& emi,
                                              const ParticleSystem& particle_set,
                                              const TrialWF& twf,
                                              const MCHamiltonian& H,
                                              const ParticleSetCatalog& particle_set_pool)
{
  for (auto& est_spec : emi.get_general_specs())
    if (!(buildEstimator<SpinGridInput>(est_spec, particle_set.cellLattice(), particle_set.speciesRegistry()) ||
          buildEstimator<KSpaceOccupationInput>(est_spec, particle_set.particleCount(), particle_set.getTwistVector(),
                                                     particle_set.cellLattice()) ||
          buildEstimator<OverlapRefreshTallyInput>(est_spec, twf) ||
          buildEstimator<SpatialDensityGridInput>(est_spec, particle_set.cellLattice(), particle_set.speciesRegistry(),
                                                       twf.getOrbitalMap(), particle_set) ||
          buildEstimator<MagnetismGridInput>(est_spec, particle_set.cellLattice()) ||
          buildEstimator<ParticleEnergyRecorderInput>(est_spec, comm_ref_.rank()) ||
          buildEstimator<RegionEnergyTallyInput>(est_spec, particle_set_pool) ||
          buildEstimator<KSpaceCorrelatorInput>(est_spec, particle_set_pool) ||
          buildEstimator<PairDistributionInput>(est_spec, particle_set_pool, const_cast<ParticleSystem&>(particle_set))))
      throw UniformAbortError(std::string(error_prefix_) +
                                    "cannot construct an estimator from estimator input object.");

  for (auto& single_spec : emi.get_single_specs())
    if (!buildSingleEstimator<EnergyTallyInput>(single_spec, H))
      throw UniformAbortError(std::string(error_prefix_) +
                                    "cannot construct a scalar estimator from scalar estimator input object.");

  if (principal_estimator_ == nullptr)
  {
    run_log() << "  Adding a default EnergyScalarEstimator for the MainEstimator " << std::endl;
    ascii_column_limit = H.observableCount() + 3;
    addPrincipalEstimator(std::make_unique<EnergyScalarEstimator>(H, true));
  }

  describeConfig(run_log());
}

EstimatorHubBlocked::~EstimatorHubBlocked() = default;

void EstimatorHubBlocked::computeBlockAverages(unsigned long local_accepted_moves, unsigned long local_rejected_moves)
{
  std::vector<unsigned long> move_counts_by_rank(comm_ref_.size() * 2, 0);
  move_counts_by_rank[comm_ref_.rank()]                   = local_accepted_moves;
  move_counts_by_rank[comm_ref_.size() + comm_ref_.rank()] = local_rejected_moves;
  comm_ref_.reduce_across_ranks(move_counts_by_rank);
  int64_t total_accepted_moves =
      std::accumulate(move_counts_by_rank.begin(), move_counts_by_rank.begin() + comm_ref_.size(), int64_t(0));
  int64_t total_rejected_moves = std::accumulate(move_counts_by_rank.begin() + comm_ref_.size(),
                                               move_counts_by_rank.begin() + comm_ref_.size() * 2, int64_t(0));

  sumBlockData();

  MetricCache[successRatioInd] = static_cast<FullReal>(total_accepted_moves) /
      static_cast<FullReal>(total_accepted_moves + total_rejected_moves);

  meanEnergyAccumulator(MeanCache[0]);
  varianceAccumulator(MeanCache[1]);
}

void EstimatorHubBlocked::reset()
{
  blockWeightInd = BlockMetrics.add("BlockWeight");
  assert(blockWeightInd == 0);
  blockTimeInd         = BlockMetrics.add("BlockCPU");
  successRatioInd = BlockMetrics.add("AcceptRatio");
  BlockMeans.clear();
  principal_estimator_->appendRecord(BlockMeans);
  for (int i = 0; i < single_ests_.size(); i++)
    single_ests_[i]->appendRecord(BlockMeans);
  ascii_column_limit += BlockMeans.size();
}

void EstimatorHubBlocked::addPrincipalEstimator(std::unique_ptr<ScalarTallyBase>&& built_est)
{
  if (principal_estimator_ != nullptr)
    run_log() << "  EstimatorHubBlocked replaced its main estimator with " << built_est->subTypeLabel()
              << " built_est." << std::endl;
  principal_estimator_ = std::move(built_est);
}

int EstimatorHubBlocked::addSingleEstimator(std::unique_ptr<ScalarTallyBase>&& built_est)
{
  single_ests_.push_back(std::move(built_est));
  return single_ests_.size() - 1;
}

void EstimatorHubBlocked::writeColumnHeader(std::ostream& o)
{
  o.setf(std::ios::scientific, std::ios::floatfield);
  o.setf(std::ios::left, std::ios::adjustfield);
  o.precision(10);
  for (int i = 0; i < BlockMeans.size(); i++)
    ColumnWidth = std::max(ColumnWidth, BlockMeans.Labels[i].size() + 2);
  for (int i = 0; i < BlockMetrics.size(); i++)
    ColumnWidth = std::max(ColumnWidth, BlockMetrics.Labels[i].size() + 2);
  int shown_columns = std::min(BlockMeans.size(), ascii_column_limit);
  o << "#   index    ";
  for (int i = 0; i < shown_columns; i++)
    o << std::setw(ColumnWidth) << BlockMeans.Labels[i];
  for (int i = 0; i < BlockMetrics.size(); i++)
    o << std::setw(ColumnWidth) << BlockMetrics.Labels[i];
  o << std::endl;
  o.setf(std::ios::right, std::ios::adjustfield);
}

void EstimatorHubBlocked::writeSingleH5()
{
  if (h5_archive)
  {
    for (int o = 0; o < obs_schema.size(); ++o)
      obs_schema[o].write(MeanCache.data(), *h5_archive);
    h5_archive->flush();
  }

  if (AsciiFile)
  {
    *AsciiFile << std::setw(10) << RecordsWritten;
    int shown_columns = std::min(BlockMeans.size(), ascii_column_limit);
    for (int j = 0; j < shown_columns; j++)
      *AsciiFile << std::setw(ColumnWidth) << MeanCache[j];
    for (int j = 0; j < MetricCache.size(); j++)
      *AsciiFile << std::setw(ColumnWidth) << MetricCache[j];
    *AsciiFile << std::endl;
  }
}

void EstimatorHubBlocked::writeGeneralEstimators()
{
  if (comm_ref_.rank() == 0)
  {
    if (h5_archive)
    {
      for (auto& general_est : general_ests_)
        general_est->write(*h5_archive);
      h5_archive->flush();
    }
  }
}

void EstimatorHubBlocked::describeConfig(std::ostream& os) const
{
  os << "EstimatorManager setup for this section:\n"
     << "  Main Estimator:  " << principal_estimator_->subTypeLabel() << '\n';
  if (single_ests_.size() > 0)
  {
    os << "  ScalarEstimators:\n";
    for (auto& single_est : single_ests_)
      os << "    " << single_est->subTypeLabel() << '\n';
  }
  if (general_ests_.size() > 0)
  {
    os << "  General Measurements:\n";
    for (auto& est : general_ests_)
      os << "    " << est->getKindTag() << "  (" << est->getLabel() << ")\n";
  }
}

void EstimatorHubBlocked::beginDriverRun(const std::string& root_name)
{
  assert(!root_name.empty());
  reset();
  RecordsWritten = 0;
  meanEnergyAccumulator.clear();
  varianceAccumulator.clear();
  BlockMeans.fillEntries(0.0);
  MeanCache.resize(BlockMeans.size());
  MetricCache.resize(BlockMetrics.size());
  if (comm_ref_.rank() == 0)
  {
    std::filesystem::path shard_path(root_name);
    shard_path.concat(".scalar.dat");
    AsciiFile = std::make_unique<std::ofstream>(shard_path);
    writeColumnHeader(*AsciiFile);
    if (obs_schema.size())
    {
      obs_schema.clear();
    }
    shard_path  = root_name + ".stat.h5";
    h5_archive = std::make_unique<h5io_store>();
    h5_archive->create(shard_path);
    principal_estimator_->declareObservables(obs_schema, *h5_archive);
    for (int i = 0; i < single_ests_.size(); i++)
      single_ests_[i]->declareObservables(obs_schema, *h5_archive);
    for (auto& estimator_entry : general_ests_)
      estimator_entry->declareOperatorDatasets(*h5_archive);
  }
}

void EstimatorHubBlocked::endDriverRun() { h5_archive.reset(); }

void EstimatorHubBlocked::beginBlock(int step_count)
{
  block_clock_.reset_clock();
  for (auto& general_est : general_ests_)
    general_est->beginBlock(step_count);
}

void EstimatorHubBlocked::closeBlockAccumulation(unsigned long taken_moves, unsigned long rejected_moves, FullReal block_total_weight)
{
  MetricCache[blockWeightInd] = block_total_weight;
  computeBlockAverages(taken_moves, rejected_moves);
  sumGeneralEstimators();
  writeGeneralEstimators();
  for (auto& general_est : general_ests_)
    general_est->closeBlockAccumulation();
  zeroGeneralEstimators();
  MetricCache[blockTimeInd] = block_clock_.elapsed();
  writeSingleH5();
  RecordsWritten++;
}

void EstimatorHubBlocked::collectPrincipalEstimators(const RefList<ScalarTallyBase>& principal_estimators)
{
  MeanCache = 0.0;
  for (ScalarTallyBase& est : principal_estimators)
    est.accumulateInto(MeanCache.begin());
}

void EstimatorHubBlocked::collectSingleEstimators(const std::vector<RefList<ScalarTallyBase>>& cohort_single_ests)
{
  assert(cohort_single_ests[0].size() == single_ests_.size());
  for (int iop = 0; iop < single_ests_.size(); ++iop)
  {
    RefList<ScalarTallyBase> this_single_est_for_all_cohorts;
    for (int icohort = 0; icohort < cohort_single_ests.size(); ++icohort)
      this_single_est_for_all_cohorts.emplace_back(cohort_single_ests[icohort][iop]);
    for (ScalarTallyBase& est : this_single_est_for_all_cohorts)
      est.accumulateInto(MeanCache.begin());
  }
}

void EstimatorHubBlocked::collectGeneralEstimators(std::vector<RefList<MeasureBase>>& cohort_general_ests)
{
  for (int iop = 0; iop < general_ests_.size(); ++iop)
  {
    RefList<MeasureBase> this_general_est_for_all_cohorts;
    for (int icohort = 0; icohort < cohort_general_ests.size(); ++icohort)
      this_general_est_for_all_cohorts.emplace_back(cohort_general_ests[icohort][iop]);
    general_ests_[iop]->merge_tallies(this_general_est_for_all_cohorts);
    general_ests_[iop]->zero(this_general_est_for_all_cohorts);
  }
}

void EstimatorHubBlocked::sumBlockData()
{
  const size_t n1 = MeanCache.size();
  const size_t n2 = n1 + MetricCache.size();


  std::vector<double> sum_buffer(n2, 0.0);
  {
    auto cur = sum_buffer.begin();
    if (n1 > 0)
      copy(MeanCache.begin(), MeanCache.end(), cur);
    copy(MetricCache.begin(), MetricCache.end(), cur + n1);
  }

  comm_ref_.reduceToRootInPlace(sum_buffer.data(), sum_buffer.size());
  if (comm_ref_.rank() == 0)
  {
    auto cur = sum_buffer.begin();
    if (n1 > 0)
      copy(cur, cur + n1, MeanCache.begin());
    copy(cur + n1, cur + n2, MetricCache.begin());
    const FullReal invTotalWeight = 1.0 / MetricCache[blockWeightInd];
    MeanCache *= invTotalWeight;
    for (int i = 1; i < MetricCache.size(); i++)
      MetricCache[i] *= invTotalWeight;
  }
}

void EstimatorHubBlocked::sumGeneralEstimators()
{
  if (general_ests_.size() > 0)
  {
    std::vector<size_t> general_data_sizes(general_ests_.size());
    RefList<MeasureBase> ref_general_ests = ownedAsRefList(general_ests_);
    for (int iop = 0; iop < general_data_sizes.size(); ++iop)
    {
      general_data_sizes[iop] = general_ests_[iop]->packedDataCount();
    }

    size_t buffer_size = *(std::max_element(general_data_sizes.begin(), general_data_sizes.end())) + 1;
    PackedBuffer<WorkFloatType> general_send_buffer;
    PackedBuffer<WorkFloatType> general_recv_buffer;
    general_send_buffer.reserve(buffer_size);
    general_recv_buffer.reserve(buffer_size);
    for (int iop = 0; iop < general_ests_.size(); ++iop)
    {
      auto& built_est      = *general_ests_[iop];
      size_t size_with_weight = built_est.packedDataCount() + 1;
      general_send_buffer.clear();
      built_est.serializeToBuffer(general_send_buffer);
      auto walker_weight = static_cast<WorkFloatType>(built_est.get_walker_weight_sum());
      general_send_buffer.add(walker_weight);
      assert(general_send_buffer.size() == size_with_weight);
      general_recv_buffer.resize(size_with_weight);
      comm_ref_.reduce(general_send_buffer.data(), general_recv_buffer.data(), size_with_weight, 0);
      if (comm_ref_.rank() == 0)
      {
        assert(built_est.packedDataCount() < general_recv_buffer.size());
        assert(general_recv_buffer.current() == 0);
        built_est.deserializeFromBuffer(general_recv_buffer);
        WorkFloatType total_walker_weight = 0.0;
        general_recv_buffer.get(total_walker_weight);
        WorkFloatType invTotalWeight = 1.0 / static_cast<WorkFloatType>(total_walker_weight);
        built_est.scaleByWeight(invTotalWeight);
      }
    }
  }
}

void EstimatorHubBlocked::zeroGeneralEstimators()
{
  for (auto& general_est : general_ests_)
    general_est->zero();
}

EstimatorHubBlocked::MeanAndSpread EstimatorHubBlocked::estimateEnergyVariance()
{
  WorkFloatType tmp[3];
  tmp[0] = meanEnergyAccumulator.count();
  tmp[1] = meanEnergyAccumulator.result();
  tmp[2] = varianceAccumulator.result();
  comm_ref_.broadcastFromRoot(tmp, 3);
  MeanAndSpread estimate;
  estimate.mean     = tmp[1] / tmp[0];
  estimate.sample_variance = tmp[2] / tmp[0] - estimate.mean * estimate.mean;
  return estimate;
}

}
