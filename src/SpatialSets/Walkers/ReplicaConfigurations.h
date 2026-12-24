

#ifndef SIMLIB_REPLICACONFIGURATIONS_H
#define SIMLIB_REPLICACONFIGURATIONS_H
#include "ConfigDefs.h"
#include "SpatialSets/Walkers/Replica.h"
#include "MiscTools/IterHelpers.h"

namespace simlib
{
template<typename T>
struct EnsembleStatsData
{
  T ReplicaCount{};
  T RandomDrawCount{};
  T BranchWeight{};
  T MeanEnergy{};
  T SecondaryEnergy{};
  T EnergyVariance{};
  T SqDispAccepted{};
  T SqDispProposed{};
  T AliveFraction{};
};

class ReplicaConfigurations
{
public:
  using SampleConfig_t         = Replica<MCTraits, ParticleOnLatticeTraits>;
  using FullReal = MCTraits::FullReal;
  using replica_list__t = std::vector<std::unique_ptr<SampleConfig_t>>;
  using iterator = replica_list__t::iterator;
  using const_iterator = replica_list__t::const_iterator;

  EnsembleStatsData<FullReal> EnsembleStats;

  ReplicaConfigurations();
  ~ReplicaConfigurations();
  ReplicaConfigurations(const ReplicaConfigurations&)            = delete;
  ReplicaConfigurations& operator=(const ReplicaConfigurations&) = delete;
  ReplicaConfigurations(ReplicaConfigurations&&)                 = default;
  ReplicaConfigurations& operator=(ReplicaConfigurations&&)      = default;

  void populateWalkers(int walkerTotal, size_t particleTotal);
  void populateWalkers(iterator first, iterator last);
  void duplicateReplicas(iterator first, iterator last, iterator start);

  iterator eraseReplicas(iterator first, iterator last);

  void eraseReplicas(int nw);

  void resize(int walkerTotal, size_t particleTotal);

  inline size_t getLiveWalkerCount() const { return replica_list_.size(); }

  inline size_t getGlobalNumReplicas() const { return (!(replica_offsets_.empty()) ? (replica_offsets_.back()) : (0)); }

  inline const std::vector<int>& getRankBoundaries() const { return replica_offsets_; }

  inline void clear() { replica_list_.clear(); }

  inline void assignWalkerOffsets(const std::vector<int>& o) { replica_offsets_ = o; }

  inline iterator begin() { return replica_list_.begin(); }

  inline iterator end() { return replica_list_.end(); }

  inline const_iterator begin() const { return replica_list_.begin(); }

  inline const_iterator end() const { return replica_list_.end(); }

  template<class SOURCE_ITER>
  inline void insert(iterator it, SOURCE_ITER first, SOURCE_ITER last)
  {
    replica_list_.insert(it, first, last);
  }

  inline void push_back(std::unique_ptr<SampleConfig_t> current_walker) { replica_list_.push_back(std::move(current_walker)); }

  inline void pop_back() { replica_list_.pop_back(); }

  inline SampleConfig_t* operator[](int i) { return replica_list_[i].get(); }

  inline const SampleConfig_t* operator[](int i) const { return replica_list_[i].get(); }

  void reset();

  void packConfigurations(SampleConfig_t::WorkFloatType* target, MCTraits::FullReal* weight_values) const;

protected:
  replica_list__t replica_list_;

private:
  std::vector<int> replica_offsets_;
};
}
#endif
