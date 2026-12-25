

#ifndef SIMLIB_SCALARTALLYBASE_H
#define SIMLIB_SCALARTALLYBASE_H
#include "SpatialSets/Walkers/WalkerPopulation.h"
#include "CoreData/PeriodicFileSpec.h"
#include "Measurements/running_stats.h"
#include "SpatialSets/Walkers/Replica.h"

namespace simlib
{
class ObservableWriter;
class h5io_store;

struct ScalarTallyBase
{
  using WorkFloatType         = MCTraits::FullReal;
  using running_moments = running_stat_set<WorkFloatType>;
  using SampleConfig_t         = WalkerPopulation::SampleConfig_t;
  using LatticeWalker        = Replica<MCTraits, ParticleOnLatticeTraits>;
  using SampleIterator   = WalkerPopulation::const_iterator;
  using NamedPropertyList   = NamedLogSink<WorkFloatType>;

  int StartSlot;
  int EndSlot;
  std::vector<running_moments> tallies;
  std::vector<running_moments> tallies_saved;

  inline ScalarTallyBase() : StartSlot(0), EndSlot(0) {}

  virtual ~ScalarTallyBase() {}

  virtual bool isPrincipalEstimator() const { return false; }
  virtual std::string displayName() const = 0;
  
  inline WorkFloatType saved_mean(int i = 0) const { return tallies_saved[i].mean(); }

  inline void clear()
  {
    for (int i = 0; i < tallies.size(); i++)
      tallies[i].clear();
  }

  template<typename IT>
  inline void accumulateInto(IT first)
  {
    first += StartSlot;
    for (int i = 0; i < tallies.size(); i++)
    {
      *first++ += tallies[i].result();
      tallies[i].clear();
    }
  }

  inline WorkFloatType sample_variance(int i = 0) const { return tallies_saved[i].sample_variance(); }

  inline std::pair<WorkFloatType, WorkFloatType> operator[](int i) const { return tallies[i].average_and_spread(); }

  virtual inline int size() const { return tallies.size(); }

  template<typename IT>
  inline void emitBlockAverages(IT first)
  {
    first += StartSlot;
    for (int i = 0; i < tallies.size(); i++)
    {
      *first++         = tallies[i].mean();
      tallies_saved[i] = tallies[i];
      tallies[i].clear();
    }
  }

  template<typename IT>
  inline void emitBlockAverages(IT first, IT mean_square_out)
  {
    first += StartSlot;
    mean_square_out += StartSlot;
    for (int i = 0; i < tallies.size(); i++)
    {
      *first++    = tallies[i].mean();
      *mean_square_out++ = tallies[i].meanSquare();
      tallies_saved[i] = tallies[i];
      tallies[i].clear();
    }
  }

  virtual void accumulate(const WalkerPopulation& W, SampleIterator first, SampleIterator last, WorkFloatType wgt) = 0;

  virtual void accumulate(const RefList<LatticeWalker>&) = 0;

  virtual void appendRecord(NamedLogSink<WorkFloatType>& output_columns) = 0;

  virtual void declareObservables(std::vector<ObservableWriter>& obs_registry, h5io_store& file) = 0;

  virtual ScalarTallyBase* clone() = 0;

  virtual const std::string& subTypeLabel() const = 0;
};
}

#endif
