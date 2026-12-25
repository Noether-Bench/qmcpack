

#ifndef SIMLIB_WALKER_ENSEMBLE_H
#define SIMLIB_WALKER_ENSEMBLE_H
#include "SpatialSets/ParticleSystem.h"
#include "SpatialSets/Walkers/ReplicaConfigurations.h"
#include "SpatialSets/Walkers/Replica.h"
#include "SpatialSets/Walkers/SampleStore.h"
#include "MiscTools/IterHelpers.h"

namespace simlib
{
class HDFWalkerWriter;

class WalkerPopulation : public ParticleSystem, public ReplicaConfigurations
{
public:
  enum
  {
    Scope_All = 0,
    Scope_Walker,
    Scope_Particle
  };

  using SampleConfig_t = ReplicaConfigurations::SampleConfig_t;
  using PropertyTable_t = SampleConfig_t::PropertyTable_t;
  using WalkerStore_t = std::vector<std::unique_ptr<SampleConfig_t>>;
  using iterator = WalkerStore_t::iterator;
  using const_iterator = WalkerStore_t::const_iterator;


  WalkerPopulation(const CellGeometry& cell_spec,
                        const PositionStoreKind kind = PositionStoreKind::POSITION_HOST);

  WalkerPopulation(const WalkerPopulation& mcw);
  ~WalkerPopulation();
  void populateWalkers(int walkerTotal);
  void resize(int walkerTotal, int particleTotal);

  using ReplicaConfigurations::clear;

  void sample(iterator it, WorkFloatType tau_inverse);



  inline WorkFloatType getCurrentEnergy() const { return LocalEnergy; }




  void reinitWalkerProps(int copyCount = 1);



  int historyLength() const { return draw_total.getSampleCount(); }
  void setSampleCount(int n);
  void archiveEnsemble();
  void archiveEnsemble(iterator first, iterator last);
  void readSampleInto(ParticleSystem& particle_set, size_t iw) const;
  void restoreEnsemble();
  void restoreEnsemble(std::vector<WalkerPopulation*>& donor_sets, bool clear_source = true);
  static bool writeEnsemble(std::vector<WalkerPopulation*>& donor_sets,
                           HDFWalkerWriter& out,
                           const std::string& shard_path,
                           int np,
                           int blockNumber);
  void dropAllSamples();

  const SampleStore& viewSampleStack() const { return draw_total; }
  SampleStore& viewSampleStack() { return draw_total; }

  int getSampleCapacity() const;

protected:
  bool SingleMoveReady;
  int ScopeMode;

  WorkFloatType LocalEnergy;

public:

  friend class WalkerPool;

private:

  SampleStore draw_total;
};
}
#endif
