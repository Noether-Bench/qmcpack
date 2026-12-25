

#ifndef SIMLIB_SAMPLE_STORE_H
#define SIMLIB_SAMPLE_STORE_H

#include <vector>
#include "SpatialSets/ParticleSystem.h"
#include "SpatialSets/Walkers/WalkerSnapshot.h"
#include "SpatialSets/Walkers/Replica.h"
#include "SpatialSets/Walkers/ReplicaConfigurations.h"

namespace simlib
{
class SampleStore
{
public:
  using PropertyRecord = MCTraits::PropertyRecord;

  size_t getSampleCapacity() const { return sample_capacity_; }

  bool empty() const { return sample_store_.empty(); }

  const WalkerSnapshot& sampleAt(size_t i) const;

  inline size_t getSampleCount() const { return stored_sample_count_; }
  void setSampleCapacity(size_t n);
  void readSampleInto(ParticleSystem& particle_set, size_t iw) const;

  void pushSample(WalkerSnapshot&& sample);

  void dropAllSamples();
  void zeroSampleCounter();

private:
  size_t sample_capacity_{10};
  size_t stored_sample_count_{0};

  std::vector<WalkerSnapshot> sample_store_;
};


}
#endif
