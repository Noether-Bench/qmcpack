

#include "SampleStore.h"
#include "MiscTools/IterHelpers.h"

namespace simlib
{

void SampleStore::setSampleCapacity(size_t n)
{
  sample_capacity_        = n;
  stored_sample_count_ = std::min(stored_sample_count_, sample_capacity_);
  sample_store_.resize(n, WalkerSnapshot(0));
}

const WalkerSnapshot& SampleStore::sampleAt(size_t i) const { return sample_store_[i]; }

void SampleStore::pushSample(WalkerSnapshot&& sample)
{
  if (stored_sample_count_ < sample_capacity_)
  {
    sample_store_[stored_sample_count_] = std::move(sample);
    stored_sample_count_++;
  }
}

void SampleStore::readSampleInto(ParticleSystem& particle_set, size_t iw) const
{
  particle_set.R     = sample_store_[iw].R;
  particle_set.spin_moves = sample_store_[iw].spin_moves;
}

void SampleStore::dropAllSamples()
{
  sample_store_.clear();
  stored_sample_count_ = 0;
}

void SampleStore::zeroSampleCounter() { stored_sample_count_ = 0; }


}
