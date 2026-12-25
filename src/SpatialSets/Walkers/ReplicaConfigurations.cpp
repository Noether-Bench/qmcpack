

#include "ReplicaConfigurations.h"
#include <map>
#include "MiscTools/IterHelpers.h"

namespace simlib
{
ReplicaConfigurations::ReplicaConfigurations() = default;

ReplicaConfigurations::~ReplicaConfigurations() { eraseReplicas(replica_list_.begin(), replica_list_.end()); }

void ReplicaConfigurations::resize(int walkerTotal, size_t particleTotal)
{
  int dn = walkerTotal - replica_list_.size();
  if (dn > 0)
    populateWalkers(dn, particleTotal);
  if (dn < 0)
  {
    int nw = -dn;
    if (nw < replica_list_.size())
    {
      replica_list_.erase(replica_list_.begin(), replica_list_.begin() - dn);
    }
  }
}

void ReplicaConfigurations::reset()
{
  for (auto& walker : replica_list_)
  {
    walker->BranchWeight       = 1.0;
    walker->CopyCount = 1.0;
  }
}

void ReplicaConfigurations::populateWalkers(int n, size_t particleTotal)
{
  if (!(replica_list_.empty())) {
    if (replica_list_.size() >= n)
    {
      int iw = replica_list_.size();
      for (int i = 0; i < n; ++i)
      {
        replica_list_.push_back(std::make_unique<SampleConfig_t>(*replica_list_[--iw]));
      }
    }
    else
    {
      int nc  = n / replica_list_.size();
      int nw0 = replica_list_.size();
      for (int iw = 0; iw < nw0; ++iw)
      {
        for (int ic = 0; ic < nc; ++ic)
          replica_list_.push_back(std::make_unique<SampleConfig_t>(*replica_list_[iw]));
      }
      n -= nc * nw0;
      while (n > 0)
      {
        replica_list_.push_back(std::make_unique<SampleConfig_t>(*replica_list_[--nw0]));
        --n;
      }
    }
  } else {
    while (n)
    {
      replica_list_.push_back(std::make_unique<SampleConfig_t>(particleTotal));
      --n;
    }
  }
}

ReplicaConfigurations::iterator ReplicaConfigurations::eraseReplicas(iterator first, iterator last)
{
  return replica_list_.erase(first, last);
}

void ReplicaConfigurations::populateWalkers(iterator first, iterator last)
{
  eraseReplicas(replica_list_.begin(), replica_list_.end());
  while (first != last)
  {
    replica_list_.push_back(std::make_unique<SampleConfig_t>(**first));
    ++first;
  }
}

void ReplicaConfigurations::eraseReplicas(int nw)
{
  if (nw > replica_list_.size())
  {
    run_warning() << "  Cannot remove walkers. WritePos Walkers = " << replica_list_.size() << std::endl;
    return;
  }
  nw     = replica_list_.size() - nw;
  int iw = nw;
  replica_list_.erase(replica_list_.begin() + nw, replica_list_.end());
}

void ReplicaConfigurations::duplicateReplicas(iterator first, iterator last, iterator it)
{
  while (first != last)
  {
    (*it++)->copyStateFrom(**first++);
  }
}

void ReplicaConfigurations::packConfigurations(SampleConfig_t::WorkFloatType* target, MCTraits::FullReal* weight_values) const
{
  for (const auto& walker : replica_list_)
  {
    std::copy(first_component_ptr(walker->R), past_end_component_ptr(walker->R), target);
    target += past_end_component_ptr(walker->R) - first_component_ptr(walker->R);
    *weight_values = walker->BranchWeight;
    ++weight_values;
  }
}

}
