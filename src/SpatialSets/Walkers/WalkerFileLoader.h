

#ifndef SIMLIB_WALKER_FILE_LOADER_H
#define SIMLIB_WALKER_FILE_LOADER_H

#include "SpatialSets/Walkers/ReplicaConfigurations.h"
#include <queue>

class MpiContext;

namespace simlib
{
class WalkerFileLoader
{
  ReplicaConfigurations& walker_configs_;
  const size_t num_particles_held_;
  MpiContext& mpiContext;
  std::string last_loaded_root;

public:
  WalkerFileLoader(ReplicaConfigurations& w, size_t particles_per_walker, MpiContext& c);
  ~WalkerFileLoader();
  bool put(xmlNodePtr cur);
  std::string getLoadedRoot() { return last_loaded_root; }
};
}

#endif
