

#ifndef SIMLIB_WALKER_WRITER_H
#define SIMLIB_WALKER_WRITER_H

#include "SpatialSets/Walkers/ReplicaConfigurations.h"
#include <utility>
#include <filesystem>
#include "hdf/h5io_store.h"

namespace simlib
{
class HDFWalkerWriter
{
  size_t walker_total_;
  const size_t particles_in_walker_;
  MpiContext& mpiContext;

public:
  HDFWalkerWriter(size_t particles_per_walker, MpiContext& c);
  ~HDFWalkerWriter();

  bool write_walkers(const ReplicaConfigurations& w, const std::string& shard_path, int block);

private:
  using PooledValues = PackedBuffer<CORE_PRECISION>;
  std::array<PooledValues, 2> position_buffers;
  std::array<std::vector<MCTraits::FullReal>, 2> weight_buffers;
  int block;

  void write_walkers_collective(const ReplicaConfigurations& W, const std::filesystem::path& file_name, int current_block);

  void write_walkers_on_root(const ReplicaConfigurations& W, const std::filesystem::path& file_name, int current_block);
};

}
#endif
