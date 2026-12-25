

#include "WalkerCheckpointWriter.h"
#include "MiscTools/IterHelpers.h"
#include "CoreData/FileSuffix.h"
#include "hdf/WalkerFileFormat.h"
#include <numeric>
#include <iostream>
#include <sstream>
#include "Transport/MpiContext.h"
#include "Transport/CollectiveOps.h"
#include "hdf/h5io_slab_io.h"

namespace simlib
{
HDFWalkerWriter::HDFWalkerWriter(size_t particles_per_walker, MpiContext& c)
    : walker_total_(0),
      particles_in_walker_(particles_per_walker),
      mpiContext(c)
{ block = -1; }

HDFWalkerWriter::~HDFWalkerWriter() = default;

bool HDFWalkerWriter::write_walkers(const ReplicaConfigurations& W, const std::string& shard_path, int current_block)
{
  const int wb = CORE_DIM * particles_in_walker_;
  if (current_block > block)
  {
    position_buffers[0].resize(wb * W.getLiveWalkerCount());
    weight_buffers[0].resize(W.getLiveWalkerCount());
    W.packConfigurations(position_buffers[0].data(), weight_buffers[0].data());
    block = current_block;
  }

  auto& rank_boundaries = W.getRankBoundaries();
  walker_total_   = rank_boundaries[mpiContext.size()];

  std::filesystem::path file_name = shard_path;
  file_name.concat(hdf::config_file_suffix);

  write_walkers_on_root(W, file_name, current_block);

  return true;
}

void HDFWalkerWriter::write_walkers_collective(const ReplicaConfigurations& W,
                                         const std::filesystem::path& file_name,
                                         int current_block)
{
  h5io_store output_archive(mpiContext, true);
  output_archive.create(file_name);
  WalkerFileFormat file_format_version;
  output_archive.write(file_format_version.version, hdf::version);
  output_archive.push(hdf::primary_state);
  output_archive.write(current_block, "block");

  auto& rank_boundaries = W.getRankBoundaries();

  output_archive.write(walker_total_, hdf::walker_population);
  {
    std::array<size_t, 1> full_counts{static_cast<size_t>(mpiContext.size()) + 1};
    std::array<size_t, 1> per_rank_sizes{0};
    std::array<size_t, 1> offsets{static_cast<size_t>(mpiContext.rank())};
    std::vector<int> local_rank_bounds;
    if (!(mpiContext.size() - 1 == mpiContext.rank())) {
      per_rank_sizes[0] = 1;
      local_rank_bounds.push_back(rank_boundaries[mpiContext.rank()]);
    } else {
      per_rank_sizes[0] = 2;
      local_rank_bounds.push_back(rank_boundaries[mpiContext.rank()]);
      local_rank_bounds.push_back(rank_boundaries[mpiContext.size()]);
    }
    h5io_slab_view<std::vector<int>, 1> block_view(local_rank_bounds, full_counts, per_rank_sizes, offsets);
    output_archive.write(block_view, "walker_partition");
  }
  {
    std::array<size_t, 3> full_counts{walker_total_, particles_in_walker_, CORE_DIM};
    std::array<size_t, 3> per_rank_sizes{W.getLiveWalkerCount(), particles_in_walker_, CORE_DIM};
    std::array<size_t, 3> offsets{static_cast<size_t>(rank_boundaries[mpiContext.rank()]), 0, 0};
    h5io_slab_view<PooledValues, 3> block_view(position_buffers[0], full_counts, per_rank_sizes, offsets);
    output_archive.write(block_view, hdf::walker_list);
  }
  {
    std::array<size_t, 1> full_counts{walker_total_};
    std::array<size_t, 1> per_rank_sizes{W.getLiveWalkerCount()};
    std::array<size_t, 1> offsets{static_cast<size_t>(rank_boundaries[mpiContext.rank()])};
    h5io_slab_view<std::vector<MCTraits::FullReal>, 1> block_view(weight_buffers[0], full_counts, per_rank_sizes, offsets);
    output_archive.write(block_view, hdf::weight_dataset);
  }
  output_archive.close();
}

void HDFWalkerWriter::write_walkers_on_root(const ReplicaConfigurations& W,
                                      const std::filesystem::path& file_name,
                                      int current_block)
{
  auto& rank_boundaries = W.getRankBoundaries();
  const int wb         = CORE_DIM * particles_in_walker_;

  if (mpiContext.size() > 1)
  {
    std::vector<int> pair_displacements(mpiContext.size()), per_rank_sizes(mpiContext.size());
    for (int i = 0; i < mpiContext.size(); ++i)
    {
      per_rank_sizes[i] = wb * (rank_boundaries[i + 1] - rank_boundaries[i]);
      pair_displacements[i]  = wb * rank_boundaries[i];
    }
    if (!mpiContext.rank())
      position_buffers[1].resize(wb * rank_boundaries[mpiContext.size()]);
    mpiContext.collectVarToRoot(position_buffers[0], position_buffers[1], per_rank_sizes, pair_displacements);
    for (int i = 0; i < mpiContext.size(); ++i)
    {
      per_rank_sizes[i] = (rank_boundaries[i + 1] - rank_boundaries[i]);
      pair_displacements[i]  = rank_boundaries[i];
    }
    if (!mpiContext.rank())
      weight_buffers[1].resize(rank_boundaries[mpiContext.size()]);
    mpiContext.collectVarToRoot(weight_buffers[0], weight_buffers[1], per_rank_sizes, pair_displacements);
  }
  if (!mpiContext.rank())
  {
    h5io_store output_archive;
    if (!output_archive.create(file_name))
      throw std::runtime_error("HDFWalkerWriter: failed to create " + file_name.string());
    WalkerFileFormat file_format_version;
    output_archive.write(file_format_version.version, hdf::version);
    output_archive.push(hdf::primary_state);
    output_archive.write(current_block, "block");

    output_archive.write(walker_total_, hdf::walker_population);
    output_archive.write(rank_boundaries, "walker_partition");
    int active_buffer = (!((mpiContext.size() > 1)) ? (0) : (1));
    {
      std::array<size_t, 3> full_counts{walker_total_, particles_in_walker_, CORE_DIM};
      output_archive.storeReshapedBlock(position_buffers[active_buffer], full_counts, hdf::walker_list);
    }
    {
      std::array<size_t, 1> full_counts{walker_total_};
      output_archive.storeReshapedBlock(weight_buffers[active_buffer], full_counts, hdf::weight_dataset);
    }
    output_archive.close();
  }
}

}
