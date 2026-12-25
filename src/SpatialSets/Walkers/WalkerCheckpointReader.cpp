

#include "WalkerCheckpointReader.h"
#include "hdf/h5io_store.h"
#include "Transport/msg_datatype.h"
#include "Transport/CollectiveOps.h"
#include "Transport/UniformAbortError.h"
#include "CPU/math.hpp"
#include "MiscTools/SplitEvenly.h"

#include <array>
#include <algorithm>

namespace simlib
{
namespace
{
int probeWeightStatus(h5io_store& h5_store, size_t count)
{
  const auto exists = H5Lexists(h5_store.top(), hdf::weight_dataset, H5P_DEFAULT);
  if (exists == 0)
    return 0;
  std::vector<int> dataset_extent;
  return (!(exists > 0 && h5_store.queryExtent<MCTraits::FullReal>(hdf::weight_dataset, dataset_extent) && dataset_extent.size() == 1 &&
          dataset_extent[0] == count) ? (-1) : (1));
}

bool enterPrimaryState(h5io_store& hin, const std::filesystem::path& hdf_file_path)
{
  if (!hin.entry_is_group(hdf::primary_state))
  {
    run_error_stream() << " HDF5 group " << hdf::primary_state << " not found in " << hdf_file_path << std::endl;
    return false;
  }
  hin.push(hdf::primary_state);
  return true;
}

void checkWeightSanity(const std::vector<MCTraits::FullReal>& weight_values, bool read_succeeded, MpiContext& comm)
{
  int bad_weight_flag = !read_succeeded || std::any_of(weight_values.begin(), weight_values.end(), [](auto walker_weight) {
    return !simlib::isfinite(walker_weight) || walker_weight < 0;
  });
  comm.reduce_across_ranks(bad_weight_flag);
  if (bad_weight_flag)
    throw UniformAbortError("HDFWalkerLoader_0_4: found malformed or invalid weight_dataset in dataset.");
}
}

HDFWalkerLoader_0_4::HDFWalkerLoader_0_4(ReplicaConfigurations& walker_store,
                                       size_t particles_per_walker,
                                       MpiContext& c,
                                       const WalkerFileFormat& v)
    : walker_configs_(walker_store), num_particles_held_(particles_per_walker), mpiContext(c),
      file_format_version(0, 4),
      expected_version(v)
{}

HDFWalkerLoader_0_4::~HDFWalkerLoader_0_4()
{
}

void HDFWalkerLoader_0_4::parseLoadOptions(xmlNodePtr cur)
{
  io_options.reset();
  std::string walker_file_prefix, active_file;
  std::string output_gathered("no");
  CoreAttributeSet xml_attrs;
  xml_attrs.add(io_options.writer_count, "writer_count");
  xml_attrs.add(active_file, "href");
  xml_attrs.add(walker_file_prefix, "file_prefix");
  xml_attrs.add(output_gathered, "output_gathered");
  xml_attrs.put(cur);
  if (walker_file_prefix.empty())
    return;
  if (int ext = walker_file_prefix.find(hdf::config_file_suffix); ext < walker_file_prefix.size())
  {
    walker_file_prefix.erase(walker_file_prefix.begin() + ext, walker_file_prefix.end());
  }
  io_options.output_gathered = ((output_gathered == "yes") || (io_options.writer_count == 1));
  if (io_options.output_gathered)
    pending_file_paths.push(walker_file_prefix);
  else
  {
    if (!(io_options.writer_count > 1)) {
      pending_file_paths.push(walker_file_prefix);
    } else {
      int current_ranks = mpiContext.size();
      if (io_options.writer_count > current_ranks)
      {
        int np  = io_options.writer_count / current_ranks;
        int pid = mpiContext.rank(), ip = 0;
        while (pid < io_options.writer_count && ip < np)
        {
          std::array<char, 14> hdf_file_path;
          if (std::snprintf(hdf_file_path.data(), hdf_file_path.size(), ".p%03d", pid++) < 0)
            throw std::runtime_error("Error generating filename");
          auto shard_path = std::filesystem::path(walker_file_prefix).concat(hdf_file_path.data());
          pending_file_paths.push(std::move(shard_path));
          pid += current_ranks;
        }
      }
      else
      {
        int pid = mpiContext.rank() % io_options.writer_count;
        std::array<char, 14> hdf_file_path;
        if (std::snprintf(hdf_file_path.data(), hdf_file_path.size(), ".p%03d", pid) < 0)
          throw std::runtime_error("Error generating filename");
        auto shard_path = std::filesystem::path(walker_file_prefix).concat(hdf_file_path.data());
        pending_file_paths.push(std::move(shard_path));
      }
    }
  }
}

bool HDFWalkerLoader_0_4::put(xmlNodePtr cur)
{
  parseLoadOptions(cur);
  if (pending_file_paths.empty())
  {
    run_error_stream() << "  No valid input hdf5 is found." << std::endl;
    return false;
  }
  bool result_ok = true;
  while (pending_file_paths.size())
  {
    base_file_path = pending_file_paths.top();
    pending_file_paths.pop();
    auto hdf_file_path = std::filesystem::path(base_file_path).concat(hdf::config_file_suffix);
    result_ok |= load_from_h5(hdf_file_path);
  }
  return result_ok;
}

bool HDFWalkerLoader_0_4::load_from_h5(const std::filesystem::path& hdf_file_path)
{
  size_t loaded_walkers = 0;

  h5io_store hin(mpiContext, false);
  if (!hin.open(hdf_file_path, H5F_ACC_RDONLY))
    return false;
  WalkerFileFormat stored_version;

  hin.read(stored_version, hdf::version);
  if (!(!(stored_version < expected_version))) {
    run_error_stream() << " Mismatched version. xml = " << expected_version << " hdf = " << stored_version << std::endl;
  } else {
    if (!enterPrimaryState(hin, hdf_file_path))
      return false;
    hin.read(loaded_walkers, hdf::walker_population);
  }

  if (loaded_walkers == 0)
  {
    run_error_stream() << " No walkers in " << hdf_file_path << std::endl;
    return false;
  }

  using FlatBuffer_t = std::vector<MCTraits::WorkFloatType>;
  std::array<size_t, 3> dims{loaded_walkers, num_particles_held_, CORE_DIM};
  FlatBuffer_t pos_loaded(dims[0] * dims[1] * dims[2]);
  hin.loadReshapedBlock(pos_loaded, dims, hdf::walker_list);
  std::vector<MCTraits::FullReal> loaded_weights(loaded_walkers, 1.0);
  const int weight_state = probeWeightStatus(hin, loaded_walkers);
  const bool weights_valid = weight_state >= 0 && (weight_state == 0 || hin.loadValue(loaded_weights, hdf::weight_dataset));
  checkWeightSanity(loaded_weights, weights_valid, mpiContext);

  std::vector<int> walker_split_offsets;
  hin.read(walker_split_offsets, "walker_partition");

  int np1 = mpiContext.size() + 1;
  if (walker_split_offsets.size() != np1)
  {
    walker_split_offsets.resize(mpiContext.size() + 1, 0);
    SplitEvenlyLow(loaded_walkers, mpiContext.size(), walker_split_offsets);
  }

  run_log() << " HDFWalkerLoader_0_4::put getting " << dims[0] << " walker_list " << pos_loaded.size() << std::endl;
  loaded_walkers = walker_split_offsets[mpiContext.rank() + 1] - walker_split_offsets[mpiContext.rank()];
  {
    const int values_per_walker    = num_particles_held_ * CORE_DIM;
    const int base_walker_index = walker_configs_.getLiveWalkerCount();
    walker_configs_.populateWalkers(loaded_walkers, num_particles_held_);

    auto it = pos_loaded.begin() + walker_split_offsets[mpiContext.rank()] * values_per_walker;
    for (int i = 0; i < loaded_walkers; ++i, it += values_per_walker)
      copy(it, it + values_per_walker, first_component_ptr(walker_configs_[i + base_walker_index]->R));
    const auto rank_walker_base = walker_split_offsets[mpiContext.rank()];
    for (int i = 0; i < loaded_walkers; ++i)
      walker_configs_[i + base_walker_index]->BranchWeight = loaded_weights[i + rank_walker_base];
  }

  return true;
}

bool HDFWalkerLoader_0_4::load_from_h5_scatter(const std::filesystem::path& hdf_file_path)
{
  size_t loaded_walkers = 0;

  bool result_ok = false;
  if (mpiContext.rank() == 0)
  {
    h5io_store hin;
    result_ok = hin.open(hdf_file_path, H5F_ACC_RDONLY);
    if (result_ok)
    {
      WalkerFileFormat stored_version;

      hin.read(stored_version, hdf::version);
      if (stored_version < expected_version)
        run_error_stream() << " Mismatched version. xml = " << expected_version << " hdf = " << stored_version << std::endl;
      else if (!enterPrimaryState(hin, hdf_file_path))
        result_ok = false;
      else
        hin.read(loaded_walkers, hdf::walker_population);
    }
  }

  mpiContext.broadcastFromRoot(result_ok);
  if (!result_ok)
    return false;
  mpiContext.broadcastFromRoot(loaded_walkers);

  if (loaded_walkers == 0)
  {
    run_error_stream() << " No walkers in " << hdf_file_path << std::endl;
    return false;
  }

  using FlatBuffer_t = std::vector<MCTraits::WorkFloatType>;

  const int np1 = mpiContext.size() + 1;
  std::vector<int> weight_rank_bounds(np1, 0);
  SplitEvenlyLow(loaded_walkers, mpiContext.size(), weight_rank_bounds);

  std::vector<int> rank_weight_counts(mpiContext.size());
  for (int i = 0; i < rank_weight_counts.size(); ++i)
    rank_weight_counts[i] = weight_rank_bounds[i + 1] - weight_rank_bounds[i];

  std::vector<int> walker_split_offsets(np1, 0);
  const int values_per_walker = num_particles_held_ * CORE_DIM;
  for (int i = 0; i < walker_split_offsets.size(); ++i)
    walker_split_offsets[i] = values_per_walker * weight_rank_bounds[i];
  std::vector<int> per_rank_sizes(mpiContext.size());
  for (int i = 0; i < per_rank_sizes.size(); ++i)
    per_rank_sizes[i] = walker_split_offsets[i + 1] - walker_split_offsets[i];

  std::array<size_t, 3> dims{loaded_walkers, num_particles_held_, CORE_DIM};
  FlatBuffer_t pos_loaded(loaded_walkers * values_per_walker);
  std::vector<MCTraits::FullReal> loaded_weights(loaded_walkers, 1.0);
  bool weights_present{false};
  auto weights_valid = true;
  auto root_read_ok = false;
  if (mpiContext.rank() == 0)
  {
    h5io_store hin;
    root_read_ok = hin.open(hdf_file_path, H5F_ACC_RDONLY);
    if (root_read_ok)
    {
      hin.push(hdf::primary_state);
      hin.loadReshapedBlock(pos_loaded, dims, hdf::walker_list);
      const int weight_state = probeWeightStatus(hin, loaded_walkers);
      weights_present             = weight_state == 1;
      weights_valid              = weight_state >= 0 && (!weights_present || hin.loadValue(loaded_weights, hdf::weight_dataset));
    }
  }
  mpiContext.broadcastFromRoot(root_read_ok);
  if (!root_read_ok)
    return false;
  checkWeightSanity(loaded_weights, weights_valid, mpiContext);

  FlatBuffer_t pos_scattered(per_rank_sizes[mpiContext.rank()]);
  std::vector<MCTraits::FullReal> scattered_weights(rank_weight_counts[mpiContext.rank()], 1.0);
  mpiContext.distributeVarFromRoot(pos_loaded, pos_scattered, per_rank_sizes, walker_split_offsets);

  mpiContext.broadcastFromRoot(weights_present);
  if (weights_present)
    mpiContext.distributeVarFromRoot(loaded_weights, scattered_weights, rank_weight_counts, weight_rank_bounds);

  const size_t local_walker_count = rank_weight_counts[mpiContext.rank()];
  const int base_walker_index = walker_configs_.getLiveWalkerCount();
  walker_configs_.populateWalkers(local_walker_count, num_particles_held_);

  auto it = pos_scattered.begin();
  for (int i = 0; i < local_walker_count; ++i, it += values_per_walker)
    std::copy(it, it + values_per_walker, first_component_ptr(walker_configs_[i + base_walker_index]->R));
  for (int i = 0; i < local_walker_count; ++i)
    walker_configs_[i + base_walker_index]->BranchWeight = scattered_weights[i];
  return true;
}

bool HDFWalkerLoader_0_4::load_from_h5_parallel(const std::filesystem::path& hdf_file_path)
{
  size_t loaded_walkers = 0;
  std::vector<int> walker_split_offsets;
  int rank_bounds_len = 0;
  auto result_ok      = false;
  int weight_state = 0;

  {
    if (mpiContext.rank() == 0)
    {
      h5io_store hin;
      result_ok = hin.open(hdf_file_path, H5F_ACC_RDONLY);
      WalkerFileFormat stored_version;

      hin.read(stored_version, hdf::version);
      if (!(stored_version < expected_version))
      {
        if (!enterPrimaryState(hin, hdf_file_path))
          result_ok = false;
        else
        {
          hin.read(loaded_walkers, hdf::walker_population);
          if (loaded_walkers == 0)
          {
            run_error_stream() << " No walkers in " << hdf_file_path << std::endl;
            result_ok = false;
          }
          else
          {
            hin.read(walker_split_offsets, "walker_partition");
            rank_bounds_len = walker_split_offsets.size();
            assert(walker_split_offsets[rank_bounds_len - 1] == loaded_walkers);
            weight_state = probeWeightStatus(hin, loaded_walkers);
          }
        }
      }
      else
      {
        run_error_stream() << " Mismatched version. xml = " << expected_version << " hdf = " << stored_version << std::endl;
        result_ok = false;
      }
    }
    mpiContext.broadcastFromRoot(result_ok);
    if (!result_ok)
      return false;
    mpiContext.broadcastFromRoot(weight_state);
    if (weight_state < 0)
      throw UniformAbortError("HDFWalkerLoader_0_4: found malformed or invalid weight_dataset in dataset.");

    mpiContext.broadcastFromRoot(rank_bounds_len);
    walker_split_offsets.resize(rank_bounds_len);
    mpiContext.broadcastFromRoot(walker_split_offsets.data(), rank_bounds_len);
    loaded_walkers = walker_split_offsets[rank_bounds_len - 1];
  }

  h5io_store hin(mpiContext, true);
  if (!hin.open(hdf_file_path, H5F_ACC_RDONLY))
    return false;
  if (!enterPrimaryState(hin, hdf_file_path))
    return false;

  using FlatBuffer_t = std::vector<MCTraits::WorkFloatType>;
  std::array<size_t, 3> dims{loaded_walkers, num_particles_held_, CORE_DIM};
  std::array<size_t, 1> weight_dims{loaded_walkers};

  if (walker_split_offsets.size() != mpiContext.size() + 1)
  {
    walker_split_offsets.resize(mpiContext.size() + 1, 0);
    SplitEvenlyLow(loaded_walkers, mpiContext.size(), walker_split_offsets);
  }

  const size_t local_walker_count = walker_split_offsets[mpiContext.rank() + 1] - walker_split_offsets[mpiContext.rank()];

  std::array<size_t, 3> per_rank_sizes{local_walker_count, num_particles_held_, CORE_DIM};
  std::array<size_t, 1> weight_slab_counts{local_walker_count};
  std::array<size_t, 3> offsets{static_cast<size_t>(walker_split_offsets[mpiContext.rank()]), 0, 0};
  std::array<size_t, 1> weight_offsets{static_cast<size_t>(walker_split_offsets[mpiContext.rank()])};
  FlatBuffer_t pos_loaded(local_walker_count * dims[1] * dims[2]);
  std::vector<MCTraits::FullReal> loaded_weights(local_walker_count, 1.0);

  h5io_slab_view<FlatBuffer_t, 3> block_view(pos_loaded, dims, per_rank_sizes, offsets);
  hin.read(block_view, hdf::walker_list);

  h5io_slab_view<std::vector<MCTraits::FullReal>, 1> weight_block_view(loaded_weights, weight_dims, weight_slab_counts, weight_offsets);
  const bool weights_present = weight_state == 1;
  const bool weights_valid  = !weights_present || hin.loadValue(weight_block_view, hdf::weight_dataset);
  checkWeightSanity(loaded_weights, weights_valid, mpiContext);

  run_log() << " HDFWalkerLoader_0_4::put getting " << dims[0] << " walker_list " << pos_loaded.size() << std::endl;
  loaded_walkers = walker_split_offsets[mpiContext.rank() + 1] - walker_split_offsets[mpiContext.rank()];
  {
    const int values_per_walker    = num_particles_held_ * CORE_DIM;
    const int base_walker_index = walker_configs_.getLiveWalkerCount();
    walker_configs_.populateWalkers(loaded_walkers, num_particles_held_);
    auto it = pos_loaded.begin();
    for (int i = 0; i < loaded_walkers; ++i, it += values_per_walker)
      copy(it, it + values_per_walker, first_component_ptr(walker_configs_[i + base_walker_index]->R));
    for (int i = 0; i < loaded_walkers; ++i)
      walker_configs_[i + base_walker_index]->BranchWeight = loaded_weights[i];
  }
  return true;
}

}
