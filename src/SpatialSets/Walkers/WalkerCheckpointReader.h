

#ifndef SIMLIB_WALKER_LOADER_V0_4_H
#define SIMLIB_WALKER_LOADER_V0_4_H

#include "hdf/WalkerFileFormat.h"
#include "CoreData/AttributeCollection.h"
#include "ReplicaConfigurations.h"
#include <filesystem>
#include <stack>

class MpiContext;

namespace simlib
{
struct HDFWalkerLoader_0_4
{
  struct IOOptions
  {
    bool parallel;
    bool output_gathered;
    int writer_count;
    hid_t hdf_props;
    inline IOOptions() { reset(); }
    inline void reset()
    {
      parallel  = false;
      output_gathered = false;
      writer_count    = 1;
    }
  };

  ReplicaConfigurations& walker_configs_;
  const size_t num_particles_held_;
  MpiContext& mpiContext;
  WalkerFileFormat file_format_version;
  WalkerFileFormat expected_version;
  IOOptions io_options;
  hid_t hdf_props;
  std::filesystem::path base_file_path;
  std::stack<std::filesystem::path> pending_file_paths;

  HDFWalkerLoader_0_4(ReplicaConfigurations& walker_store, size_t particles_per_walker, MpiContext& c, const WalkerFileFormat& v);
  ~HDFWalkerLoader_0_4();

  bool put(xmlNodePtr cur);

  void parseLoadOptions(xmlNodePtr cur);


  bool load_from_h5(const std::filesystem::path& hdf_file_path);
  bool load_from_h5_scatter(const std::filesystem::path& hdf_file_path);
  bool load_from_h5_parallel(const std::filesystem::path& hdf_file_path);
};

}
#endif
